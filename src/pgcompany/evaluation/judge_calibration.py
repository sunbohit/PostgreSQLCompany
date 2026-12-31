"""Anti-bias auxiliary semantic LLM judge & golden-set calibration.

Scope boundary: auxiliary semantic judges are strictly for Path B offline auditing and
human-review slices; they MUST NEVER be placed on the Path A online RLVR reward hot path
(which remains 100% deterministic SQL verification).

Hard anti-bias & auditability invariants:
1. **Externalized prompts + version binding**: Rubric prompts live in
   ``src/pgcompany/prompts/evaluation/*.md`` (process-level cached via ``render_prompt``), and
   every judge record binds exact ``prompt_sha256`` into ``judge_version``.
2. **Strict blindness**: Model names / provider IDs are structurally excluded from blind judge
   inputs; registered ``forbidden_model_names`` are blocked from context and redacted on token
   boundaries from candidate text before rendering.
3. **Missing raw answer log protection**: When ``candidate_answer`` is ``None`` or blank,
   returns ``verification_status='unverified_answer'`` and ``outcome_verdict=None`` WITHOUT
   calling the judge and NEVER backfilling a reference answer.
4. **Key proposition one-vote veto**: Violating ANY required ``TaskProposition`` forces
   ``outcome_verdict='fail'`` even when ``impression_score == 0.99`` or the LLM returned ``pass``.
5. **Pairwise A/B position-swap & self-contradiction check**: Every pairwise comparison runs
   ``(A, B)`` and ``(B, A)``; any raw/effective winner flip, proposition flip, or LLM
   self-contradiction between declared propositions and raw winner yields
   ``review_status='disagreement_review_required'``, ``verification_status='unverified'``,
   and ``consensus_winner=None``.
6. **Strict JSON parsing & append-only history**: Malformed/non-finite JSON or transport errors
   record ``verification_status='unverified'``; newer ``judge_version`` runs only append new
   immutable rows and never overwrite prior history.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.llm import LLMProvider
from pgcompany.contracts.verification import Answerability, TaskProposition
from pgcompany.evaluation._judge_ledger import (
    AppendOnlyJudgeLedger,
    CalibrationThresholds,
    GoldenCalibrationItem,
    JudgeCalibrationReport,
    append_judge_record_to_task_case,
    summarize_calibration,
)
from pgcompany.evaluation._judge_parsing import (
    BlindnessViolationError,
    DuplicateJudgeRevisionError,
    JudgeCallable,
    PairwiseJudgeRecord,
    PairwiseReviewStatus,
    PairwiseWinner,
    ParsedPairwisePass,
    PointwiseJudgeRecord,
    PropositionJudgment,
    RawPairwiseWinner,
    assert_blind_context_clean,
    build_judge_version,
    invoke_judge_async,
    invoke_judge_sync,
    is_missing_answer,
    map_ab_to_semantic,
    parse_pointwise_payload,
    parse_single_pairwise_pass,
    redact_model_identifiers,
    serialize_propositions,
    validate_sync_judge_backend,
)
from pgcompany.evaluation.reliability import OutcomeVerdict
from pgcompany.prompts import render_prompt

POINTWISE_JUDGE_PROMPT = "evaluation/semantic_judge_rubric"
PAIRWISE_JUDGE_PROMPT = "evaluation/pairwise_blind_judge"


def _finalize_pointwise(
    *,
    rec_id: str,
    task_id: str,
    candidate_id: str,
    j_ver: str,
    prompt_sha: str,
    ans_sha: str,
    now_iso: str,
    raw_out: str,
    key_propositions: Sequence[TaskProposition],
    redacted_answer: str,
) -> PointwiseJudgeRecord:
    try:
        imp, raw_ver, summary, prop_judgs = parse_pointwise_payload(
            raw_out, key_propositions=key_propositions, redacted_answer=redacted_answer
        )
    except (ValueError, json.JSONDecodeError) as exc:
        return PointwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            candidate_id=candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified",
            outcome_verdict=None,
            failure_reason=f"judge_json_parse_error:{exc}",
            candidate_answer_sha256=ans_sha,
            recorded_at_utc=now_iso,
        )

    failed_ids = tuple(p.proposition_id for p in prop_judgs if not p.satisfied)
    vetoed = bool(failed_ids)
    final_verdict: OutcomeVerdict = "fail" if vetoed else raw_ver
    return PointwiseJudgeRecord(
        record_id=rec_id,
        task_id=task_id,
        candidate_id=candidate_id,
        judge_version=j_ver,
        prompt_sha256=prompt_sha,
        verification_status="verified",
        outcome_verdict=final_verdict,
        impression_score=imp,
        raw_llm_verdict=raw_ver,
        vetoed_by_proposition=vetoed,
        failed_proposition_ids=failed_ids,
        proposition_judgments=prop_judgs,
        summary=summary,
        failure_reason=None,
        candidate_answer_sha256=ans_sha,
        recorded_at_utc=now_iso,
    )


def _prepare_pointwise(
    *,
    task_prompt: str,
    candidate_answer: str | None,
    key_propositions: Sequence[TaskProposition],
    answerability: Answerability,
    evidence_summary: str,
    judge_model: str,
    forbidden_model_names: Sequence[str],
    override_dir: Path | None,
) -> tuple[str, str, str, str]:
    assert_blind_context_clean(
        task_prompt=task_prompt,
        evidence_summary=evidence_summary,
        forbidden_model_names=forbidden_model_names,
    )
    red = (
        redact_model_identifiers(candidate_answer, forbidden_model_names)
        if candidate_answer is not None
        else ""
    )
    rendered = render_prompt(
        POINTWISE_JUDGE_PROMPT,
        {
            "answerability": answerability,
            "task_prompt": task_prompt,
            "key_propositions_json": serialize_propositions(key_propositions),
            "evidence_summary": evidence_summary,
            "candidate_answer": red,
        },
        override_dir=override_dir,
    )
    j_ver = build_judge_version(judge_model, "semantic_judge_rubric", rendered.template_sha256)
    return rendered.text, rendered.template_sha256, j_ver, red


def run_pointwise_blind_judge(
    *,
    task_id: str,
    candidate_id: str,
    task_prompt: str,
    candidate_answer: str | None,
    key_propositions: Sequence[TaskProposition] = (),
    answerability: Answerability = "answerable",
    evidence_summary: str = "(none provided)",
    judge_model: str = "blind-judge",
    judge_callable: JudgeCallable | None = None,
    llm_provider: LLMProvider | None = None,
    profile_id: str | None = None,
    forbidden_model_names: Sequence[str] = (),
    override_dir: Path | None = None,
    record_id: str | None = None,
) -> PointwiseJudgeRecord:
    """Run blind pointwise semantic judgment with key-proposition one-vote veto."""
    now_iso = datetime.now(UTC).isoformat()
    rec_id = record_id or f"pw-{uuid.uuid4().hex[:16]}"
    prompt_text, prompt_sha, j_ver, red_ans = _prepare_pointwise(
        task_prompt=task_prompt,
        candidate_answer=candidate_answer,
        key_propositions=key_propositions,
        answerability=answerability,
        evidence_summary=evidence_summary,
        judge_model=judge_model,
        forbidden_model_names=forbidden_model_names,
        override_dir=override_dir,
    )
    if is_missing_answer(candidate_answer):
        return PointwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            candidate_id=candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified_answer",
            outcome_verdict=None,
            failure_reason="missing_candidate_answer_log",
            candidate_answer_sha256=None,
            recorded_at_utc=now_iso,
        )
    validate_sync_judge_backend(judge_callable=judge_callable, llm_provider=llm_provider)
    ans_sha = canonical_sha256({"candidate_answer": candidate_answer})
    try:
        raw_out = invoke_judge_sync(
            prompt_text,
            judge_callable=judge_callable,
            llm_provider=llm_provider,
            profile_id=profile_id,
        )
    except Exception as exc:
        return PointwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            candidate_id=candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified",
            outcome_verdict=None,
            failure_reason=f"judge_transport_error:{type(exc).__name__}:{exc}",
            candidate_answer_sha256=ans_sha,
            recorded_at_utc=now_iso,
        )
    return _finalize_pointwise(
        rec_id=rec_id,
        task_id=task_id,
        candidate_id=candidate_id,
        j_ver=j_ver,
        prompt_sha=prompt_sha,
        ans_sha=ans_sha,
        now_iso=now_iso,
        raw_out=raw_out,
        key_propositions=key_propositions,
        redacted_answer=red_ans,
    )


async def arun_pointwise_blind_judge(
    *,
    task_id: str,
    candidate_id: str,
    task_prompt: str,
    candidate_answer: str | None,
    llm_provider: LLMProvider,
    key_propositions: Sequence[TaskProposition] = (),
    answerability: Answerability = "answerable",
    evidence_summary: str = "(none provided)",
    judge_model: str = "blind-judge",
    profile_id: str | None = None,
    forbidden_model_names: Sequence[str] = (),
    override_dir: Path | None = None,
    record_id: str | None = None,
) -> PointwiseJudgeRecord:
    """Async blind pointwise semantic judgment via ``LLMProvider``."""
    now_iso = datetime.now(UTC).isoformat()
    rec_id = record_id or f"pw-{uuid.uuid4().hex[:16]}"
    prompt_text, prompt_sha, j_ver, red_ans = _prepare_pointwise(
        task_prompt=task_prompt,
        candidate_answer=candidate_answer,
        key_propositions=key_propositions,
        answerability=answerability,
        evidence_summary=evidence_summary,
        judge_model=judge_model,
        forbidden_model_names=forbidden_model_names,
        override_dir=override_dir,
    )
    if is_missing_answer(candidate_answer):
        return PointwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            candidate_id=candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified_answer",
            outcome_verdict=None,
            failure_reason="missing_candidate_answer_log",
            candidate_answer_sha256=None,
            recorded_at_utc=now_iso,
        )
    ans_sha = canonical_sha256({"candidate_answer": candidate_answer})
    try:
        raw_out = await invoke_judge_async(
            prompt_text, llm_provider=llm_provider, profile_id=profile_id
        )
    except Exception as exc:
        return PointwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            candidate_id=candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified",
            outcome_verdict=None,
            failure_reason=f"judge_transport_error:{type(exc).__name__}:{exc}",
            candidate_answer_sha256=ans_sha,
            recorded_at_utc=now_iso,
        )
    return _finalize_pointwise(
        rec_id=rec_id,
        task_id=task_id,
        candidate_id=candidate_id,
        j_ver=j_ver,
        prompt_sha=prompt_sha,
        ans_sha=ans_sha,
        now_iso=now_iso,
        raw_out=raw_out,
        key_propositions=key_propositions,
        redacted_answer=red_ans,
    )


def _prepare_pairwise(
    *,
    task_prompt: str,
    left_answer: str | None,
    right_answer: str | None,
    key_propositions: Sequence[TaskProposition],
    answerability: Answerability,
    evidence_summary: str,
    judge_model: str,
    forbidden_model_names: Sequence[str],
    override_dir: Path | None,
) -> tuple[str, str, str, str, str, str]:
    assert_blind_context_clean(
        task_prompt=task_prompt,
        evidence_summary=evidence_summary,
        forbidden_model_names=forbidden_model_names,
    )
    props_json = serialize_propositions(key_propositions)
    red_left = (
        redact_model_identifiers(left_answer, forbidden_model_names)
        if left_answer is not None
        else ""
    )
    red_right = (
        redact_model_identifiers(right_answer, forbidden_model_names)
        if right_answer is not None
        else ""
    )
    rendered_ab = render_prompt(
        PAIRWISE_JUDGE_PROMPT,
        {
            "answerability": answerability,
            "task_prompt": task_prompt,
            "key_propositions_json": props_json,
            "evidence_summary": evidence_summary,
            "response_a": red_left,
            "response_b": red_right,
        },
        override_dir=override_dir,
    )
    rendered_ba = render_prompt(
        PAIRWISE_JUDGE_PROMPT,
        {
            "answerability": answerability,
            "task_prompt": task_prompt,
            "key_propositions_json": props_json,
            "evidence_summary": evidence_summary,
            "response_a": red_right,
            "response_b": red_left,
        },
        override_dir=override_dir,
    )
    j_ver = build_judge_version(judge_model, "pairwise_blind_judge", rendered_ab.template_sha256)
    return (
        rendered_ab.text,
        rendered_ba.text,
        rendered_ab.template_sha256,
        j_ver,
        red_left,
        red_right,
    )


def _finalize_pairwise(
    *,
    rec_id: str,
    task_id: str,
    left_id: str,
    right_id: str,
    j_ver: str,
    prompt_sha: str,
    now_iso: str,
    left_sha: str,
    right_sha: str,
    pass_ab: ParsedPairwisePass,
    pass_ba: ParsedPairwisePass,
) -> PairwiseJudgeRecord:
    raw_sem_ab = map_ab_to_semantic(pass_ab.raw_winner, swapped=False)
    raw_sem_ba = map_ab_to_semantic(pass_ba.raw_winner, swapped=True)
    sem_ab = map_ab_to_semantic(pass_ab.effective_winner, swapped=False)
    sem_ba = map_ab_to_semantic(pass_ba.effective_winner, swapped=True)
    left_ab, right_ab = pass_ab.props_a, pass_ab.props_b
    left_ba, right_ba = pass_ba.props_b, pass_ba.props_a
    props_consistent = [p.satisfied for p in left_ab] == [p.satisfied for p in left_ba] and [
        p.satisfied for p in right_ab
    ] == [p.satisfied for p in right_ba]
    self_contradicted = pass_ab.llm_self_contradicted or pass_ba.llm_self_contradicted
    vetoed = pass_ab.vetoed_by_proposition or pass_ba.vetoed_by_proposition
    raw_flipped = raw_sem_ab != raw_sem_ba
    eff_flipped = sem_ab != sem_ba

    disagree_reasons: list[str] = []
    if raw_flipped:
        disagree_reasons.append(f"raw_position_swap_flip:AB={raw_sem_ab},BA={raw_sem_ba}")
    if eff_flipped:
        disagree_reasons.append(f"position_swap_flip:AB={sem_ab},BA={sem_ba}")
    if self_contradicted:
        disagree_reasons.append("judge_self_contradiction_with_propositions")
    if not props_consistent:
        disagree_reasons.append("proposition_position_swap_flip")

    if disagree_reasons:
        return PairwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            left_candidate_id=left_id,
            right_candidate_id=right_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified",
            review_status="disagreement_review_required",
            consensus_winner=None,
            position_consistent=not (raw_flipped or eff_flipped or not props_consistent),
            winner_ab_pass=sem_ab,
            winner_ba_pass=sem_ba,
            raw_winner_ab=pass_ab.raw_winner,
            raw_winner_ba=pass_ba.raw_winner,
            vetoed_by_proposition=vetoed,
            self_contradicted=self_contradicted,
            left_propositions_ab=left_ab,
            right_propositions_ab=right_ab,
            left_propositions_ba=left_ba,
            right_propositions_ba=right_ba,
            left_answer_sha256=left_sha,
            right_answer_sha256=right_sha,
            failure_reason=";".join(disagree_reasons),
            recorded_at_utc=now_iso,
        )
    return PairwiseJudgeRecord(
        record_id=rec_id,
        task_id=task_id,
        left_candidate_id=left_id,
        right_candidate_id=right_id,
        judge_version=j_ver,
        prompt_sha256=prompt_sha,
        verification_status="verified",
        review_status="agreed",
        consensus_winner=sem_ab,
        position_consistent=True,
        winner_ab_pass=sem_ab,
        winner_ba_pass=sem_ba,
        raw_winner_ab=pass_ab.raw_winner,
        raw_winner_ba=pass_ba.raw_winner,
        vetoed_by_proposition=vetoed,
        self_contradicted=False,
        left_propositions_ab=left_ab,
        right_propositions_ab=right_ab,
        left_propositions_ba=left_ba,
        right_propositions_ba=right_ba,
        left_answer_sha256=left_sha,
        right_answer_sha256=right_sha,
        failure_reason=None,
        recorded_at_utc=now_iso,
    )


def run_pairwise_blind_judge(
    *,
    task_id: str,
    left_candidate_id: str,
    right_candidate_id: str,
    task_prompt: str,
    left_answer: str | None,
    right_answer: str | None,
    key_propositions: Sequence[TaskProposition] = (),
    answerability: Answerability = "answerable",
    evidence_summary: str = "(none provided)",
    judge_model: str = "blind-judge",
    judge_callable: JudgeCallable | None = None,
    llm_provider: LLMProvider | None = None,
    profile_id: str | None = None,
    forbidden_model_names: Sequence[str] = (),
    override_dir: Path | None = None,
    record_id: str | None = None,
) -> PairwiseJudgeRecord:
    """Run blind pairwise A/B judge in both orders; flips mark ``disagreement_review_required``."""
    now_iso = datetime.now(UTC).isoformat()
    rec_id = record_id or f"ab-{uuid.uuid4().hex[:16]}"
    text_ab, text_ba, prompt_sha, j_ver, red_left, red_right = _prepare_pairwise(
        task_prompt=task_prompt,
        left_answer=left_answer,
        right_answer=right_answer,
        key_propositions=key_propositions,
        answerability=answerability,
        evidence_summary=evidence_summary,
        judge_model=judge_model,
        forbidden_model_names=forbidden_model_names,
        override_dir=override_dir,
    )
    if is_missing_answer(left_answer) or is_missing_answer(right_answer):
        return PairwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            left_candidate_id=left_candidate_id,
            right_candidate_id=right_candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified_answer",
            review_status="missing_answer_log",
            consensus_winner=None,
            position_consistent=None,
            failure_reason="missing_candidate_answer_log",
            recorded_at_utc=now_iso,
        )
    validate_sync_judge_backend(judge_callable=judge_callable, llm_provider=llm_provider)
    left_sha = canonical_sha256({"candidate_answer": left_answer})
    right_sha = canonical_sha256({"candidate_answer": right_answer})
    try:
        out_ab = invoke_judge_sync(
            text_ab,
            judge_callable=judge_callable,
            llm_provider=llm_provider,
            profile_id=profile_id,
        )
        out_ba = invoke_judge_sync(
            text_ba,
            judge_callable=judge_callable,
            llm_provider=llm_provider,
            profile_id=profile_id,
        )
        pass_ab = parse_single_pairwise_pass(
            out_ab, key_propositions=key_propositions, text_a=red_left, text_b=red_right
        )
        pass_ba = parse_single_pairwise_pass(
            out_ba, key_propositions=key_propositions, text_a=red_right, text_b=red_left
        )
    except Exception as exc:
        return PairwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            left_candidate_id=left_candidate_id,
            right_candidate_id=right_candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified",
            review_status="parse_or_infra_error",
            consensus_winner=None,
            position_consistent=None,
            left_answer_sha256=left_sha,
            right_answer_sha256=right_sha,
            failure_reason=f"pairwise_judge_error:{type(exc).__name__}:{exc}",
            recorded_at_utc=now_iso,
        )
    return _finalize_pairwise(
        rec_id=rec_id,
        task_id=task_id,
        left_id=left_candidate_id,
        right_id=right_candidate_id,
        j_ver=j_ver,
        prompt_sha=prompt_sha,
        now_iso=now_iso,
        left_sha=left_sha,
        right_sha=right_sha,
        pass_ab=pass_ab,
        pass_ba=pass_ba,
    )


async def arun_pairwise_blind_judge(
    *,
    task_id: str,
    left_candidate_id: str,
    right_candidate_id: str,
    task_prompt: str,
    left_answer: str | None,
    right_answer: str | None,
    llm_provider: LLMProvider,
    key_propositions: Sequence[TaskProposition] = (),
    answerability: Answerability = "answerable",
    evidence_summary: str = "(none provided)",
    judge_model: str = "blind-judge",
    profile_id: str | None = None,
    forbidden_model_names: Sequence[str] = (),
    override_dir: Path | None = None,
    record_id: str | None = None,
) -> PairwiseJudgeRecord:
    """Async blind pairwise A/B judge in both orders via ``LLMProvider``."""
    now_iso = datetime.now(UTC).isoformat()
    rec_id = record_id or f"ab-{uuid.uuid4().hex[:16]}"
    text_ab, text_ba, prompt_sha, j_ver, red_left, red_right = _prepare_pairwise(
        task_prompt=task_prompt,
        left_answer=left_answer,
        right_answer=right_answer,
        key_propositions=key_propositions,
        answerability=answerability,
        evidence_summary=evidence_summary,
        judge_model=judge_model,
        forbidden_model_names=forbidden_model_names,
        override_dir=override_dir,
    )
    if is_missing_answer(left_answer) or is_missing_answer(right_answer):
        return PairwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            left_candidate_id=left_candidate_id,
            right_candidate_id=right_candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified_answer",
            review_status="missing_answer_log",
            consensus_winner=None,
            position_consistent=None,
            failure_reason="missing_candidate_answer_log",
            recorded_at_utc=now_iso,
        )
    left_sha = canonical_sha256({"candidate_answer": left_answer})
    right_sha = canonical_sha256({"candidate_answer": right_answer})
    try:
        out_ab = await invoke_judge_async(text_ab, llm_provider=llm_provider, profile_id=profile_id)
        out_ba = await invoke_judge_async(text_ba, llm_provider=llm_provider, profile_id=profile_id)
        pass_ab = parse_single_pairwise_pass(
            out_ab, key_propositions=key_propositions, text_a=red_left, text_b=red_right
        )
        pass_ba = parse_single_pairwise_pass(
            out_ba, key_propositions=key_propositions, text_a=red_right, text_b=red_left
        )
    except Exception as exc:
        return PairwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            left_candidate_id=left_candidate_id,
            right_candidate_id=right_candidate_id,
            judge_version=j_ver,
            prompt_sha256=prompt_sha,
            verification_status="unverified",
            review_status="parse_or_infra_error",
            consensus_winner=None,
            position_consistent=None,
            left_answer_sha256=left_sha,
            right_answer_sha256=right_sha,
            failure_reason=f"pairwise_judge_error:{type(exc).__name__}:{exc}",
            recorded_at_utc=now_iso,
        )
    return _finalize_pairwise(
        rec_id=rec_id,
        task_id=task_id,
        left_id=left_candidate_id,
        right_id=right_candidate_id,
        j_ver=j_ver,
        prompt_sha=prompt_sha,
        now_iso=now_iso,
        left_sha=left_sha,
        right_sha=right_sha,
        pass_ab=pass_ab,
        pass_ba=pass_ba,
    )


def calibrate_judge_on_golden_set(
    items: Sequence[GoldenCalibrationItem],
    *,
    judge_model: str = "blind-judge",
    judge_callable: JudgeCallable | None = None,
    llm_provider: LLMProvider | None = None,
    profile_id: str | None = None,
    thresholds: CalibrationThresholds | None = None,
    forbidden_model_names: Sequence[str] = (),
    override_dir: Path | None = None,
) -> JudgeCalibrationReport:
    """Measure agreement, FPR/FNR, unverified rate, and Cohen's kappa on a golden set."""
    if not items:
        raise ValueError("Golden calibration set must contain at least one item")
    validate_sync_judge_backend(judge_callable=judge_callable, llm_provider=llm_provider)
    th = thresholds or CalibrationThresholds()
    records = [
        run_pointwise_blind_judge(
            task_id=item.task_id,
            candidate_id=item.item_id,
            task_prompt=item.task_prompt,
            candidate_answer=item.candidate_answer,
            key_propositions=item.key_propositions,
            answerability=item.answerability,
            evidence_summary=item.evidence_summary,
            judge_model=judge_model,
            judge_callable=judge_callable,
            llm_provider=llm_provider,
            profile_id=profile_id,
            forbidden_model_names=forbidden_model_names,
            override_dir=override_dir,
        )
        for item in items
    ]
    return summarize_calibration(items, records, th)


async def acalibrate_judge_on_golden_set(
    items: Sequence[GoldenCalibrationItem],
    *,
    llm_provider: LLMProvider,
    judge_model: str = "blind-judge",
    profile_id: str | None = None,
    thresholds: CalibrationThresholds | None = None,
    forbidden_model_names: Sequence[str] = (),
    override_dir: Path | None = None,
) -> JudgeCalibrationReport:
    """Async golden-set calibration via ``LLMProvider`` (safe inside running event loops)."""
    if not items:
        raise ValueError("Golden calibration set must contain at least one item")
    th = thresholds or CalibrationThresholds()
    records = [
        await arun_pointwise_blind_judge(
            task_id=item.task_id,
            candidate_id=item.item_id,
            task_prompt=item.task_prompt,
            candidate_answer=item.candidate_answer,
            llm_provider=llm_provider,
            key_propositions=item.key_propositions,
            answerability=item.answerability,
            evidence_summary=item.evidence_summary,
            judge_model=judge_model,
            profile_id=profile_id,
            forbidden_model_names=forbidden_model_names,
            override_dir=override_dir,
        )
        for item in items
    ]
    return summarize_calibration(items, records, th)


__all__ = [
    "PAIRWISE_JUDGE_PROMPT",
    "POINTWISE_JUDGE_PROMPT",
    "AppendOnlyJudgeLedger",
    "BlindnessViolationError",
    "CalibrationThresholds",
    "DuplicateJudgeRevisionError",
    "GoldenCalibrationItem",
    "JudgeCallable",
    "JudgeCalibrationReport",
    "PairwiseJudgeRecord",
    "PairwiseReviewStatus",
    "PairwiseWinner",
    "PointwiseJudgeRecord",
    "PropositionJudgment",
    "RawPairwiseWinner",
    "acalibrate_judge_on_golden_set",
    "append_judge_record_to_task_case",
    "arun_pairwise_blind_judge",
    "arun_pointwise_blind_judge",
    "assert_blind_context_clean",
    "build_judge_version",
    "calibrate_judge_on_golden_set",
    "redact_model_identifiers",
    "run_pairwise_blind_judge",
    "run_pointwise_blind_judge",
]
