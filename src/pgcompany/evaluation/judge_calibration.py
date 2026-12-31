"""Anti-bias auxiliary semantic LLM judge & golden-set calibration.

Hard anti-bias & auditability invariants:
1. **Externalized prompts + version binding**: Rubric prompts live in
   ``src/pgcompany/prompts/evaluation/*.md`` (process-level cached via ``render_prompt``), and
   every judge record binds exact ``prompt_sha256`` into ``judge_version``.
2. **Strict blindness**: Model names / provider IDs are structurally excluded from blind judge
   inputs; registered ``forbidden_model_names`` are blocked from context and redacted from
   candidate text before rendering.
3. **Missing raw answer log protection**: When ``candidate_answer is None``, returns
   ``verification_status='unverified_answer'`` and ``outcome_verdict=None`` WITHOUT calling
   the judge and NEVER backfilling a reference answer.
4. **Key proposition one-vote veto**: Violating ANY required ``TaskProposition`` forces
   ``outcome_verdict='fail'`` even when ``impression_score == 0.99`` or the LLM returned ``pass``.
5. **Pairwise A/B position-swap check**: Every pairwise comparison runs ``(A, B)`` and ``(B, A)``;
   any flip yields ``review_status='disagreement_review_required'``,
   ``verification_status='unverified'``, and ``consensus_winner=None``.
6. **Strict JSON parsing & append-only history**: Malformed/non-finite JSON or transport errors
   record ``verification_status='unverified'``; newer ``judge_version`` runs only append new
   immutable rows and never overwrite prior history.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.llm import LLMProvider
from pgcompany.contracts.verification import Answerability, TaskProposition
from pgcompany.evaluation._judge_parsing import (
    BlindnessViolationError,
    DuplicateJudgeRevisionError,
    JudgeCallable,
    PairwiseJudgeRecord,
    PairwiseReviewStatus,
    PairwiseWinner,
    PointwiseJudgeRecord,
    PropositionJudgment,
    RawPairwiseWinner,
    assert_blind_context_clean,
    build_judge_version,
    invoke_judge_async,
    invoke_judge_sync,
    map_ab_to_semantic,
    parse_pointwise_payload,
    parse_single_pairwise_pass,
    redact_model_identifiers,
    serialize_propositions,
)
from pgcompany.evaluation.reliability import OutcomeVerdict
from pgcompany.prompts import render_prompt
from pgcompany.store.task_cases_repo import append_task_case_result_list_entry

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
    if candidate_answer is None:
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
    if candidate_answer is None:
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


def _finalize_pairwise(
    *,
    rec_id: str,
    task_id: str,
    left_id: str,
    right_id: str,
    j_ver: str,
    prompt_sha: str,
    now_iso: str,
    raw_ab: RawPairwiseWinner,
    eff_ab: RawPairwiseWinner,
    raw_ba: RawPairwiseWinner,
    eff_ba: RawPairwiseWinner,
) -> PairwiseJudgeRecord:
    sem_ab = map_ab_to_semantic(eff_ab, swapped=False)
    sem_ba = map_ab_to_semantic(eff_ba, swapped=True)
    if sem_ab != sem_ba:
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
            position_consistent=False,
            winner_ab_pass=sem_ab,
            winner_ba_pass=sem_ba,
            raw_winner_ab=raw_ab,
            raw_winner_ba=raw_ba,
            failure_reason=f"position_swap_flip:AB={sem_ab},BA={sem_ba}",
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
        raw_winner_ab=raw_ab,
        raw_winner_ba=raw_ba,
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
    assert_blind_context_clean(
        task_prompt=task_prompt,
        evidence_summary=evidence_summary,
        forbidden_model_names=forbidden_model_names,
    )
    now_iso = datetime.now(UTC).isoformat()
    rec_id = record_id or f"ab-{uuid.uuid4().hex[:16]}"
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
    j_ver = build_judge_version(judge_model, "pairwise_blind_judge", rendered_ab.template_sha256)
    if left_answer is None or right_answer is None:
        return PairwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            left_candidate_id=left_candidate_id,
            right_candidate_id=right_candidate_id,
            judge_version=j_ver,
            prompt_sha256=rendered_ab.template_sha256,
            verification_status="unverified_answer",
            review_status="missing_answer_log",
            consensus_winner=None,
            position_consistent=None,
            failure_reason="missing_candidate_answer_log",
            recorded_at_utc=now_iso,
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
    try:
        out_ab = invoke_judge_sync(
            rendered_ab.text,
            judge_callable=judge_callable,
            llm_provider=llm_provider,
            profile_id=profile_id,
        )
        out_ba = invoke_judge_sync(
            rendered_ba.text,
            judge_callable=judge_callable,
            llm_provider=llm_provider,
            profile_id=profile_id,
        )
        raw_ab, eff_ab = parse_single_pairwise_pass(
            out_ab, key_propositions=key_propositions, text_a=red_left, text_b=red_right
        )
        raw_ba, eff_ba = parse_single_pairwise_pass(
            out_ba, key_propositions=key_propositions, text_a=red_right, text_b=red_left
        )
    except Exception as exc:
        return PairwiseJudgeRecord(
            record_id=rec_id,
            task_id=task_id,
            left_candidate_id=left_candidate_id,
            right_candidate_id=right_candidate_id,
            judge_version=j_ver,
            prompt_sha256=rendered_ab.template_sha256,
            verification_status="unverified",
            review_status="parse_or_infra_error",
            consensus_winner=None,
            position_consistent=None,
            failure_reason=f"pairwise_judge_error:{type(exc).__name__}:{exc}",
            recorded_at_utc=now_iso,
        )
    return _finalize_pairwise(
        rec_id=rec_id,
        task_id=task_id,
        left_id=left_candidate_id,
        right_id=right_candidate_id,
        j_ver=j_ver,
        prompt_sha=rendered_ab.template_sha256,
        now_iso=now_iso,
        raw_ab=raw_ab,
        eff_ab=eff_ab,
        raw_ba=raw_ba,
        eff_ba=eff_ba,
    )


@dataclass(frozen=True)
class GoldenCalibrationItem:
    """Single human-adjudicated golden item for calibrating an auxiliary semantic judge."""

    item_id: str
    task_id: str
    task_prompt: str
    candidate_answer: str
    gold_verdict: OutcomeVerdict
    key_propositions: tuple[TaskProposition, ...] = ()
    answerability: Answerability = "answerable"
    evidence_summary: str = "(none provided)"


@dataclass(frozen=True)
class CalibrationThresholds:
    """Fail-closed calibration thresholds for promoting an auxiliary semantic judge."""

    min_verified_agreement: float = 0.85
    max_unverified_rate: float = 0.05
    max_false_positive_rate: float = 0.10


@dataclass(frozen=True)
class JudgeCalibrationReport:
    """Dual-denominator golden-set calibration metrics for one ``judge_version``."""

    judge_version: str
    prompt_sha256: str
    total_items: int
    verified_items: int
    unverified_items: int
    exact_matches: int
    false_positives: int
    false_negatives: int
    verified_agreement_rate: float | None
    all_items_agreement_rate: float
    unverified_rate: float
    false_positive_rate: float | None
    false_negative_rate: float | None
    cohen_kappa: float | None
    calibrated: bool
    failure_reasons: tuple[str, ...]
    records: tuple[PointwiseJudgeRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_version": self.judge_version,
            "prompt_sha256": self.prompt_sha256,
            "total_items": self.total_items,
            "verified_items": self.verified_items,
            "unverified_items": self.unverified_items,
            "exact_matches": self.exact_matches,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "verified_agreement_rate": self.verified_agreement_rate,
            "all_items_agreement_rate": self.all_items_agreement_rate,
            "unverified_rate": self.unverified_rate,
            "false_positive_rate": self.false_positive_rate,
            "false_negative_rate": self.false_negative_rate,
            "cohen_kappa": self.cohen_kappa,
            "calibrated": self.calibrated,
            "failure_reasons": list(self.failure_reasons),
        }


def _compute_binary_kappa(tp: int, tn: int, fp: int, fn: int) -> float | None:
    n = tp + tn + fp + fn
    if n == 0:
        return None
    p_o = (tp + tn) / n
    p_e = (((tp + fp) * (tp + fn)) + ((tn + fn) * (tn + fp))) / (n * n)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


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
    th = thresholds or CalibrationThresholds()

    records: list[PointwiseJudgeRecord] = []
    tp = tn = fp = fn = unv = 0
    for item in items:
        rec = run_pointwise_blind_judge(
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
        records.append(rec)
        if rec.verification_status != "verified" or rec.outcome_verdict is None:
            unv += 1
        elif item.gold_verdict == "pass" and rec.outcome_verdict == "pass":
            tp += 1
        elif item.gold_verdict == "fail" and rec.outcome_verdict == "fail":
            tn += 1
        elif item.gold_verdict == "fail" and rec.outcome_verdict == "pass":
            fp += 1
        else:
            fn += 1

    total = len(items)
    verified = tp + tn + fp + fn
    exact = tp + tn
    v_agree = (exact / verified) if verified > 0 else None
    all_agree = exact / total
    unv_rate = unv / total
    gold_neg = tn + fp
    gold_pos = tp + fn
    fpr = (fp / gold_neg) if gold_neg > 0 else None
    fnr = (fn / gold_pos) if gold_pos > 0 else None
    kappa = _compute_binary_kappa(tp, tn, fp, fn)

    failures: list[str] = []
    if v_agree is None or v_agree < th.min_verified_agreement:
        failures.append(f"verified_agreement_rate={v_agree} < min={th.min_verified_agreement}")
    if unv_rate > th.max_unverified_rate:
        failures.append(f"unverified_rate={unv_rate:.4f} > max={th.max_unverified_rate}")
    if fpr is not None and fpr > th.max_false_positive_rate:
        failures.append(f"false_positive_rate={fpr:.4f} > max={th.max_false_positive_rate}")

    return JudgeCalibrationReport(
        judge_version=records[0].judge_version,
        prompt_sha256=records[0].prompt_sha256,
        total_items=total,
        verified_items=verified,
        unverified_items=unv,
        exact_matches=exact,
        false_positives=fp,
        false_negatives=fn,
        verified_agreement_rate=v_agree,
        all_items_agreement_rate=all_agree,
        unverified_rate=unv_rate,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        cohen_kappa=kappa,
        calibrated=not failures,
        failure_reasons=tuple(failures),
        records=tuple(records),
    )


class AppendOnlyJudgeLedger:
    """Append-only, versioned judge history ledger (never overwrites historical verdicts)."""

    def __init__(self) -> None:
        self._records: list[PointwiseJudgeRecord | PairwiseJudgeRecord] = []
        self._record_ids: set[str] = set()

    def append(self, record: PointwiseJudgeRecord | PairwiseJudgeRecord) -> int:
        """Append ``record`` and return its 0-based revision index; refuses duplicate IDs."""
        if record.record_id in self._record_ids:
            raise DuplicateJudgeRevisionError(
                f"Append-only ledger refuses to overwrite existing record_id={record.record_id!r}"
            )
        self._record_ids.add(record.record_id)
        self._records.append(record)
        return len(self._records) - 1

    def all_records(self) -> tuple[PointwiseJudgeRecord | PairwiseJudgeRecord, ...]:
        return tuple(self._records)

    def history_for_task(
        self, task_id: str
    ) -> tuple[PointwiseJudgeRecord | PairwiseJudgeRecord, ...]:
        return tuple(r for r in self._records if r.task_id == task_id)

    def distinct_judge_versions(self) -> tuple[str, ...]:
        seen: list[str] = []
        for r in self._records:
            if r.judge_version not in seen:
                seen.append(r.judge_version)
        return tuple(seen)


def append_judge_record_to_task_case(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    case_index: int,
    record: PointwiseJudgeRecord | PairwiseJudgeRecord,
) -> tuple[dict[str, Any], ...]:
    """Atomically append one judge row into ``task_cases.result_json['judge_history']``."""
    try:
        return append_task_case_result_list_entry(
            conn,
            suite_id=suite_id,
            case_index=case_index,
            list_key="judge_history",
            entry=record.to_dict(),
            unique_id_field="record_id",
        )
    except ValueError as exc:
        raise DuplicateJudgeRevisionError(str(exc)) from exc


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
    "append_judge_record_to_task_case",
    "arun_pointwise_blind_judge",
    "assert_blind_context_clean",
    "build_judge_version",
    "calibrate_judge_on_golden_set",
    "redact_model_identifiers",
    "run_pairwise_blind_judge",
    "run_pointwise_blind_judge",
]
