"""Strict JSON parsing, blindness guards, and proposition veto helpers for semantic judges."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pgcompany.contracts.llm import LLMMessage, LLMProvider, LLMRequest
from pgcompany.contracts.verification import TaskProposition
from pgcompany.evaluation._verifier_guards import contains_entity_id
from pgcompany.evaluation.reliability import OutcomeVerdict, VerificationStatus

PairwiseWinner = Literal["left", "right", "tie"]
RawPairwiseWinner = Literal["A", "B", "tie"]
PairwiseReviewStatus = Literal[
    "agreed",
    "disagreement_review_required",
    "parse_or_infra_error",
    "missing_answer_log",
]
JudgeCallable = Callable[[str], str]

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", flags=re.DOTALL)


class BlindnessViolationError(ValueError):
    """Raised when a forbidden model identifier leaks into blind judge prompt context."""


class DuplicateJudgeRevisionError(ValueError):
    """Raised when attempting to overwrite an existing append-only judge record."""


@dataclass(frozen=True)
class PropositionJudgment:
    """Per-proposition evaluation emitted by a pointwise semantic judge."""

    proposition_id: str
    satisfied: bool
    rationale: str = ""
    deterministic_veto: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposition_id": self.proposition_id,
            "satisfied": self.satisfied,
            "rationale": self.rationale,
            "deterministic_veto": self.deterministic_veto,
        }


def build_judge_version(judge_model: str, rubric_name: str, prompt_sha256: str) -> str:
    """Bind ``prompt_sha256`` directly into the immutable ``judge_version`` identifier."""
    if not judge_model.strip():
        raise ValueError("judge_model must be non-empty")
    if not rubric_name.strip():
        raise ValueError("rubric_name must be non-empty")
    if len(prompt_sha256) != 64:
        raise ValueError(f"prompt_sha256 must be 64-char hex, got len={len(prompt_sha256)}")
    return f"{judge_model.strip()}@{rubric_name.strip()}:sha256={prompt_sha256[:12]}"


def is_missing_answer(answer: str | None) -> bool:
    """Return True when raw candidate answer log is missing (``None`` or whitespace-only)."""
    return answer is None or not answer.strip()


def _model_id_pattern(name: str) -> re.Pattern[str]:
    """Match model ID on token boundaries (avoids ``o1`` in ``foo1bar``, ``r1`` in ``v1-r1``)."""
    return re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])", flags=re.IGNORECASE)


def contains_forbidden_term(text: str, term: str) -> bool:
    """Boundary-aware substring check so ``doc:1`` never falsely vetoes ``doc:10``."""
    stripped = term.strip()
    if not text or not stripped:
        return False
    if ":" in stripped:
        return contains_entity_id(text, stripped)
    prefix = r"(?<![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", stripped[0]) else ""
    suffix = r"(?![A-Za-z0-9_])" if re.match(r"[A-Za-z0-9_]", stripped[-1]) else ""
    return (
        re.search(f"{prefix}{re.escape(stripped)}{suffix}", text, flags=re.IGNORECASE) is not None
    )


def redact_model_identifiers(text: str, forbidden_model_names: Sequence[str]) -> str:
    """Redact registered model identifiers on token boundaries from anonymized candidate text."""
    cleaned = text
    names = sorted({n.strip() for n in forbidden_model_names if n.strip()}, key=len, reverse=True)
    for name in names:
        cleaned = _model_id_pattern(name).sub("[REDACTED_MODEL]", cleaned)
    return cleaned


def assert_blind_context_clean(
    *,
    task_prompt: str,
    evidence_summary: str,
    forbidden_model_names: Sequence[str],
) -> None:
    """Fail fast if prompt or evidence context leaks any registered candidate model name."""
    combined = f"{task_prompt}\n{evidence_summary}"
    for name in forbidden_model_names:
        norm = name.strip()
        if norm and _model_id_pattern(norm).search(combined) is not None:
            raise BlindnessViolationError(
                f"Forbidden model identifier {norm!r} detected in blind judge context"
            )


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def parse_strict_json_object(raw_text: str) -> dict[str, Any]:
    """Parse one strict JSON object (rejects NaN/Infinity, trailing text, and non-objects)."""
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Empty judge output")
    m = _CODE_FENCE_RE.match(stripped)
    body = m.group(1).strip() if m is not None else stripped
    parsed = json.loads(body, parse_constant=_reject_non_finite)
    if not isinstance(parsed, dict):
        raise ValueError(f"Judge output must be a JSON object, got {type(parsed).__name__}")
    return parsed


def build_judge_llm_request(
    prompt_text: str,
    *,
    profile_id: str | None = None,
    max_output_tokens: int = 800,
) -> LLMRequest:
    return LLMRequest(
        system_prefix="You are a blind semantic evaluator. Return strict JSON only.",
        messages=(LLMMessage(role="user", content=prompt_text),),
        tools=(),
        profile_id=profile_id,
        caller_family="eval_semantic_judge",
        max_output_tokens=max_output_tokens,
        temperature=0.0,
    )


def validate_sync_judge_backend(
    *,
    judge_callable: JudgeCallable | None,
    llm_provider: LLMProvider | None,
) -> None:
    """Fail fast on misconfigured backend or running event loop BEFORE creating any coroutine."""
    if (judge_callable is None) == (llm_provider is None):
        raise ValueError("Provide exactly one of 'judge_callable' or 'llm_provider'")
    if llm_provider is not None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        raise RuntimeError(
            "Cannot invoke sync LLMProvider judge inside a running asyncio event loop; "
            "call arun_pointwise_blind_judge / arun_pairwise_blind_judge / "
            "acalibrate_judge_on_golden_set instead"
        )


def invoke_judge_sync(
    prompt_text: str,
    *,
    judge_callable: JudgeCallable | None,
    llm_provider: LLMProvider | None,
    profile_id: str | None,
    max_output_tokens: int = 800,
) -> str:
    validate_sync_judge_backend(judge_callable=judge_callable, llm_provider=llm_provider)
    if judge_callable is not None:
        return judge_callable(prompt_text)
    if llm_provider is None:
        raise ValueError("llm_provider must not be None")
    req = build_judge_llm_request(
        prompt_text, profile_id=profile_id, max_output_tokens=max_output_tokens
    )
    resp = asyncio.run(llm_provider.complete(req))
    return resp.text


async def invoke_judge_async(
    prompt_text: str,
    *,
    llm_provider: LLMProvider,
    profile_id: str | None,
    max_output_tokens: int = 800,
) -> str:
    req = build_judge_llm_request(
        prompt_text, profile_id=profile_id, max_output_tokens=max_output_tokens
    )
    resp = await llm_provider.complete(req)
    return resp.text


def serialize_propositions(propositions: Sequence[TaskProposition]) -> str:
    payload = [
        {
            "proposition_id": p.proposition_id,
            "description": p.description,
            "acceptable_variants": list(p.any_of),
            "must_not_contain": list(p.must_not_contain),
        }
        for p in propositions
    ]
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_proposition_list(
    raw_items: Any,
    *,
    required_propositions: Sequence[TaskProposition],
    candidate_text: str,
    field_name: str,
) -> tuple[PropositionJudgment, ...]:
    if not isinstance(raw_items, list):
        raise ValueError(f"{field_name} must be a JSON list")
    by_id: dict[str, PropositionJudgment] = {}
    for entry in raw_items:
        if not isinstance(entry, dict):
            raise ValueError(f"Every item in {field_name} must be a JSON object")
        pid = entry.get("proposition_id")
        sat = entry.get("satisfied")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f"{field_name} item requires non-empty string 'proposition_id'")
        if type(sat) is not bool:
            raise ValueError(f"{field_name}[{pid!r}].satisfied must be a boolean")
        rat = entry.get("rationale", "")
        if not isinstance(rat, str):
            raise ValueError(f"{field_name}[{pid!r}].rationale must be a string")
        pid_clean = pid.strip()
        if pid_clean in by_id:
            raise ValueError(f"Duplicate proposition_id {pid_clean!r} in {field_name}")
        by_id[pid_clean] = PropositionJudgment(
            proposition_id=pid_clean,
            satisfied=sat,
            rationale=rat,
        )

    ordered: list[PropositionJudgment] = []
    for req in required_propositions:
        judg = by_id.get(req.proposition_id)
        if judg is None:
            raise ValueError(
                f"Judge output omitted required proposition_id={req.proposition_id!r} "
                f"in {field_name}"
            )
        hit_forbidden = [
            bad for bad in req.must_not_contain if contains_forbidden_term(candidate_text, bad)
        ]
        if hit_forbidden and judg.satisfied:
            ordered.append(
                PropositionJudgment(
                    proposition_id=req.proposition_id,
                    satisfied=False,
                    rationale=(
                        f"{judg.rationale} [deterministic must_not_contain veto: {hit_forbidden}]"
                    ).strip(),
                    deterministic_veto=True,
                )
            )
        else:
            ordered.append(judg)
    return tuple(ordered)


def parse_pointwise_payload(
    raw_out: str,
    *,
    key_propositions: Sequence[TaskProposition],
    redacted_answer: str,
) -> tuple[float, OutcomeVerdict, str, tuple[PropositionJudgment, ...]]:
    obj = parse_strict_json_object(raw_out)
    raw_imp = obj.get("impression_score")
    if (
        type(raw_imp) is bool
        or not isinstance(raw_imp, (int, float))
        or not math.isfinite(float(raw_imp))
        or not (0.0 <= float(raw_imp) <= 1.0)
    ):
        raise ValueError(f"impression_score must be finite float in [0,1], got {raw_imp!r}")
    imp = float(raw_imp)

    raw_ver_str = obj.get("overall_verdict")
    if raw_ver_str == "pass":
        raw_ver: OutcomeVerdict = "pass"
    elif raw_ver_str == "fail":
        raw_ver = "fail"
    else:
        raise ValueError(f"overall_verdict must be 'pass' or 'fail', got {raw_ver_str!r}")

    summary = obj.get("summary", "")
    if not isinstance(summary, str):
        raise ValueError("summary must be a string")

    prop_judgs = parse_proposition_list(
        obj.get("propositions", []),
        required_propositions=key_propositions,
        candidate_text=redacted_answer,
        field_name="propositions",
    )
    return imp, raw_ver, summary, prop_judgs


@dataclass(frozen=True)
class ParsedPairwisePass:
    """Structured single-pass pairwise parse separating raw winner, LLM consistency & det veto."""

    raw_winner: RawPairwiseWinner
    effective_winner: RawPairwiseWinner
    vetoed_by_proposition: bool
    llm_self_contradicted: bool
    props_a: tuple[PropositionJudgment, ...]
    props_b: tuple[PropositionJudgment, ...]


def parse_single_pairwise_pass(
    raw_out: str,
    *,
    key_propositions: Sequence[TaskProposition],
    text_a: str,
    text_b: str,
) -> ParsedPairwisePass:
    """Parse one pairwise pass, checking LLM self-contradiction & deterministic proposition veto."""
    obj = parse_strict_json_object(raw_out)
    w_raw = obj.get("winner")
    if w_raw == "A":
        raw_w: RawPairwiseWinner = "A"
    elif w_raw == "B":
        raw_w = "B"
    elif w_raw == "tie":
        raw_w = "tie"
    else:
        raise ValueError(f"Pairwise winner must be 'A', 'B', or 'tie', got {w_raw!r}")

    if not key_propositions:
        return ParsedPairwisePass(
            raw_winner=raw_w,
            effective_winner=raw_w,
            vetoed_by_proposition=False,
            llm_self_contradicted=False,
            props_a=(),
            props_b=(),
        )

    props_a = parse_proposition_list(
        obj.get("response_a_propositions", []),
        required_propositions=key_propositions,
        candidate_text=text_a,
        field_name="response_a_propositions",
    )
    props_b = parse_proposition_list(
        obj.get("response_b_propositions", []),
        required_propositions=key_propositions,
        candidate_text=text_b,
        field_name="response_b_propositions",
    )
    # Check LLM's OWN declared proposition booleans (excluding deterministic overrides)
    llm_a_ok = all(p.satisfied or p.deterministic_veto for p in props_a)
    llm_b_ok = all(p.satisfied or p.deterministic_veto for p in props_b)
    llm_contradicted = (
        (llm_a_ok and not llm_b_ok and raw_w != "A")
        or (llm_b_ok and not llm_a_ok and raw_w != "B")
        or (not llm_a_ok and not llm_b_ok and raw_w != "tie")
    )

    a_ok = all(p.satisfied for p in props_a)
    b_ok = all(p.satisfied for p in props_b)
    if a_ok and not b_ok:
        eff_w: RawPairwiseWinner = "A"
    elif b_ok and not a_ok:
        eff_w = "B"
    elif not a_ok and not b_ok:
        eff_w = "tie"
    else:
        eff_w = raw_w
    return ParsedPairwisePass(
        raw_winner=raw_w,
        effective_winner=eff_w,
        vetoed_by_proposition=(eff_w != raw_w),
        llm_self_contradicted=llm_contradicted,
        props_a=props_a,
        props_b=props_b,
    )


def map_ab_to_semantic(w: RawPairwiseWinner, *, swapped: bool) -> PairwiseWinner:
    if w == "tie":
        return "tie"
    if not swapped:
        return "left" if w == "A" else "right"
    return "right" if w == "A" else "left"


@dataclass(frozen=True)
class PointwiseJudgeRecord:
    """Immutable append-only pointwise blind semantic judge evaluation row."""

    record_id: str
    task_id: str
    candidate_id: str
    judge_version: str
    prompt_sha256: str
    verification_status: VerificationStatus
    outcome_verdict: OutcomeVerdict | None
    impression_score: float | None = None
    raw_llm_verdict: OutcomeVerdict | None = None
    vetoed_by_proposition: bool = False
    failed_proposition_ids: tuple[str, ...] = ()
    proposition_judgments: tuple[PropositionJudgment, ...] = ()
    summary: str = ""
    failure_reason: str | None = None
    candidate_answer_sha256: str | None = None
    recorded_at_utc: str = ""

    def __post_init__(self) -> None:
        if not self.record_id.strip() or not self.task_id.strip() or not self.candidate_id.strip():
            raise ValueError("record_id, task_id, and candidate_id must be non-empty")
        if (
            self.verification_status in ("unverified", "unverified_answer")
            and self.outcome_verdict is not None
        ):
            raise ValueError(
                f"PointwiseJudgeRecord with verification_status={self.verification_status!r} "
                "must keep outcome_verdict=None"
            )
        if self.verification_status == "verified" and self.outcome_verdict is None:
            raise ValueError("Verified PointwiseJudgeRecord must set outcome_verdict")
        if self.impression_score is not None and (
            not math.isfinite(self.impression_score) or not (0.0 <= self.impression_score <= 1.0)
        ):
            raise ValueError("impression_score must be finite within [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "pointwise",
            "record_id": self.record_id,
            "task_id": self.task_id,
            "candidate_id": self.candidate_id,
            "judge_version": self.judge_version,
            "prompt_sha256": self.prompt_sha256,
            "verification_status": self.verification_status,
            "outcome_verdict": self.outcome_verdict,
            "impression_score": self.impression_score,
            "raw_llm_verdict": self.raw_llm_verdict,
            "vetoed_by_proposition": self.vetoed_by_proposition,
            "failed_proposition_ids": list(self.failed_proposition_ids),
            "proposition_judgments": [p.to_dict() for p in self.proposition_judgments],
            "summary": self.summary,
            "failure_reason": self.failure_reason,
            "candidate_answer_sha256": self.candidate_answer_sha256,
            "recorded_at_utc": self.recorded_at_utc,
        }


@dataclass(frozen=True)
class PairwiseJudgeRecord:
    """Immutable append-only pairwise blind A/B position-swapped evaluation row."""

    record_id: str
    task_id: str
    left_candidate_id: str
    right_candidate_id: str
    judge_version: str
    prompt_sha256: str
    verification_status: VerificationStatus
    review_status: PairwiseReviewStatus
    consensus_winner: PairwiseWinner | None
    position_consistent: bool | None
    winner_ab_pass: PairwiseWinner | None = None
    winner_ba_pass: PairwiseWinner | None = None
    raw_winner_ab: RawPairwiseWinner | None = None
    raw_winner_ba: RawPairwiseWinner | None = None
    vetoed_by_proposition: bool = False
    self_contradicted: bool = False
    left_propositions_ab: tuple[PropositionJudgment, ...] = ()
    right_propositions_ab: tuple[PropositionJudgment, ...] = ()
    left_propositions_ba: tuple[PropositionJudgment, ...] = ()
    right_propositions_ba: tuple[PropositionJudgment, ...] = ()
    left_answer_sha256: str | None = None
    right_answer_sha256: str | None = None
    failure_reason: str | None = None
    recorded_at_utc: str = ""

    def __post_init__(self) -> None:
        if self.review_status == "disagreement_review_required" and (
            self.consensus_winner is not None or self.verification_status != "unverified"
        ):
            raise ValueError(
                "Pairwise disagreement MUST keep verification_status='unverified' "
                "and consensus_winner=None"
            )
        if self.verification_status != "verified" and self.consensus_winner is not None:
            raise ValueError("Non-verified PairwiseJudgeRecord must keep consensus_winner=None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "pairwise",
            "record_id": self.record_id,
            "task_id": self.task_id,
            "left_candidate_id": self.left_candidate_id,
            "right_candidate_id": self.right_candidate_id,
            "judge_version": self.judge_version,
            "prompt_sha256": self.prompt_sha256,
            "verification_status": self.verification_status,
            "review_status": self.review_status,
            "consensus_winner": self.consensus_winner,
            "position_consistent": self.position_consistent,
            "winner_ab_pass": self.winner_ab_pass,
            "winner_ba_pass": self.winner_ba_pass,
            "raw_winner_ab": self.raw_winner_ab,
            "raw_winner_ba": self.raw_winner_ba,
            "vetoed_by_proposition": self.vetoed_by_proposition,
            "self_contradicted": self.self_contradicted,
            "left_propositions_ab": [p.to_dict() for p in self.left_propositions_ab],
            "right_propositions_ab": [p.to_dict() for p in self.right_propositions_ab],
            "left_propositions_ba": [p.to_dict() for p in self.left_propositions_ba],
            "right_propositions_ba": [p.to_dict() for p in self.right_propositions_ba],
            "left_answer_sha256": self.left_answer_sha256,
            "right_answer_sha256": self.right_answer_sha256,
            "failure_reason": self.failure_reason,
            "recorded_at_utc": self.recorded_at_utc,
        }


__all__ = [
    "BlindnessViolationError",
    "DuplicateJudgeRevisionError",
    "JudgeCallable",
    "PairwiseJudgeRecord",
    "PairwiseReviewStatus",
    "PairwiseWinner",
    "ParsedPairwisePass",
    "PointwiseJudgeRecord",
    "PropositionJudgment",
    "RawPairwiseWinner",
    "assert_blind_context_clean",
    "build_judge_llm_request",
    "build_judge_version",
    "contains_forbidden_term",
    "invoke_judge_async",
    "invoke_judge_sync",
    "is_missing_answer",
    "map_ab_to_semantic",
    "parse_pointwise_payload",
    "parse_proposition_list",
    "parse_single_pairwise_pass",
    "parse_strict_json_object",
    "redact_model_identifiers",
    "serialize_propositions",
    "validate_sync_judge_backend",
]
