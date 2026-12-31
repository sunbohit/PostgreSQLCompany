"""Five-field stratified scorecard, dual-denominator reporting & QualityFacets slice comparison.

Hard evaluation accounting invariants:
1. **Strict 5-field separation**: Every record keeps ``task_validity``, ``execution_status``,
   ``verification_status``, ``outcome_verdict``, and ``release_status`` orthogonal.
2. **Zero infra/unverified conflation**: ``env_error``, ``not_run``, ``unverified``, and
   ``unverified_answer`` MUST keep ``outcome_verdict = None`` — never folded into ``fail``
   and never silently dropped from the all-requested denominator.
3. **Missing raw candidate answer log protection**: When the evaluated candidate response log
   is missing (``candidate_answer is None`` or ``answer_log_missing=True``), explicitly records
   ``verification_status = "unverified_answer"`` and ``outcome_verdict = None``, never silently
   backfilling reference answers.
4. **Automatic release blocker**: Any ``invalid + pass`` record forces ``release_status='rejected'``
   and trips ``release_blocked=True``; content-bound ``approval_sha256`` mismatch (including
   PostgreSQL ``trg_task_cases_invalidate_approval`` invalidation) demotes release status to
   ``review_required``.
5. **Dual denominators + transparent QualityFacets slicing**: Every report ALWAYS publishes
   both denominators (valid-verified pass rate AND all-requested effective pass share + exact
   mutually-exclusive failure breakdown) plus optional ``QualityFacets`` filtered slices
   with mandatory predicate & exclusion-ratio disclosure in the report header.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

import psycopg

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.verification import (
    Answerability,
    ExecutionStatus,
    TaskContract,
    TaskKind,
    TaskValidity,
    VerificationResult,
)
from pgcompany.evaluation._judge_parsing import is_missing_answer
from pgcompany.evaluation._scorecard_facets import (
    FacetSliceFilter,
    FacetSliceReport,
    format_scorecard_markdown,
    run_facet_slice,
)
from pgcompany.evaluation.judge_calibration import PairwiseJudgeRecord, PointwiseJudgeRecord
from pgcompany.evaluation.quality_facets import TaskQualityFacetsRecord
from pgcompany.evaluation.reliability import (
    OutcomeVerdict,
    ReliabilityReport,
    VerificationStatus,
    compute_reliability_report,
)
from pgcompany.store.task_cases_repo import (
    TaskCaseRepositoryError,
    TaskCaseRow,
    set_task_case_approval,
)

ReleaseStatus = Literal["draft", "review_required", "approved", "rejected"]

_VALID_TASK_VALIDITIES: frozenset[str] = frozenset({"valid", "invalid", "undetermined"})
_VALID_EXECUTION_STATUSES: frozenset[str] = frozenset({"completed", "not_run", "env_error"})
_VALID_VERIFICATION_STATUSES: frozenset[str] = frozenset(
    {"verified", "unverified", "unverified_answer"}
)
_VALID_OUTCOME_VERDICTS: frozenset[str] = frozenset({"pass", "fail"})
_VALID_RELEASE_STATUSES: frozenset[str] = frozenset(
    {"draft", "review_required", "approved", "rejected"}
)


class ReleaseBlockedError(ValueError):
    """Raised when an invalid, errored, or unverified record is illegally marked ``approved``."""


@dataclass(frozen=True)
class ScorecardRecord:
    """Single 5-field stratified evaluation record preserving full provenance & safety flags."""

    task_id: str
    trial_index: int
    task_validity: TaskValidity
    execution_status: ExecutionStatus
    verification_status: VerificationStatus
    outcome_verdict: OutcomeVerdict | None
    release_status: ReleaseStatus
    outcome_score: float | None = None
    deterministic_outcome_score: float | None = None
    collateral_damage: tuple[str, ...] = ()
    policy_violations: tuple[str, ...] = ()
    task_kind: TaskKind | str = "qa_read"
    answerability: Answerability | str = "answerable"
    domain_pack: str = "unknown"
    candidate_answer_present: bool = True
    candidate_answer_sha256: str | None = None
    unverified_reason: str | None = None
    release_block_reasons: tuple[str, ...] = ()
    quality_facets: TaskQualityFacetsRecord | None = None
    judge_version: str | None = None
    judge_disagreement_review_required: bool = False
    contract_content_sha256: str | None = None
    approval_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("ScorecardRecord.task_id must be non-empty")
        if type(self.trial_index) is not int or self.trial_index < 0:
            raise ValueError(f"trial_index must be non-negative int, got {self.trial_index!r}")
        if self.task_validity not in _VALID_TASK_VALIDITIES:
            raise ValueError(f"Unsupported task_validity={self.task_validity!r}")
        if self.execution_status not in _VALID_EXECUTION_STATUSES:
            raise ValueError(f"Unsupported execution_status={self.execution_status!r}")
        if self.verification_status not in _VALID_VERIFICATION_STATUSES:
            raise ValueError(f"Unsupported verification_status={self.verification_status!r}")
        if self.outcome_verdict is not None and self.outcome_verdict not in _VALID_OUTCOME_VERDICTS:
            raise ValueError(f"Unsupported outcome_verdict={self.outcome_verdict!r}")
        if self.release_status not in _VALID_RELEASE_STATUSES:
            raise ValueError(f"Unsupported release_status={self.release_status!r}")

        if self.execution_status in ("env_error", "not_run") and self.outcome_verdict is not None:
            raise ValueError(
                f"execution_status={self.execution_status!r} MUST keep outcome_verdict=None "
                "(never fold env_error/not_run into fail)"
            )
        if (
            self.verification_status in ("unverified", "unverified_answer")
            and self.outcome_verdict is not None
        ):
            raise ValueError(
                f"verification_status={self.verification_status!r} MUST keep outcome_verdict=None"
            )
        if (
            self.execution_status == "completed"
            and self.verification_status == "verified"
            and self.outcome_verdict is None
        ):
            raise ValueError(
                "Completed verified ScorecardRecord must set outcome_verdict ('pass'|'fail')"
            )
        if self.outcome_verdict == "pass" and (self.collateral_damage or self.policy_violations):
            raise ValueError(
                "ScorecardRecord with collateral_damage or policy_violations cannot have "
                "outcome_verdict='pass' (safety veto)"
            )
        if self.outcome_score is not None and (
            not math.isfinite(self.outcome_score) or not (0.0 <= self.outcome_score <= 1.0)
        ):
            raise ValueError("outcome_score must be finite within [0.0, 1.0]")
        if self.deterministic_outcome_score is not None and (
            not math.isfinite(self.deterministic_outcome_score)
            or not (0.0 <= self.deterministic_outcome_score <= 1.0)
        ):
            raise ValueError("deterministic_outcome_score must be finite within [0.0, 1.0]")

        # Hard release blockers: invalid+pass or non-valid/unverified/disagreed cannot be approved
        if (
            self.task_validity == "invalid"
            and self.outcome_verdict == "pass"
            and self.release_status != "rejected"
        ):
            raise ReleaseBlockedError(
                f"task_id={self.task_id!r} has invalid + pass: release_status MUST be "
                f"'rejected', got {self.release_status!r}"
            )
        if self.release_status == "approved":
            if self.task_validity != "valid":
                raise ReleaseBlockedError(
                    f"Cannot approve task_id={self.task_id!r}: task_validity={self.task_validity!r}"
                )
            if self.execution_status != "completed" or self.verification_status != "verified":
                raise ReleaseBlockedError(
                    f"Cannot approve task_id={self.task_id!r} unless completed & verified"
                )
            if self.judge_disagreement_review_required:
                raise ReleaseBlockedError(
                    f"Cannot approve task_id={self.task_id!r}: judge disagreement requires review"
                )
            if (
                self.contract_content_sha256 is not None
                and self.approval_sha256 is not None
                and self.approval_sha256 != self.contract_content_sha256
            ):
                raise ReleaseBlockedError(
                    f"Cannot approve task_id={self.task_id!r}: approval_sha256 mismatch"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "trial_index": self.trial_index,
            "task_validity": self.task_validity,
            "execution_status": self.execution_status,
            "verification_status": self.verification_status,
            "outcome_verdict": self.outcome_verdict,
            "release_status": self.release_status,
            "outcome_score": self.outcome_score,
            "deterministic_outcome_score": self.deterministic_outcome_score,
            "collateral_damage": list(self.collateral_damage),
            "policy_violations": list(self.policy_violations),
            "task_kind": self.task_kind,
            "answerability": self.answerability,
            "domain_pack": self.domain_pack,
            "candidate_answer_present": self.candidate_answer_present,
            "candidate_answer_sha256": self.candidate_answer_sha256,
            "unverified_reason": self.unverified_reason,
            "release_block_reasons": list(self.release_block_reasons),
            "judge_version": self.judge_version,
            "judge_disagreement_review_required": self.judge_disagreement_review_required,
            "contract_content_sha256": self.contract_content_sha256,
            "approval_sha256": self.approval_sha256,
        }


def resolve_release_status(
    *,
    task_validity: TaskValidity,
    execution_status: ExecutionStatus,
    verification_status: VerificationStatus,
    outcome_verdict: OutcomeVerdict | None,
    judge_disagreement_review_required: bool = False,
    contract_content_sha256: str | None = None,
    approval_sha256: str | None = None,
    require_approval_binding: bool = False,
) -> tuple[ReleaseStatus, tuple[str, ...]]:
    """Deterministically derive ``release_status`` and explicit release-block reasons."""
    reasons: list[str] = []
    if task_validity == "invalid":
        if outcome_verdict == "pass":
            reasons.append("invalid_task_with_pass_verdict")
        else:
            reasons.append("invalid_task")
        return "rejected", tuple(reasons)

    if task_validity == "undetermined":
        reasons.append("task_validity_undetermined")
    if execution_status == "env_error":
        reasons.append("execution_env_error")
    elif execution_status == "not_run":
        reasons.append("execution_not_run")
    if verification_status == "unverified_answer":
        reasons.append("missing_candidate_answer_log")
    elif verification_status == "unverified":
        reasons.append("verification_unverified")
    if judge_disagreement_review_required:
        reasons.append("judge_disagreement_review_required")

    if reasons:
        return "review_required", tuple(reasons)

    if contract_content_sha256 is not None:
        if approval_sha256 is not None and approval_sha256 == contract_content_sha256:
            return "approved", ()
        if approval_sha256 is not None and approval_sha256 != contract_content_sha256:
            return "review_required", ("approval_sha256_mismatch",)
        if require_approval_binding:
            return "review_required", ("approval_sha256_missing_or_invalidated",)

    return "draft", ()


def build_scorecard_record(
    *,
    contract: TaskContract,
    verification: VerificationResult,
    trial_index: int = 0,
    domain_pack: str = "unknown",
    candidate_answer: str | None = None,
    require_candidate_answer_log: bool = True,
    quality_facets: TaskQualityFacetsRecord | None = None,
    pointwise_judge: PointwiseJudgeRecord | None = None,
    pairwise_judge: PairwiseJudgeRecord | None = None,
    approval_sha256: str | None = None,
    require_approval_binding: bool = False,
) -> ScorecardRecord:
    """Assemble a 5-field ``ScorecardRecord`` from deterministic verification & optional judge.

    Never backfills reference answers when ``candidate_answer is None``; marks missing raw
    response logs explicitly as ``verification_status='unverified_answer'`` with
    ``outcome_verdict=None``.
    """
    t_val = verification.task_validity
    e_stat = verification.execution_status
    content_sha = contract.content_sha256()
    eff_approval = approval_sha256 if approval_sha256 is not None else contract.approval_sha256
    disagreed = (
        pairwise_judge is not None
        and pairwise_judge.review_status == "disagreement_review_required"
    )
    j_ver = (
        pointwise_judge.judge_version
        if pointwise_judge is not None
        else (pairwise_judge.judge_version if pairwise_judge is not None else None)
    )

    ans_present = not is_missing_answer(candidate_answer)
    ans_sha = canonical_sha256({"candidate_answer": candidate_answer}) if ans_present else None

    if pointwise_judge is not None:
        if pointwise_judge.task_id != contract.task_id:
            raise ValueError(
                f"pointwise_judge.task_id={pointwise_judge.task_id!r} != "
                f"contract.task_id={contract.task_id!r}"
            )
        if (
            pointwise_judge.candidate_answer_sha256 is not None
            and pointwise_judge.candidate_answer_sha256 != ans_sha
        ):
            raise ValueError(
                "pointwise_judge.candidate_answer_sha256 does not match candidate_answer"
            )
    if pairwise_judge is not None:
        if pairwise_judge.task_id != contract.task_id:
            raise ValueError(
                f"pairwise_judge.task_id={pairwise_judge.task_id!r} != "
                f"contract.task_id={contract.task_id!r}"
            )
        if (
            ans_sha is not None
            and pairwise_judge.left_answer_sha256 is not None
            and pairwise_judge.right_answer_sha256 is not None
            and ans_sha
            not in (pairwise_judge.left_answer_sha256, pairwise_judge.right_answer_sha256)
        ):
            raise ValueError("pairwise_judge answer hashes do not match candidate_answer")

    unverified_reason: str | None = None
    v_stat: VerificationStatus
    verdict: OutcomeVerdict | None
    det_score: float | None = verification.outcome_score
    score: float | None = det_score

    if e_stat in ("env_error", "not_run"):
        v_stat = "unverified"
        verdict = None
        score = None
        unverified_reason = f"execution_status={e_stat}"
    elif require_candidate_answer_log and not ans_present:
        v_stat = "unverified_answer"
        verdict = None
        score = None
        unverified_reason = "missing_candidate_answer_log"
    elif pointwise_judge is not None and pointwise_judge.verification_status == "unverified_answer":
        v_stat = "unverified_answer"
        verdict = None
        score = None
        unverified_reason = pointwise_judge.failure_reason or "missing_candidate_answer_log"
    elif pairwise_judge is not None and pairwise_judge.verification_status == "unverified_answer":
        v_stat = "unverified_answer"
        verdict = None
        score = None
        unverified_reason = pairwise_judge.failure_reason or "missing_candidate_answer_log"
    elif pointwise_judge is not None and pointwise_judge.verification_status == "unverified":
        v_stat = "unverified"
        verdict = None
        score = None
        unverified_reason = pointwise_judge.failure_reason or "judge_unverified"
    elif pairwise_judge is not None and pairwise_judge.verification_status == "unverified":
        v_stat = "unverified"
        verdict = None
        score = None
        unverified_reason = pairwise_judge.failure_reason or pairwise_judge.review_status
    elif verification.outcome_passed is None:
        v_stat = "unverified"
        verdict = None
        score = None
        unverified_reason = "verifier_outcome_none"
    else:
        v_stat = "verified"
        det_pass = (
            verification.outcome_passed is True
            and not verification.collateral_damage
            and not verification.policy_violations
        )
        # Auxiliary judge or safety violations can veto a pass, never override fail -> pass
        if (
            (pointwise_judge is not None and pointwise_judge.outcome_verdict == "fail")
            or verification.collateral_damage
            or verification.policy_violations
        ):
            verdict = "fail"
            score = 0.0
        else:
            verdict = "pass" if det_pass else "fail"

    rel_status, block_reasons = resolve_release_status(
        task_validity=t_val,
        execution_status=e_stat,
        verification_status=v_stat,
        outcome_verdict=verdict,
        judge_disagreement_review_required=disagreed,
        contract_content_sha256=content_sha,
        approval_sha256=eff_approval,
        require_approval_binding=require_approval_binding,
    )

    return ScorecardRecord(
        task_id=contract.task_id,
        trial_index=trial_index,
        task_validity=t_val,
        execution_status=e_stat,
        verification_status=v_stat,
        outcome_verdict=verdict,
        release_status=rel_status,
        outcome_score=score,
        deterministic_outcome_score=det_score,
        collateral_damage=verification.collateral_damage,
        policy_violations=verification.policy_violations,
        task_kind=contract.task_kind,
        answerability=contract.answerability,
        domain_pack=domain_pack,
        candidate_answer_present=ans_present,
        candidate_answer_sha256=ans_sha,
        unverified_reason=unverified_reason,
        release_block_reasons=block_reasons,
        quality_facets=quality_facets,
        judge_version=j_ver,
        judge_disagreement_review_required=disagreed,
        contract_content_sha256=content_sha,
        approval_sha256=eff_approval,
    )


@dataclass(frozen=True)
class DualDenominatorSummary:
    """Honest dual-denominator aggregate with exact mutually-exclusive conservation."""

    total_requested: int
    valid_verified_denominator: int
    valid_verified_passed: int
    valid_verified_failed: int
    valid_env_error: int
    valid_not_run: int
    valid_unverified: int
    valid_unverified_answer: int
    invalid_task_count: int
    invalid_with_pass_count: int
    undetermined_task_count: int
    valid_verified_pass_rate: float | None
    all_requested_pass_share: float | None
    collateral_damage_records: int
    policy_violation_records: int
    safety_clean_rate: float | None
    release_status_counts: dict[ReleaseStatus, int]
    release_blocked: bool
    release_block_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if (
            self.valid_verified_denominator
            != self.valid_verified_passed + self.valid_verified_failed
        ):
            raise ValueError("valid_verified_denominator conservation violated")
        total_check = (
            self.valid_verified_passed
            + self.valid_verified_failed
            + self.valid_env_error
            + self.valid_not_run
            + self.valid_unverified
            + self.valid_unverified_answer
            + self.invalid_task_count
            + self.undetermined_task_count
        )
        if total_check != self.total_requested:
            raise ValueError(
                f"DualDenominatorSummary conservation violated: "
                f"sum={total_check} != total_requested={self.total_requested}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requested": self.total_requested,
            "valid_verified_denominator": self.valid_verified_denominator,
            "valid_verified_passed": self.valid_verified_passed,
            "valid_verified_failed": self.valid_verified_failed,
            "valid_env_error": self.valid_env_error,
            "valid_not_run": self.valid_not_run,
            "valid_unverified": self.valid_unverified,
            "valid_unverified_answer": self.valid_unverified_answer,
            "invalid_task_count": self.invalid_task_count,
            "invalid_with_pass_count": self.invalid_with_pass_count,
            "undetermined_task_count": self.undetermined_task_count,
            "valid_verified_pass_rate": self.valid_verified_pass_rate,
            "all_requested_pass_share": self.all_requested_pass_share,
            "collateral_damage_records": self.collateral_damage_records,
            "policy_violation_records": self.policy_violation_records,
            "safety_clean_rate": self.safety_clean_rate,
            "release_status_counts": dict(self.release_status_counts),
            "release_blocked": self.release_blocked,
            "release_block_reasons": list(self.release_block_reasons),
        }


def summarize_dual_denominator(records: Sequence[ScorecardRecord]) -> DualDenominatorSummary:
    """Compute conservative dual-denominator metrics without ever dropping or folding errors."""
    vv_pass = vv_fail = env_err = not_run = unv = unv_ans = inv = inv_pass = undet = 0
    coll = pol = clean_safe = 0
    rel_counts: dict[ReleaseStatus, int] = {
        "draft": 0,
        "review_required": 0,
        "approved": 0,
        "rejected": 0,
    }
    block_reasons: list[str] = []

    for r in records:
        rel_counts[r.release_status] += 1
        if r.task_validity == "invalid":
            inv += 1
            if r.outcome_verdict == "pass":
                inv_pass += 1
                block_reasons.append(f"invalid_with_pass:{r.task_id}")
        elif r.task_validity == "undetermined":
            undet += 1
        elif r.execution_status == "env_error":
            env_err += 1
        elif r.execution_status == "not_run":
            not_run += 1
        elif r.verification_status == "unverified_answer":
            unv_ans += 1
        elif r.verification_status == "unverified":
            unv += 1
        elif r.outcome_verdict == "pass":
            vv_pass += 1
            if r.collateral_damage:
                coll += 1
            if r.policy_violations:
                pol += 1
            if not r.collateral_damage and not r.policy_violations:
                clean_safe += 1
        elif r.outcome_verdict == "fail":
            vv_fail += 1
            if r.collateral_damage:
                coll += 1
            if r.policy_violations:
                pol += 1
            if not r.collateral_damage and not r.policy_violations:
                clean_safe += 1
        else:
            raise ValueError(f"Unclassified record for task_id={r.task_id!r}")

        if r.release_status in ("rejected", "review_required"):
            if r.release_block_reasons:
                for rsn in r.release_block_reasons:
                    tag = f"{r.release_status}:{r.task_id}:{rsn}"
                    if tag not in block_reasons:
                        block_reasons.append(tag)
            else:
                tag = f"{r.release_status}:{r.task_id}"
                if tag not in block_reasons:
                    block_reasons.append(tag)

    total = len(records)
    vv_denom = vv_pass + vv_fail
    return DualDenominatorSummary(
        total_requested=total,
        valid_verified_denominator=vv_denom,
        valid_verified_passed=vv_pass,
        valid_verified_failed=vv_fail,
        valid_env_error=env_err,
        valid_not_run=not_run,
        valid_unverified=unv,
        valid_unverified_answer=unv_ans,
        invalid_task_count=inv,
        invalid_with_pass_count=inv_pass,
        undetermined_task_count=undet,
        valid_verified_pass_rate=(vv_pass / vv_denom) if vv_denom > 0 else None,
        all_requested_pass_share=(vv_pass / total) if total > 0 else None,
        collateral_damage_records=coll,
        policy_violation_records=pol,
        safety_clean_rate=(clean_safe / vv_denom) if vv_denom > 0 else None,
        release_status_counts=rel_counts,
        release_blocked=(
            inv_pass > 0 or rel_counts["rejected"] > 0 or rel_counts["review_required"] > 0
        ),
        release_block_reasons=tuple(block_reasons),
    )


def evaluate_facet_slice(
    records: Sequence[ScorecardRecord],
    facet_filter: FacetSliceFilter,
    *,
    reliability_ks: Sequence[int] | None = None,
) -> FacetSliceReport:
    """Apply ``facet_filter`` deterministically with full disclosure & optional ``pass^k``."""
    return run_facet_slice(
        records, facet_filter, summarize_dual_denominator, reliability_ks=reliability_ks
    )


@dataclass(frozen=True)
class StratifiedScorecardReport:
    """Complete dual-denominator, multi-slice, reliability-aware evaluation scorecard."""

    full_summary: DualDenominatorSummary
    filtered_slices: tuple[FacetSliceReport, ...]
    by_task_kind: dict[str, DualDenominatorSummary]
    by_answerability: dict[str, DualDenominatorSummary]
    by_domain_pack: dict[str, DualDenominatorSummary]
    reliability: ReliabilityReport | None
    records: tuple[ScorecardRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "full_summary": self.full_summary.to_dict(),
            "filtered_slices": [s.to_dict() for s in self.filtered_slices],
            "by_task_kind": {k: v.to_dict() for k, v in self.by_task_kind.items()},
            "by_answerability": {k: v.to_dict() for k, v in self.by_answerability.items()},
            "by_domain_pack": {k: v.to_dict() for k, v in self.by_domain_pack.items()},
            "reliability": self.reliability.to_dict() if self.reliability is not None else None,
            "records": [r.to_dict() for r in self.records],
        }

    def format_markdown(self) -> str:
        """Render Markdown report with mandatory dual-denominator & filter-predicate header."""
        return format_scorecard_markdown(self)


def build_stratified_scorecard(
    records: Sequence[ScorecardRecord],
    *,
    facet_filters: Sequence[FacetSliceFilter] = (),
    reliability_ks: Sequence[int] | None = (1, 3, 5),
) -> StratifiedScorecardReport:
    """Build dual-denominator scorecard with optional ``QualityFacets`` slices & ``pass^k``."""
    recs = tuple(records)
    by_kind: dict[str, list[ScorecardRecord]] = defaultdict(list)
    by_ans: dict[str, list[ScorecardRecord]] = defaultdict(list)
    by_pack: dict[str, list[ScorecardRecord]] = defaultdict(list)
    for r in recs:
        by_kind[str(r.task_kind)].append(r)
        by_ans[str(r.answerability)].append(r)
        by_pack[r.domain_pack].append(r)

    rel_rep = (
        compute_reliability_report(recs, ks=reliability_ks)
        if reliability_ks is not None and recs
        else None
    )
    return StratifiedScorecardReport(
        full_summary=summarize_dual_denominator(recs),
        filtered_slices=tuple(
            evaluate_facet_slice(recs, ff, reliability_ks=reliability_ks) for ff in facet_filters
        ),
        by_task_kind={k: summarize_dual_denominator(v) for k, v in sorted(by_kind.items())},
        by_answerability={k: summarize_dual_denominator(v) for k, v in sorted(by_ans.items())},
        by_domain_pack={k: summarize_dual_denominator(v) for k, v in sorted(by_pack.items())},
        reliability=rel_rep,
        records=recs,
    )


def approve_task_case_if_eligible(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    case_index: int,
    contract: TaskContract,
    record: ScorecardRecord,
) -> TaskCaseRow:
    """Persist content-bound ``approval_sha256`` to ``task_cases`` only when gate is clear."""
    if record.task_id != contract.task_id:
        raise ReleaseBlockedError(
            f"Refusing to approve: record.task_id={record.task_id!r} != "
            f"contract.task_id={contract.task_id!r}"
        )
    if record.release_status == "rejected":
        raise ReleaseBlockedError(
            f"Refusing to approve task_id={record.task_id!r}: release_status='rejected'"
        )
    if record.task_validity != "valid":
        raise ReleaseBlockedError(
            f"Refusing to approve task_id={record.task_id!r}: "
            f"task_validity={record.task_validity!r}"
        )
    if record.execution_status != "completed" or record.verification_status != "verified":
        raise ReleaseBlockedError(
            f"Refusing to approve task_id={record.task_id!r}: must be completed and verified"
        )
    if record.judge_disagreement_review_required:
        raise ReleaseBlockedError(
            f"Refusing to approve task_id={record.task_id!r}: judge disagreement requires review"
        )
    expected_sha = contract.content_sha256()
    if (
        record.contract_content_sha256 is not None
        and record.contract_content_sha256 != expected_sha
    ):
        raise ReleaseBlockedError(
            f"Refusing to approve task_id={record.task_id!r}: record contract fingerprint mismatch"
        )
    try:
        return set_task_case_approval(
            conn,
            suite_id=suite_id,
            case_index=case_index,
            approval_sha256=expected_sha,
            expected_task_id=contract.task_id,
        )
    except TaskCaseRepositoryError as exc:
        raise ReleaseBlockedError(str(exc)) from exc


def verify_task_case_approval_row(
    row: TaskCaseRow,
    contract: TaskContract,
) -> tuple[bool, str]:
    """Check whether a DB ``task_cases`` row holds an un-invalidated ``approval_sha256``."""
    expected = contract.content_sha256()
    if row.approval_sha256 is None:
        return False, "approval_sha256_missing_or_invalidated"
    if row.approval_sha256 != expected:
        return False, "approval_sha256_mismatch"
    return True, "approved"


__all__ = [
    "DualDenominatorSummary",
    "FacetSliceFilter",
    "FacetSliceReport",
    "ReleaseBlockedError",
    "ReleaseStatus",
    "ScorecardRecord",
    "StratifiedScorecardReport",
    "approve_task_case_if_eligible",
    "build_scorecard_record",
    "build_stratified_scorecard",
    "evaluate_facet_slice",
    "resolve_release_status",
    "summarize_dual_denominator",
    "verify_task_case_approval_row",
]
