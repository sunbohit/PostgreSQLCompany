"""Unbiased finite-trial ``pass@k`` and ``pass^k`` reliability estimators.

Hard statistical invariants:
1. Exact integer combinatorics (``math.comb``) — zero floating-point factorial overflow:
   - ``pass@k = 1 - C(n - c, k) / C(n, k)`` (exploration capability across ``k`` trials).
   - ``pass^k = C(c, k) / C(n, k)`` (consistent reliability across ``k`` consecutive trials).
2. Strict separation of infrastructure/unverified trials: ``env_error``, ``not_run``,
   ``unverified``, ``unverified_answer``, and ``task_validity != 'valid'`` trials are NEVER
   folded into ``fail`` and NEVER silently omitted — every scenario retains full trial counts
   and explicitly reports ``None`` for any ``k > valid_verified_trials``.
3. Always preserves per-scenario breakdowns alongside macro aggregates so multi-trial variance
   and flaky scenarios stay transparent.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, Protocol

from pgcompany.contracts.verification import ExecutionStatus, TaskValidity

VerificationStatus = Literal["verified", "unverified", "unverified_answer"]
OutcomeVerdict = Literal["pass", "fail"]

_VALID_TASK_VALIDITIES: frozenset[str] = frozenset({"valid", "invalid", "undetermined"})
_VALID_EXECUTION_STATUSES: frozenset[str] = frozenset({"completed", "not_run", "env_error"})
_VALID_VERIFICATION_STATUSES: frozenset[str] = frozenset(
    {"verified", "unverified", "unverified_answer"}
)
_VALID_OUTCOME_VERDICTS: frozenset[str] = frozenset({"pass", "fail"})


def _validate_nck(n: int, c: int, k: int) -> None:
    if type(n) is not int or n < 1:
        raise ValueError(f"n must be an integer >= 1, got {n!r}")
    if type(c) is not int or not (0 <= c <= n):
        raise ValueError(f"c must be an integer in [0, {n}], got {c!r}")
    if type(k) is not int or not (1 <= k <= n):
        raise ValueError(f"k must be an integer in [1, {n}], got {k!r}")


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact unbiased finite-trial estimator ``pass@k = 1 - C(n - c, k) / C(n, k)``."""
    _validate_nck(n, c, k)
    if n - c < k:
        return 1.0
    if c == 0:
        return 0.0
    return float(Fraction(1, 1) - Fraction(math.comb(n - c, k), math.comb(n, k)))


def unbiased_pass_pow_k(n: int, c: int, k: int) -> float:
    """Exact unbiased finite-trial estimator ``pass^k = C(c, k) / C(n, k)``."""
    _validate_nck(n, c, k)
    if c < k:
        return 0.0
    if c == n:
        return 1.0
    return float(Fraction(math.comb(c, k), math.comb(n, k)))


class TrialLike(Protocol):
    """Minimal structural interface accepted by ``compute_reliability_report``."""

    @property
    def task_id(self) -> str: ...

    @property
    def trial_index(self) -> int: ...

    @property
    def task_validity(self) -> TaskValidity: ...

    @property
    def execution_status(self) -> ExecutionStatus: ...

    @property
    def verification_status(self) -> VerificationStatus: ...

    @property
    def outcome_verdict(self) -> OutcomeVerdict | None: ...


@dataclass(frozen=True)
class TrialOutcome:
    """Single trial observation for multi-trial ``pass@k`` / ``pass^k`` reliability analysis."""

    task_id: str
    trial_index: int
    task_validity: TaskValidity = "valid"
    execution_status: ExecutionStatus = "completed"
    verification_status: VerificationStatus = "verified"
    outcome_verdict: OutcomeVerdict | None = None

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("TrialOutcome.task_id must be non-empty")
        if type(self.trial_index) is not int or self.trial_index < 0:
            raise ValueError(
                f"TrialOutcome.trial_index must be a non-negative int, got {self.trial_index!r}"
            )
        if self.task_validity not in _VALID_TASK_VALIDITIES:
            raise ValueError(f"Unsupported task_validity={self.task_validity!r}")
        if self.execution_status not in _VALID_EXECUTION_STATUSES:
            raise ValueError(f"Unsupported execution_status={self.execution_status!r}")
        if self.verification_status not in _VALID_VERIFICATION_STATUSES:
            raise ValueError(f"Unsupported verification_status={self.verification_status!r}")
        if self.outcome_verdict is not None and self.outcome_verdict not in _VALID_OUTCOME_VERDICTS:
            raise ValueError(f"Unsupported outcome_verdict={self.outcome_verdict!r}")
        if self.execution_status in ("env_error", "not_run") and self.outcome_verdict is not None:
            raise ValueError(
                f"TrialOutcome with execution_status={self.execution_status!r} MUST keep "
                "outcome_verdict=None (never fold env_error/not_run into fail)"
            )
        if (
            self.verification_status in ("unverified", "unverified_answer")
            and self.outcome_verdict is not None
        ):
            raise ValueError(
                f"TrialOutcome with verification_status={self.verification_status!r} MUST keep "
                "outcome_verdict=None"
            )
        if (
            self.task_validity == "valid"
            and self.execution_status == "completed"
            and self.verification_status == "verified"
            and self.outcome_verdict is None
        ):
            raise ValueError(
                "Valid completed verified TrialOutcome must specify outcome_verdict ('pass'|'fail')"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "trial_index": self.trial_index,
            "task_validity": self.task_validity,
            "execution_status": self.execution_status,
            "verification_status": self.verification_status,
            "outcome_verdict": self.outcome_verdict,
        }


@dataclass(frozen=True)
class ScenarioReliability:
    """Per-scenario reliability breakdown with exact trial counts and ``pass@k / pass^k``."""

    task_id: str
    total_trials: int
    valid_verified_trials: int
    passed_trials: int
    failed_trials: int
    env_error_trials: int
    not_run_trials: int
    unverified_trials: int
    unverified_answer_trials: int
    invalid_task_trials: int
    undetermined_task_trials: int
    pass_at_k: dict[int, float | None]
    pass_pow_k: dict[int, float | None]

    def __post_init__(self) -> None:
        accounted = (
            self.passed_trials
            + self.failed_trials
            + self.env_error_trials
            + self.not_run_trials
            + self.unverified_trials
            + self.unverified_answer_trials
            + self.invalid_task_trials
            + self.undetermined_task_trials
        )
        if self.valid_verified_trials != self.passed_trials + self.failed_trials:
            raise ValueError("valid_verified_trials must equal passed_trials + failed_trials")
        if accounted != self.total_trials:
            raise ValueError(
                f"Trial accounting mismatch for {self.task_id!r}: "
                f"sum={accounted} != total_trials={self.total_trials}"
            )

    @property
    def all_trials_valid_verified(self) -> bool:
        return self.valid_verified_trials == self.total_trials and self.total_trials > 0

    @property
    def valid_verified_pass_rate(self) -> float | None:
        if self.valid_verified_trials == 0:
            return None
        return self.passed_trials / self.valid_verified_trials

    @property
    def all_trials_pass_share(self) -> float | None:
        if self.total_trials == 0:
            return None
        return self.passed_trials / self.total_trials

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "total_trials": self.total_trials,
            "valid_verified_trials": self.valid_verified_trials,
            "passed_trials": self.passed_trials,
            "failed_trials": self.failed_trials,
            "env_error_trials": self.env_error_trials,
            "not_run_trials": self.not_run_trials,
            "unverified_trials": self.unverified_trials,
            "unverified_answer_trials": self.unverified_answer_trials,
            "invalid_task_trials": self.invalid_task_trials,
            "undetermined_task_trials": self.undetermined_task_trials,
            "valid_verified_pass_rate": self.valid_verified_pass_rate,
            "all_trials_pass_share": self.all_trials_pass_share,
            "pass_at_k": {str(k): v for k, v in self.pass_at_k.items()},
            "pass_pow_k": {str(k): v for k, v in self.pass_pow_k.items()},
        }


@dataclass(frozen=True)
class ReliabilityReport:
    """Multi-scenario ``pass@k`` & ``pass^k`` reliability report with full infra disclosure."""

    ks: tuple[int, ...]
    scenarios: tuple[ScenarioReliability, ...]
    total_scenarios: int
    total_trials: int
    valid_verified_trials: int
    passed_trials: int
    failed_trials: int
    env_error_trials: int
    not_run_trials: int
    unverified_trials: int
    unverified_answer_trials: int
    invalid_task_trials: int
    undetermined_task_trials: int
    infra_affected_scenarios: int
    infra_error_rate: float
    infra_warning_threshold: float
    high_infra_contamination_warning: bool
    eligible_scenarios_by_k: dict[int, int]
    excluded_scenarios_by_k: dict[int, int]
    mean_pass_at_k: dict[int, float | None]
    mean_pass_pow_k: dict[int, float | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ks": list(self.ks),
            "total_scenarios": self.total_scenarios,
            "total_trials": self.total_trials,
            "valid_verified_trials": self.valid_verified_trials,
            "passed_trials": self.passed_trials,
            "failed_trials": self.failed_trials,
            "env_error_trials": self.env_error_trials,
            "not_run_trials": self.not_run_trials,
            "unverified_trials": self.unverified_trials,
            "unverified_answer_trials": self.unverified_answer_trials,
            "invalid_task_trials": self.invalid_task_trials,
            "undetermined_task_trials": self.undetermined_task_trials,
            "infra_affected_scenarios": self.infra_affected_scenarios,
            "infra_error_rate": self.infra_error_rate,
            "infra_warning_threshold": self.infra_warning_threshold,
            "high_infra_contamination_warning": self.high_infra_contamination_warning,
            "eligible_scenarios_by_k": {str(k): v for k, v in self.eligible_scenarios_by_k.items()},
            "excluded_scenarios_by_k": {str(k): v for k, v in self.excluded_scenarios_by_k.items()},
            "mean_pass_at_k": {str(k): v for k, v in self.mean_pass_at_k.items()},
            "mean_pass_pow_k": {str(k): v for k, v in self.mean_pass_pow_k.items()},
            "scenarios": [s.to_dict() for s in self.scenarios],
        }

    def format_markdown(self) -> str:
        """Render concise Markdown reliability table with explicit eligibility disclosure."""
        lines: list[str] = ["### Reliability Summary (`pass@k` vs `pass^k`)"]
        if self.high_infra_contamination_warning:
            lines.append(
                f"> **WARNING (High Infra Contamination / Survivor Bias Risk)**: "
                f"`env_error` rate is `{100.0 * self.infra_error_rate:.1f}%` "
                f"(`{self.env_error_trials}/{self.total_trials}` > "
                f"`{100.0 * self.infra_warning_threshold:.1f}%`). "
                "Reported `pass@k` / `pass^k` may overestimate reliability if timeouts "
                "correlate with harder scenarios."
            )
        lines.extend(
            [
                f"- Scenarios: `{self.total_scenarios}` "
                f"(infra-affected: `{self.infra_affected_scenarios}`)",
                f"- Trials: `{self.total_trials}` total | "
                f"`{self.valid_verified_trials}` valid-verified "
                f"(`{self.passed_trials}` pass, `{self.failed_trials}` fail) | "
                f"`{self.env_error_trials}` env_error "
                f"(`{100.0 * self.infra_error_rate:.1f}%`) | "
                f"`{self.not_run_trials}` not_run | "
                f"`{self.unverified_trials}` unverified | "
                f"`{self.unverified_answer_trials}` unverified_answer",
                "",
                "| k | Eligible / Total Scenarios | Mean `pass@k` | Mean `pass^k` |",
                "|---:|---:|---:|---:|",
            ]
        )
        for k in self.ks:
            el = self.eligible_scenarios_by_k[k]
            p_at = self.mean_pass_at_k[k]
            p_pw = self.mean_pass_pow_k[k]
            s_at = f"{p_at:.4f}" if p_at is not None else "N/A"
            s_pw = f"{p_pw:.4f}" if p_pw is not None else "N/A"
            lines.append(f"| {k} | {el} / {self.total_scenarios} | {s_at} | {s_pw} |")
        return "\n".join(lines)


def _normalize_ks(ks: Sequence[int]) -> tuple[int, ...]:
    if not ks:
        raise ValueError("ks must contain at least one positive integer")
    out: list[int] = []
    for k in ks:
        if type(k) is not int or k < 1:
            raise ValueError(f"Every k in ks must be an integer >= 1, got {k!r}")
        if k not in out:
            out.append(k)
    return tuple(sorted(out))


def compute_reliability_report(
    trials: Sequence[TrialLike],
    *,
    ks: Sequence[int] = (1, 3, 5),
    infra_warning_threshold: float = 0.05,
) -> ReliabilityReport:
    """Compute unbiased per-scenario and macro-averaged ``pass@k`` / ``pass^k`` statistics.

    Never converts ``env_error``, ``not_run``, ``unverified``, or ``unverified_answer`` into
    ``fail`` and never drops scenarios with insufficient clean trials without disclosure.
    """
    norm_ks = _normalize_ks(ks)
    if (
        type(infra_warning_threshold) is bool
        or not isinstance(infra_warning_threshold, (int, float))
        or not math.isfinite(float(infra_warning_threshold))
        or not (0.0 <= float(infra_warning_threshold) <= 1.0)
    ):
        raise ValueError(
            "infra_warning_threshold must be a finite float in [0.0, 1.0], "
            f"got {infra_warning_threshold!r}"
        )
    warn_th = float(infra_warning_threshold)
    grouped: dict[str, list[TrialLike]] = defaultdict(list)
    seen_keys: set[tuple[str, int]] = set()
    for t in trials:
        pair = (t.task_id, t.trial_index)
        if pair in seen_keys:
            raise ValueError(
                f"Duplicate trial observation for task_id={t.task_id!r}, "
                f"trial_index={t.trial_index}"
            )
        seen_keys.add(pair)
        grouped[t.task_id].append(t)

    scenarios: list[ScenarioReliability] = []
    for tid in sorted(grouped):
        rows = grouped[tid]
        passed = failed = env_err = not_run = unv = unv_ans = inv = undet = 0
        for r in rows:
            if r.task_validity == "invalid":
                inv += 1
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
                passed += 1
            elif r.outcome_verdict == "fail":
                failed += 1
            else:
                raise ValueError(
                    f"Inconsistent valid/completed/verified trial with outcome_verdict=None: "
                    f"task_id={tid!r}, trial_index={r.trial_index}"
                )
        n_clean = passed + failed
        p_at_map: dict[int, float | None] = {}
        p_pw_map: dict[int, float | None] = {}
        for k in norm_ks:
            if n_clean >= k:
                p_at_map[k] = unbiased_pass_at_k(n_clean, passed, k)
                p_pw_map[k] = unbiased_pass_pow_k(n_clean, passed, k)
            else:
                p_at_map[k] = None
                p_pw_map[k] = None
        scenarios.append(
            ScenarioReliability(
                task_id=tid,
                total_trials=len(rows),
                valid_verified_trials=n_clean,
                passed_trials=passed,
                failed_trials=failed,
                env_error_trials=env_err,
                not_run_trials=not_run,
                unverified_trials=unv,
                unverified_answer_trials=unv_ans,
                invalid_task_trials=inv,
                undetermined_task_trials=undet,
                pass_at_k=p_at_map,
                pass_pow_k=p_pw_map,
            )
        )

    eligible_by_k: dict[int, int] = {}
    excluded_by_k: dict[int, int] = {}
    mean_at: dict[int, float | None] = {}
    mean_pw: dict[int, float | None] = {}
    total_scen = len(scenarios)
    for k in norm_ks:
        at_vals: list[float] = [v for s in scenarios if (v := s.pass_at_k[k]) is not None]
        pw_vals: list[float] = [v for s in scenarios if (v := s.pass_pow_k[k]) is not None]
        eligible_by_k[k] = len(at_vals)
        excluded_by_k[k] = total_scen - len(at_vals)
        mean_at[k] = (sum(at_vals) / len(at_vals)) if at_vals else None
        mean_pw[k] = (sum(pw_vals) / len(pw_vals)) if pw_vals else None

    tot_trials = sum(s.total_trials for s in scenarios)
    tot_env_err = sum(s.env_error_trials for s in scenarios)
    infra_rate = (tot_env_err / tot_trials) if tot_trials > 0 else 0.0

    return ReliabilityReport(
        ks=norm_ks,
        scenarios=tuple(scenarios),
        total_scenarios=total_scen,
        total_trials=tot_trials,
        valid_verified_trials=sum(s.valid_verified_trials for s in scenarios),
        passed_trials=sum(s.passed_trials for s in scenarios),
        failed_trials=sum(s.failed_trials for s in scenarios),
        env_error_trials=tot_env_err,
        not_run_trials=sum(s.not_run_trials for s in scenarios),
        unverified_trials=sum(s.unverified_trials for s in scenarios),
        unverified_answer_trials=sum(s.unverified_answer_trials for s in scenarios),
        invalid_task_trials=sum(s.invalid_task_trials for s in scenarios),
        undetermined_task_trials=sum(s.undetermined_task_trials for s in scenarios),
        infra_affected_scenarios=sum(1 for s in scenarios if s.env_error_trials > 0),
        infra_error_rate=infra_rate,
        infra_warning_threshold=warn_th,
        high_infra_contamination_warning=(infra_rate > warn_th),
        eligible_scenarios_by_k=eligible_by_k,
        excluded_scenarios_by_k=excluded_by_k,
        mean_pass_at_k=mean_at,
        mean_pass_pow_k=mean_pw,
    )


def compute_reliability_from_counts(
    scenario_counts: Mapping[str, tuple[int, int]],
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> ReliabilityReport:
    """Convenience helper from ``{task_id: (n_clean_trials, c_passed_trials)}``."""
    trials: list[TrialOutcome] = []
    for tid, (n, c) in sorted(scenario_counts.items()):
        if type(n) is not int or n < 1:
            raise ValueError(f"scenario {tid!r}: n must be an int >= 1, got {n!r}")
        if type(c) is not int or not (0 <= c <= n):
            raise ValueError(f"scenario {tid!r}: c must be an int in [0, {n}], got {c!r}")
        for idx in range(n):
            trials.append(
                TrialOutcome(
                    task_id=tid,
                    trial_index=idx,
                    outcome_verdict="pass" if idx < c else "fail",
                )
            )
    return compute_reliability_report(trials, ks=ks)


__all__ = [
    "OutcomeVerdict",
    "ReliabilityReport",
    "ScenarioReliability",
    "TrialLike",
    "TrialOutcome",
    "VerificationStatus",
    "compute_reliability_from_counts",
    "compute_reliability_report",
    "unbiased_pass_at_k",
    "unbiased_pass_pow_k",
]
