"""Golden-set calibration summary and append-only judge history ledger helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.verification import Answerability, TaskProposition
from pgcompany.evaluation._judge_parsing import (
    DuplicateJudgeRevisionError,
    PairwiseJudgeRecord,
    PointwiseJudgeRecord,
)
from pgcompany.evaluation.reliability import OutcomeVerdict
from pgcompany.store.task_cases_repo import append_task_case_result_list_entry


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
    max_false_negative_rate: float = 0.15
    min_cohen_kappa: float = 0.60
    require_both_classes: bool = True

    def __post_init__(self) -> None:
        for name, val in (
            ("min_verified_agreement", self.min_verified_agreement),
            ("max_unverified_rate", self.max_unverified_rate),
            ("max_false_positive_rate", self.max_false_positive_rate),
            ("max_false_negative_rate", self.max_false_negative_rate),
        ):
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be finite in [0.0, 1.0], got {val!r}")
        if not math.isfinite(self.min_cohen_kappa) or not (-1.0 <= self.min_cohen_kappa <= 1.0):
            raise ValueError(
                f"min_cohen_kappa must be finite in [-1.0, 1.0], got {self.min_cohen_kappa!r}"
            )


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


def compute_binary_kappa(tp: int, tn: int, fp: int, fn: int) -> float | None:
    n = tp + tn + fp + fn
    if n == 0:
        return None
    p_o = (tp + tn) / n
    p_e = (((tp + fp) * (tp + fn)) + ((tn + fn) * (tn + fp))) / (n * n)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def summarize_calibration(
    items: Sequence[GoldenCalibrationItem],
    records: Sequence[PointwiseJudgeRecord],
    th: CalibrationThresholds,
) -> JudgeCalibrationReport:
    tp = tn = fp = fn = unv = 0
    gold_pos_total = sum(1 for it in items if it.gold_verdict == "pass")
    gold_neg_total = sum(1 for it in items if it.gold_verdict == "fail")
    for item, rec in zip(items, records, strict=True):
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
    kappa = compute_binary_kappa(tp, tn, fp, fn)

    failures: list[str] = []
    if th.require_both_classes and (gold_pos_total == 0 or gold_neg_total == 0):
        failures.append("golden_set_missing_positive_or_negative_class")
    elif th.require_both_classes and (gold_pos == 0 or gold_neg == 0):
        failures.append("verified_golden_subset_missing_positive_or_negative_class")
    if v_agree is None or v_agree < th.min_verified_agreement:
        failures.append(f"verified_agreement_rate={v_agree} < min={th.min_verified_agreement}")
    if unv_rate > th.max_unverified_rate:
        failures.append(f"unverified_rate={unv_rate:.4f} > max={th.max_unverified_rate}")
    if fpr is not None and fpr > th.max_false_positive_rate:
        failures.append(f"false_positive_rate={fpr:.4f} > max={th.max_false_positive_rate}")
    if fnr is not None and fnr > th.max_false_negative_rate:
        failures.append(f"false_negative_rate={fnr:.4f} > max={th.max_false_negative_rate}")
    if kappa is None or kappa < th.min_cohen_kappa:
        failures.append(f"cohen_kappa={kappa} < min={th.min_cohen_kappa}")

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
    "AppendOnlyJudgeLedger",
    "CalibrationThresholds",
    "GoldenCalibrationItem",
    "JudgeCalibrationReport",
    "append_judge_record_to_task_case",
    "compute_binary_kappa",
    "summarize_calibration",
]
