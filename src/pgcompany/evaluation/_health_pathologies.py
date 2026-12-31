"""Pathological baseline fingerprints, zero-composite-score guard & Markdown rendering."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from pgcompany.evaluation.health_report import FiveDimHealthReport, HealthMetricReading

PathologySeverity = Literal["quarantine", "critical", "warning", "rlvr_not_ready"]

FORBIDDEN_COMPOSITE_KEYS: frozenset[str] = frozenset(
    {
        "composite_score",
        "overall_score",
        "realism_score",
        "total_score",
        "health_score",
        "weighted_score",
        "aggregate_score",
        "combined_score",
        "composite_index",
    }
)
_FORBIDDEN_COMPOSITE_RE = re.compile(
    r"^(?:overall|composite|realism|health|weighted|aggregate|combined|total)_[a-z0-9_]*(?:score|index)$"
)


@dataclass(frozen=True)
class PathologicalFlag:
    """Transparent mechanism-first diagnostic flag (replaces opaque composite scores)."""

    flag_id: str
    prototype_name: str
    severity: PathologySeverity
    triggered_by_metrics: tuple[str, ...]
    observed_summary: str
    mechanism_remediation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "flag_id": self.flag_id,
            "prototype_name": self.prototype_name,
            "severity": self.severity,
            "triggered_by_metrics": list(self.triggered_by_metrics),
            "observed_summary": self.observed_summary,
            "mechanism_remediation": self.mechanism_remediation,
        }


def assert_no_composite_score_keys(obj: Any, *, path: str = "<root>") -> None:
    """Recursively verify serialized health reports contain ZERO forbidden composite-score keys."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_str = str(k)
            k_low = k_str.lower()
            if k_low in FORBIDDEN_COMPOSITE_KEYS or _FORBIDDEN_COMPOSITE_RE.fullmatch(k_low):
                raise ValueError(
                    f"Forbidden composite-score key {k_str!r} detected at {path}.{k_str}"
                )
            assert_no_composite_score_keys(v, path=f"{path}.{k_str}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_composite_score_keys(item, path=f"{path}[{idx}]")


def detect_pathological_flags(
    *,
    lifecycle_state: str,
    s1_cycles: int,
    s2_acl_violations: int,
    s3_version_violations: int,
    s4_ref_violations: int,
    s5_bm25_lag: int,
    p1_true_blockage_rate: float | None,
    p1_reasonable_wait_count: int,
    p3_zero_delay_ratio: float | None,
    b1b_people_acts_total: int,
    b2_mean_pairwise_jsd: float | None,
    b2_active_participation_ratio: float | None = None,
    active_internal_actors: int,
    b3_spin_rate: float | None,
    m1_substantive_rate: float | None,
    m2_multiversion_ratio: float | None,
    m3_shown_receipt_rate: float | None,
    t1_verified_tasks: int,
    t1_unique_clusters: int,
    r1_long_doc_count: int,
    r3_revocation_count: int,
    r5_live_entity_count: int,
    system_seed_live_cnt: int,
    all_live_entity_cnt: int,
) -> tuple[PathologicalFlag, ...]:
    """Evaluate all 7 deterministic pathological organization baseline fingerprints."""
    flags: list[PathologicalFlag] = []

    # PATHO-01: Toy low-entropy shell (CI usable, not ready for formal Stage 1 RLVR)
    if r5_live_entity_count < 15 and r1_long_doc_count == 0 and r3_revocation_count == 0:
        flags.append(
            PathologicalFlag(
                flag_id="PATHO-01",
                prototype_name="toy_low_entropy_shell",
                severity="rlvr_not_ready",
                triggered_by_metrics=(
                    "R5_distractor_entity_density",
                    "R1_long_document_pagination_ratio",
                    "R3_dynamic_revocation_and_departure_supply",
                ),
                observed_summary=(
                    f"live_entities={r5_live_entity_count} (<15), "
                    f"long_docs={r1_long_doc_count}, revocations={r3_revocation_count}"
                ),
                mechanism_remediation=(
                    "Run a multi-day M3 simulation or apply distractor/long-doc/revocation "
                    "entropy expansion before formal Stage 1 RLVR training."
                ),
            )
        )

    # PATHO-02: System/seed noise inflation masking near-zero real human acts
    sys_share = (system_seed_live_cnt / all_live_entity_cnt) if all_live_entity_cnt > 0 else 0.0
    if all_live_entity_cnt > 0 and sys_share > 0.60 and b1b_people_acts_total < 5:
        flags.append(
            PathologicalFlag(
                flag_id="PATHO-02",
                prototype_name="system_noise_inflation",
                severity="warning",
                triggered_by_metrics=("B1b_people_measurable_action_mix",),
                observed_summary=(
                    f"system_or_seed_share={sys_share:.2f} (>0.60) with "
                    f"real_people_acts={b1b_people_acts_total} (<5)"
                ),
                mechanism_remediation=(
                    "Inspect arrival/routine cadence and actor activation gates; keep B1a/B1b "
                    "strictly isolated from system reminders."
                ),
            )
        )

    # PATHO-03: Single-cluster paraphrase inflation (20 questions over 1 core record)
    tasks_per_cluster = (
        (t1_verified_tasks / t1_unique_clusters)
        if t1_unique_clusters > 0
        else (float("inf") if t1_verified_tasks > 0 else 0.0)
    )
    if t1_verified_tasks >= 10 and (t1_unique_clusters <= 2 or tasks_per_cluster > 5.0):
        flags.append(
            PathologicalFlag(
                flag_id="PATHO-03",
                prototype_name="single_cluster_paraphrase_inflation",
                severity="warning",
                triggered_by_metrics=("T1_task_supply_and_independent_evidence_clusters",),
                observed_summary=(
                    f"verified_tasks={t1_verified_tasks}, "
                    f"unique_evidence_clusters={t1_unique_clusters} "
                    f"(tasks_per_cluster={tasks_per_cluster:.2f})"
                ),
                mechanism_remediation=(
                    "Enforce max_per_evidence_cluster caps in task filtering/export and "
                    "broaden underlying enterprise event diversity."
                ),
            )
        )

    # PATHO-04: Spin-loop / zombie blocked org
    if (p1_true_blockage_rate is not None and p1_true_blockage_rate > 0.30) or (
        b3_spin_rate is not None and b3_spin_rate > 0.25
    ):
        flags.append(
            PathologicalFlag(
                flag_id="PATHO-04",
                prototype_name="spin_loop_zombie_org",
                severity="critical",
                triggered_by_metrics=(
                    "P1_true_blockage_vs_reasonable_wait",
                    "B3_no_progress_spin_rate",
                ),
                observed_summary=(
                    f"true_blockage_rate={p1_true_blockage_rate}, spin_rate={b3_spin_rate}"
                ),
                mechanism_remediation=(
                    "Audit FiveStepDiagnosisReport Steps 1-3 (ACL deadlocks, approval queue "
                    "bottlenecks, infeasible constraints) rather than raising max_steps."
                ),
            )
        )

    # PATHO-05: Zero-friction instant-reply vacuum
    if (
        p3_zero_delay_ratio is not None
        and p3_zero_delay_ratio > 0.80
        and p1_reasonable_wait_count == 0
        and (m2_multiversion_ratio is None or m2_multiversion_ratio == 0.0)
    ):
        flags.append(
            PathologicalFlag(
                flag_id="PATHO-05",
                prototype_name="zero_friction_instant_reply_vacuum",
                severity="warning",
                triggered_by_metrics=(
                    "P3_response_latency_and_zero_delay_collapse",
                    "P1_true_blockage_vs_reasonable_wait",
                    "M2_multi_version_evolution_ratio",
                ),
                observed_summary=(
                    f"zero_delay_ratio_lt_60s={p3_zero_delay_ratio:.2f}, "
                    f"reasonable_wait={p1_reasonable_wait_count}, "
                    f"multiversion_ratio={m2_multiversion_ratio}"
                ),
                mechanism_remediation=(
                    "Check multi-timezone WorkScheduleSpec windows, shift boundaries, and "
                    "concurrent venue bookings (never inject artificial wall-clock sleep)."
                ),
            )
        )

    # PATHO-06: Homogenized template mill OR majority-silent zombie roster
    low_diversity_mill = (
        active_internal_actors >= 4
        and b2_mean_pairwise_jsd is not None
        and b2_mean_pairwise_jsd < 0.08
        and (
            (m1_substantive_rate is not None and m1_substantive_rate < 0.65)
            or (m3_shown_receipt_rate is not None and m3_shown_receipt_rate < 0.20)
        )
    )
    majority_silent_org = (
        active_internal_actors >= 4
        and b1b_people_acts_total >= active_internal_actors
        and b2_active_participation_ratio is not None
        and b2_active_participation_ratio < 0.50
    )
    if low_diversity_mill or majority_silent_org:
        flags.append(
            PathologicalFlag(
                flag_id="PATHO-06",
                prototype_name="homogenized_template_mill",
                severity="warning",
                triggered_by_metrics=(
                    "B2_actor_behavioral_diversity_gini_and_jsd",
                    "M1_substantive_body_non_placeholder_rate",
                    "M3_binary_and_shown_receipt_coverage",
                ),
                observed_summary=(
                    f"mean_pairwise_jsd={b2_mean_pairwise_jsd}, "
                    f"active_participation_ratio={b2_active_participation_ratio}, "
                    f"substantive_rate={m1_substantive_rate}, "
                    f"shown_receipt_rate={m3_shown_receipt_rate}"
                ),
                mechanism_remediation=(
                    "Differentiate actor capabilities, incoming arrival channels, and "
                    "role_work_profile responsibilities; verify silent employees are scheduled."
                ),
            )
        )

    # PATHO-07: Structurally corrupted org (hard quarantine!)
    is_frozen = lifecycle_state in ("finished", "stopped", "archived")
    s5_bad = s5_bm25_lag != 0 if is_frozen else s5_bm25_lag < 0
    if (
        s1_cycles > 0
        or s2_acl_violations > 0
        or s3_version_violations > 0
        or s4_ref_violations > 0
        or s5_bad
    ):
        flags.append(
            PathologicalFlag(
                flag_id="PATHO-07",
                prototype_name="structurally_corrupted_org",
                severity="quarantine",
                triggered_by_metrics=(
                    "S1_reporting_tree_acyclic",
                    "S2_acl_internal_token_integrity",
                    "S3_entity_version_monotonicity_and_time_order",
                    "S4_cas_blob_and_obligation_referential_integrity",
                    "S5_index_watermark_lag",
                ),
                observed_summary=(
                    f"S1={s1_cycles}, S2={s2_acl_violations}, S3={s3_version_violations}, "
                    f"S4={s4_ref_violations}, S5_bm25_lag={s5_bm25_lag} "
                    f"(lifecycle={lifecycle_state})"
                ),
                mechanism_remediation=(
                    "Quarantine company immediately: block RLVR training export and archive "
                    "distribution until kernel/import invariant violation is resolved."
                ),
            )
        )

    return tuple(flags)


def _format_reading_lines(r: HealthMetricReading) -> list[str]:
    d = r.definition
    val_str = f"{r.value:.4f}" if isinstance(r.value, float) else "N/A"
    return [
        f"- **`{d.metric_id}`** ({d.provenance_tier}): value=`{val_str}` {r.unit} "
        f"(num=`{r.numerator}`, denom=`{r.denominator}`)",
        f"  1. 口径名: {d.metric_name}",
        f"  2. 总体与时间窗: {d.population_and_window}",
        f"  3. 分子与分母: {d.numerator_and_denominator}",
        f"  4. 排除项与版本: {d.exclusions_and_instrument}",
    ]


def format_health_report_markdown(report: FiveDimHealthReport) -> str:
    """Render 5-dimensional health report & RLVR readiness slice with ZERO composite score."""
    lines: list[str] = [
        f"## Five-Dimensional Organization Health Report — {report.org_name}",
        f"- **Company**: `{report.company_id}` (`domain_pack={report.domain_pack}`, "
        f"`lifecycle={report.lifecycle_state}`, `snapshot_seq={report.snapshot_seq}`, "
        f"`as_of={report.as_of.isoformat()}`)",
        f"- **Instrument Version**: `{report.instrument_version}` "
        "(strictly no composite/weighted realism score)",
    ]
    if report.pathological_flags:
        lines.append("")
        lines.append("### Pathological Flags")
        for fl in report.pathological_flags:
            lines.append(
                f"- **`{fl.flag_id}`** [`{fl.severity}`] `{fl.prototype_name}`: "
                f"{fl.observed_summary} — *{fl.mechanism_remediation}*"
            )
    sections = (
        ("1. Structural Health (Hard Invariants)", report.structural_health),
        ("2. Process Causality", report.process_causality),
        ("3. Behavioral Realism (Real People Only)", report.behavioral_realism),
        ("4. Material Usability", report.material_usability),
        ("5. Task Supply & Independent Evidence Clusters", report.task_supply),
        ("RLVR Readiness Slice (R1–R5)", report.rlvr_readiness.readings),
    )
    for title, readings in sections:
        lines.append("")
        lines.append(f"### {title}")
        for r in readings:
            lines.extend(_format_reading_lines(r))
    return "\n".join(lines)


__all__ = [
    "FORBIDDEN_COMPOSITE_KEYS",
    "PathologicalFlag",
    "PathologySeverity",
    "assert_no_composite_score_keys",
    "detect_pathological_flags",
    "format_health_report_markdown",
]
