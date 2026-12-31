"""QualityFacets slice filters & Markdown formatting helpers for ``scorecard.py``."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pgcompany.evaluation.quality_facets import (
    RealismBand,
    ShortcutRisk,
    TaskQualityFacetsRecord,
)
from pgcompany.evaluation.reliability import ReliabilityReport, compute_reliability_report

if TYPE_CHECKING:
    from pgcompany.evaluation.scorecard import (
        DualDenominatorSummary,
        ScorecardRecord,
        StratifiedScorecardReport,
    )


@dataclass(frozen=True)
class FacetSliceFilter:
    """Declarative ``QualityFacets`` slice predicate with mandatory header disclosure."""

    label: str = "curated_non_low_realism_low_shortcut"
    allowed_realism_bands: tuple[RealismBand, ...] | None = ("high", "medium")
    allowed_shortcut_risks: tuple[ShortcutRisk, ...] | None = ("low",)
    min_hop_count: int | None = None
    require_pagination: bool | None = None
    require_counterfactual_twin: bool = False
    forbidden_artifact_tags: tuple[str, ...] = ()
    max_per_evidence_cluster: int | None = None
    required_auditor_version: str | None = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("FacetSliceFilter.label must be non-empty")
        if self.min_hop_count is not None and self.min_hop_count < 0:
            raise ValueError("min_hop_count must be >= 0")
        if self.max_per_evidence_cluster is not None and self.max_per_evidence_cluster < 1:
            raise ValueError("max_per_evidence_cluster must be >= 1")

    def predicate_disclosure(self) -> str:
        """Render exact SQL-like filter predicate string for mandatory report-header disclosure."""
        clauses: list[str] = []
        if self.allowed_realism_bands is not None:
            vals = ", ".join(f"'{b}'" for b in self.allowed_realism_bands)
            clauses.append(f"realism_band IN ({vals})")
        if self.allowed_shortcut_risks is not None:
            vals = ", ".join(f"'{s}'" for s in self.allowed_shortcut_risks)
            clauses.append(f"shortcut_risk IN ({vals})")
        if self.min_hop_count is not None:
            clauses.append(f"hop_count >= {self.min_hop_count}")
        if self.require_pagination is not None:
            clauses.append(f"requires_pagination = {str(self.require_pagination).lower()}")
        if self.require_counterfactual_twin:
            clauses.append("has_counterfactual_twin = true")
        if self.forbidden_artifact_tags:
            vals = ", ".join(f"'{t}'" for t in self.forbidden_artifact_tags)
            clauses.append(f"artifact_tags DISJOINT ({vals})")
        if self.max_per_evidence_cluster is not None:
            clauses.append(f"per_evidence_cluster <= {self.max_per_evidence_cluster}")
        if self.required_auditor_version is not None:
            clauses.append(f"auditor_version = '{self.required_auditor_version}'")
        return " AND ".join(clauses) if clauses else "TRUE (no facet predicate)"

    def exclusion_reason(self, facets: TaskQualityFacetsRecord | None) -> str | None:
        if facets is None:
            return "missing_quality_facets"
        if (
            self.required_auditor_version is not None
            and facets.auditor_version != self.required_auditor_version
        ):
            return "auditor_version_mismatch"
        if (
            self.allowed_realism_bands is not None
            and facets.realism_audit.realism_band not in self.allowed_realism_bands
        ):
            return f"realism_band:{facets.realism_audit.realism_band}"
        if (
            self.allowed_shortcut_risks is not None
            and facets.shortcut_resistance.shortcut_risk not in self.allowed_shortcut_risks
        ):
            return f"shortcut_risk:{facets.shortcut_resistance.shortcut_risk}"
        if self.min_hop_count is not None and facets.grounding_depth.hop_count < self.min_hop_count:
            return "hop_count_below_min"
        if (
            self.require_pagination is not None
            and facets.grounding_depth.requires_pagination != self.require_pagination
        ):
            return "pagination_mismatch"
        if (
            self.require_counterfactual_twin
            and not facets.discriminability_and_balance.has_counterfactual_twin
        ):
            return "missing_counterfactual_twin"
        if self.forbidden_artifact_tags:
            bad = set(self.forbidden_artifact_tags) & set(facets.realism_audit.artifact_tags)
            if bad:
                return f"forbidden_artifact_tag:{sorted(bad)[0]}"
        return None


@dataclass(frozen=True)
class FacetSliceReport:
    """Transparent filtered slice report paired with exact predicate & exclusion accounting."""

    filter_label: str
    predicate_disclosure: str
    total_before_filter: int
    retained_count: int
    excluded_count: int
    retained_ratio: float | None
    excluded_ratio: float | None
    exclusion_reason_counts: dict[str, int]
    auditor_versions_present: tuple[str, ...]
    summary: DualDenominatorSummary
    reliability: ReliabilityReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "filter_label": self.filter_label,
            "predicate_disclosure": self.predicate_disclosure,
            "total_before_filter": self.total_before_filter,
            "retained_count": self.retained_count,
            "excluded_count": self.excluded_count,
            "retained_ratio": self.retained_ratio,
            "excluded_ratio": self.excluded_ratio,
            "exclusion_reason_counts": dict(self.exclusion_reason_counts),
            "auditor_versions_present": list(self.auditor_versions_present),
            "summary": self.summary.to_dict(),
            "reliability": self.reliability.to_dict() if self.reliability is not None else None,
        }


def run_facet_slice(
    records: Sequence[ScorecardRecord],
    facet_filter: FacetSliceFilter,
    summarizer: Callable[[Sequence[ScorecardRecord]], DualDenominatorSummary],
    *,
    reliability_ks: Sequence[int] | None = None,
) -> FacetSliceReport:
    """Apply ``facet_filter`` deterministically (order-invariant) with full exclusion disclosure."""
    ordered_records = sorted(records, key=lambda r: (r.task_id, r.trial_index))
    retained: list[ScorecardRecord] = []
    reasons: Counter[str] = Counter()
    cluster_tasks: dict[str, set[str]] = defaultdict(set)
    auditor_vers: set[str] = set()

    for r in ordered_records:
        if r.quality_facets is not None:
            auditor_vers.add(r.quality_facets.auditor_version)
        reason = facet_filter.exclusion_reason(r.quality_facets)
        if reason is not None:
            reasons[reason] += 1
            continue
        if facet_filter.max_per_evidence_cluster is not None and r.quality_facets is not None:
            cid = r.quality_facets.grounding_depth.evidence_cluster_id
            seen_tids = cluster_tasks[cid]
            if r.task_id not in seen_tids:
                if len(seen_tids) >= facet_filter.max_per_evidence_cluster:
                    reasons["evidence_cluster_cap"] += 1
                    continue
                seen_tids.add(r.task_id)
        retained.append(r)

    total = len(ordered_records)
    ret_n = len(retained)
    exc_n = total - ret_n
    rel_rep = (
        compute_reliability_report(retained, ks=reliability_ks)
        if reliability_ks is not None and retained
        else None
    )
    return FacetSliceReport(
        filter_label=facet_filter.label,
        predicate_disclosure=facet_filter.predicate_disclosure(),
        total_before_filter=total,
        retained_count=ret_n,
        excluded_count=exc_n,
        retained_ratio=(ret_n / total) if total > 0 else None,
        excluded_ratio=(exc_n / total) if total > 0 else None,
        exclusion_reason_counts=dict(sorted(reasons.items())),
        auditor_versions_present=tuple(sorted(auditor_vers)),
        summary=summarizer(retained),
        reliability=rel_rep,
    )


def format_scorecard_markdown(report: StratifiedScorecardReport) -> str:
    """Render Markdown report with mandatory dual-denominator & filter-predicate header."""
    fs = report.full_summary
    vv_str = (
        f"{fs.valid_verified_pass_rate:.4f}" if fs.valid_verified_pass_rate is not None else "N/A"
    )
    all_str = (
        f"{fs.all_requested_pass_share:.4f}" if fs.all_requested_pass_share is not None else "N/A"
    )
    lines: list[str] = [
        "## Stratified 5-Field Evaluation Scorecard",
        f"- **Release Gate**: `{'BLOCKED' if fs.release_blocked else 'CLEAR'}` "
        f"(reasons: `{list(fs.release_block_reasons)}`)",
        f"- **Full Unfiltered Set** (`n={fs.total_requested}`): "
        f"Valid-Verified Pass Rate = `{vv_str}` "
        f"(`{fs.valid_verified_passed}/{fs.valid_verified_denominator}`) | "
        f"All-Requested Pass Share = `{all_str}` "
        f"(`{fs.valid_verified_passed}/{fs.total_requested}`)",
        f"- **Failure / Non-Scored Breakdown**: `fail={fs.valid_verified_failed}`, "
        f"`env_error={fs.valid_env_error}`, `not_run={fs.valid_not_run}`, "
        f"`unverified={fs.valid_unverified}`, "
        f"`unverified_answer={fs.valid_unverified_answer}`, "
        f"`invalid={fs.invalid_task_count}` (`invalid+pass={fs.invalid_with_pass_count}`), "
        f"`undetermined={fs.undetermined_task_count}`",
    ]
    if report.filtered_slices:
        lines.append("")
        lines.append("### Transparent QualityFacets Slice Disclosures")
        for sl in report.filtered_slices:
            s = sl.summary
            s_vv = (
                f"{s.valid_verified_pass_rate:.4f}"
                if s.valid_verified_pass_rate is not None
                else "N/A"
            )
            s_all = (
                f"{s.all_requested_pass_share:.4f}"
                if s.all_requested_pass_share is not None
                else "N/A"
            )
            pct_ret = (
                f"{100.0 * sl.retained_ratio:.1f}%" if sl.retained_ratio is not None else "N/A"
            )
            pct_exc = (
                f"{100.0 * sl.excluded_ratio:.1f}%" if sl.excluded_ratio is not None else "N/A"
            )
            rel_suffix = ""
            if sl.reliability is not None:
                k_parts = [
                    f"pass^{k}={v:.4f}"
                    for k, v in sl.reliability.mean_pass_pow_k.items()
                    if v is not None
                ]
                if k_parts:
                    rel_suffix = f", Reliability=({', '.join(k_parts)})"
            lines.append(
                f"- **`{sl.filter_label}`** | Predicate: `{sl.predicate_disclosure}` | "
                f"Retained: `{sl.retained_count}/{sl.total_before_filter}` ({pct_ret}), "
                f"Excluded: `{sl.excluded_count}` ({pct_exc}, "
                f"reasons={sl.exclusion_reason_counts}) | "
                f"Valid-Verified Pass Rate=`{s_vv}`, All-Requested Share=`{s_all}`{rel_suffix}"
            )
    if report.reliability is not None:
        lines.append("")
        lines.append(report.reliability.format_markdown())
    return "\n".join(lines)


__all__ = [
    "FacetSliceFilter",
    "FacetSliceReport",
    "format_scorecard_markdown",
    "run_facet_slice",
]
