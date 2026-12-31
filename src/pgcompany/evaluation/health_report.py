"""Five-dimensional organization health & calibration report generator (zero composite score).

Hard architectural & methodological invariants:
1. **Strictly ZERO composite/weighted realism score**: every dimension stays decomposed, and
   every ``HealthMetricReading`` carries a mandatory 4-line ``MetricDefinitionCard``
   (name / population & window / numerator & denominator / exclusions & ``instrument_version``).
2. **Single ``READ ONLY`` PostgreSQL snapshot + Zero-DB-During-LLM**: all 20 SQL metric cards
   and neutral read-only 5-step blockage diagnosis run inside ONE ``READ ONLY`` transaction
   (replica-compatible); optional LLM behavioral classification runs strictly after it exits.
3. **Zero ``kernel/`` or write-``store/`` imports**: reuses neutral
   ``pgcompany.simulation._blockage_diag`` directly (never imports ``operations/`` or ``kernel/``).
4. **Honest denominators & instrument version trend guard**:
   - Real-people metrics exclude ``actor_kind='system'`` and initial seeds;
   - ``P1`` excludes healthy off-shift / dependency ``reasonable_wait`` from true blockage;
   - ``T1`` reports both ``verified_tasks`` and ``unique_evidence_clusters`` directly from
     ``task_cases`` ``QualityFacets.grounding_depth.evidence_cluster_id``;
   - ``B4`` uses finite-population stratified sampling (``N < 30`` forced census, 4-branch
     Korn–Graubard 95% CI, Manski worst-case non-response bounds, never folding parse failures);
   - ``build_metric_trend_series()`` raises ``InstrumentVersionMismatchError`` when mixing
     different ``instrument_version`` readings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import psycopg

from pgcompany.contracts.llm import LLMProvider
from pgcompany.contracts.operations import DiagnosisThresholds, FiveStepDiagnosisReport
from pgcompany.evaluation._health_behavior import (
    BEHAVIOR_CLASSIFIER_PROMPT,
    DEFAULT_BEHAVIOR_CATEGORIES,
    BehaviorClassifierCallable,
    StratifiedBehaviorAuditReport,
    arun_behavior_taxonomy_audit,
    assert_no_running_loop_for_sync_llm,
    build_health_instrument_version,
    run_behavior_taxonomy_audit,
)
from pgcompany.evaluation._health_cards import (
    build_behavioral_readings,
    build_material_task_and_rlvr,
    build_process_readings,
    build_structural_readings,
)
from pgcompany.evaluation._health_pathologies import (
    PathologicalFlag,
    assert_no_composite_score_keys,
    detect_pathological_flags,
    format_health_report_markdown,
)
from pgcompany.evaluation._health_stats import (
    DEFAULT_SAMPLE_N0,
    DEFAULT_SMALL_N_THRESHOLD,
)
from pgcompany.retrieval.record_reader import DEFAULT_SHORT_RECORD_THRESHOLD
from pgcompany.simulation._blockage_diag import diagnose_company_blockages_on_cursor
from pgcompany.store import health_queries
from pgcompany.store.task_cases_repo import (
    VerifiedTaskSupplySummary,
    fetch_company_verified_task_supply_on_cursor,
)

TargetProvenance = Literal["hard_invariant", "empirical_reference", "derived_hypothesis"]
HealthDimension = Literal[
    "structural_health",
    "process_causality",
    "behavioral_realism",
    "material_usability",
    "task_supply",
    "rlvr_readiness",
]


class InstrumentVersionMismatchError(ValueError):
    """Raised when concatenating health readings across different ``instrument_version`` values."""


@dataclass(frozen=True)
class MetricDefinitionCard:
    """Mandatory 4-line definition card attached to every health metric reading."""

    metric_id: str
    dimension: HealthDimension
    metric_name: str
    population_and_window: str
    numerator_and_denominator: str
    exclusions_and_instrument: str
    provenance_tier: TargetProvenance
    instrument_version: str

    def __post_init__(self) -> None:
        for fname in (
            "metric_id",
            "metric_name",
            "population_and_window",
            "numerator_and_denominator",
            "exclusions_and_instrument",
            "instrument_version",
        ):
            if not str(getattr(self, fname)).strip():
                raise ValueError(f"MetricDefinitionCard.{fname} must be non-empty")

    def four_line_card(self) -> tuple[str, str, str, str]:
        """Return the mandatory four-line definition card strings."""
        return (
            f"Metric: {self.metric_name} ({self.metric_id}) [{self.provenance_tier}]",
            f"Population & Window: {self.population_and_window}",
            f"Numerator / Denominator: {self.numerator_and_denominator}",
            f"Exclusions & Instrument: {self.exclusions_and_instrument}",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "dimension": self.dimension,
            "metric_name": self.metric_name,
            "population_and_window": self.population_and_window,
            "numerator_and_denominator": self.numerator_and_denominator,
            "exclusions_and_instrument": self.exclusions_and_instrument,
            "provenance_tier": self.provenance_tier,
            "instrument_version": self.instrument_version,
        }


@dataclass(frozen=True)
class HealthMetricReading:
    """Single atomic health metric reading with explicit numerator, denominator & 4-line card."""

    definition: MetricDefinitionCard
    numerator: int | float | None
    denominator: int | float | None
    value: float | None
    unit: str
    details: dict[str, Any] = field(default_factory=dict)
    sampling_audit: StratifiedBehaviorAuditReport | None = None

    def __post_init__(self) -> None:
        if self.value is not None and not math.isfinite(self.value):
            raise ValueError(f"HealthMetricReading.value must be finite, got {self.value!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "definition": self.definition.to_dict(),
            "numerator": self.numerator,
            "denominator": self.denominator,
            "value": self.value,
            "unit": self.unit,
            "details": dict(self.details),
        }
        if self.sampling_audit is not None:
            out["sampling_audit"] = self.sampling_audit.to_dict()
        return out


@dataclass(frozen=True)
class RLVRReadinessSlice:
    """Pure read-only SQL RLVR readiness indicators (``R1``–``R5``) with full 4-line cards."""

    long_doc_char_threshold: int
    long_doc_count: int
    long_doc_ratio: float | None
    multiversion_or_future_count: int
    multiversion_or_future_ratio: float | None
    dynamic_revocation_count: int
    departed_actor_count: int
    invalidated_memory_count: int
    pending_write_obligation_count: int
    total_oneshot_obligation_count: int
    live_entity_count: int
    active_internal_actors: int
    entities_per_internal_actor: float | None
    readings: tuple[HealthMetricReading, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "long_doc_char_threshold": self.long_doc_char_threshold,
            "long_doc_count": self.long_doc_count,
            "long_doc_ratio": self.long_doc_ratio,
            "multiversion_or_future_count": self.multiversion_or_future_count,
            "multiversion_or_future_ratio": self.multiversion_or_future_ratio,
            "dynamic_revocation_count": self.dynamic_revocation_count,
            "departed_actor_count": self.departed_actor_count,
            "invalidated_memory_count": self.invalidated_memory_count,
            "pending_write_obligation_count": self.pending_write_obligation_count,
            "total_oneshot_obligation_count": self.total_oneshot_obligation_count,
            "live_entity_count": self.live_entity_count,
            "active_internal_actors": self.active_internal_actors,
            "entities_per_internal_actor": self.entities_per_internal_actor,
            "readings": [r.to_dict() for r in self.readings],
        }


@dataclass(frozen=True)
class FiveDimHealthReport:
    """Five-dimensional organization health report (strictly ZERO composite score)."""

    company_id: UUID
    org_name: str
    domain_pack: str
    lifecycle_state: str
    snapshot_seq: int
    as_of: datetime
    instrument_version: str
    structural_health: tuple[HealthMetricReading, ...]
    process_causality: tuple[HealthMetricReading, ...]
    behavioral_realism: tuple[HealthMetricReading, ...]
    material_usability: tuple[HealthMetricReading, ...]
    task_supply: tuple[HealthMetricReading, ...]
    rlvr_readiness: RLVRReadinessSlice
    pathological_flags: tuple[PathologicalFlag, ...]

    def all_readings(self) -> tuple[HealthMetricReading, ...]:
        return (
            *self.structural_health,
            *self.process_causality,
            *self.behavioral_realism,
            *self.material_usability,
            *self.task_supply,
            *self.rlvr_readiness.readings,
        )

    def get_metric(self, metric_id: str) -> HealthMetricReading:
        for r in self.all_readings():
            if r.definition.metric_id == metric_id:
                return r
        raise KeyError(f"Metric {metric_id!r} not found in FiveDimHealthReport")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "company_id": str(self.company_id),
            "org_name": self.org_name,
            "domain_pack": self.domain_pack,
            "lifecycle_state": self.lifecycle_state,
            "snapshot_seq": self.snapshot_seq,
            "as_of": self.as_of.isoformat(),
            "instrument_version": self.instrument_version,
            "structural_health": [r.to_dict() for r in self.structural_health],
            "process_causality": [r.to_dict() for r in self.process_causality],
            "behavioral_realism": [r.to_dict() for r in self.behavioral_realism],
            "material_usability": [r.to_dict() for r in self.material_usability],
            "task_supply": [r.to_dict() for r in self.task_supply],
            "rlvr_readiness": self.rlvr_readiness.to_dict(),
            "pathological_flags": [f.to_dict() for f in self.pathological_flags],
        }
        assert_no_composite_score_keys(payload)
        return payload

    def format_markdown(self) -> str:
        return format_health_report_markdown(self)


@dataclass(frozen=True)
class MetricTrendSeries:
    """Validated homogeneous trend series sharing one exact ``instrument_version``."""

    metric_id: str
    instrument_version: str
    readings: tuple[HealthMetricReading, ...]
    values: tuple[float | None, ...]


def build_metric_trend_series(readings: Sequence[HealthMetricReading]) -> MetricTrendSeries:
    """Validate and build a metric trend line; refuses mixed ``instrument_version`` readings."""
    if not readings:
        raise ValueError("build_metric_trend_series() requires at least one HealthMetricReading")
    first = readings[0].definition
    for r in readings[1:]:
        cur = r.definition
        if cur.metric_id != first.metric_id:
            raise ValueError(
                f"Cannot combine different metric_ids in one trend series: "
                f"{first.metric_id!r} vs {cur.metric_id!r}"
            )
        if cur.instrument_version != first.instrument_version:
            raise InstrumentVersionMismatchError(
                f"Refusing to concatenate metric {first.metric_id!r} across incompatible "
                f"instrument_version values: {first.instrument_version!r} vs "
                f"{cur.instrument_version!r}"
            )
    return MetricTrendSeries(
        metric_id=first.metric_id,
        instrument_version=first.instrument_version,
        readings=tuple(readings),
        values=tuple(r.value for r in readings),
    )


@dataclass(frozen=True)
class _HealthSnapshotRaw:
    header: health_queries.CompanyHealthHeader
    eff_seq: int
    eff_time: datetime
    suite_id: UUID | None
    s1: tuple[int, int]
    s2: health_queries.S2AclIntegrityCounts
    s3: tuple[int, int]
    s4: tuple[int, int, int, int]
    s5: tuple[str, int, int, int]
    blockage: FiveStepDiagnosisReport
    p2: tuple[int, int, int, int]
    p3: tuple[int, int, float | None, float | None]
    p4: tuple[int, int]
    b1a: dict[str, int]
    b1b: dict[str, int]
    b2_matrix: dict[str, dict[str, int]]
    b3: tuple[int, int]
    b4_pop: tuple[health_queries.BehaviorPopulationRow, ...]
    m1: tuple[int, int]
    m2: tuple[int, int, float | None]
    m3: tuple[int, int, int]
    m4: dict[str, int]
    task_supply: VerifiedTaskSupplySummary
    rlvr: health_queries.RLVRReadinessCounts
    sys_seed_share: tuple[int, int]


def _collect_readonly_health_snapshot(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    snapshot_seq: int | None,
    as_of: datetime | None,
    suite_id: UUID | None,
    blockage_report: FiveStepDiagnosisReport | None,
    diagnosis_thresholds: DiagnosisThresholds | None,
    long_doc_char_threshold: int,
) -> _HealthSnapshotRaw:
    if as_of is not None and as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware (UTC recommended)")
    if type(long_doc_char_threshold) is not int or long_doc_char_threshold < 1:
        raise ValueError("long_doc_char_threshold must be an integer >= 1")
    if blockage_report is not None and blockage_report.company_id != company_id:
        raise ValueError(
            f"Injected blockage_report.company_id={blockage_report.company_id} != {company_id}"
        )

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        header = health_queries.fetch_company_health_header(cur, company_id=company_id)
        if header is None:
            raise ValueError(f"Company {company_id} does not exist")
        eff_seq = header.current_commit_seq if snapshot_seq is None else snapshot_seq
        if type(eff_seq) is not int or eff_seq != header.current_commit_seq:
            raise ValueError(
                f"snapshot_seq={eff_seq!r} does not match current_commit_seq="
                f"{header.current_commit_seq}; TC-24 SQL cards evaluate the live/frozen "
                "company snapshot and refuse mixed-watermark historical sequences"
            )
        header_clock_utc = header.sim_clock.astimezone(UTC)
        if as_of is not None:
            req_as_of_utc = as_of.astimezone(UTC)
            if abs((req_as_of_utc - header_clock_utc).total_seconds()) > 1e-6:
                raise ValueError(
                    f"as_of={req_as_of_utc.isoformat()} does not match company sim_clock="
                    f"{header_clock_utc.isoformat()}; TC-24 SQL cards evaluate the live/frozen "
                    "company snapshot and refuse mixed-timestamp historical as_of queries"
                )
            eff_time = req_as_of_utc
        else:
            eff_time = header_clock_utc
        if blockage_report is not None:
            if blockage_report.snapshot_seq != eff_seq:
                raise ValueError(
                    f"Injected blockage_report.snapshot_seq={blockage_report.snapshot_seq} "
                    f"!= current_commit_seq={eff_seq}"
                )
            if abs((blockage_report.sim_clock.astimezone(UTC) - eff_time).total_seconds()) > 1e-6:
                raise ValueError(
                    f"Injected blockage_report.sim_clock={blockage_report.sim_clock.isoformat()} "
                    f"!= company sim_clock={eff_time.isoformat()}"
                )

        s1 = health_queries.fetch_s1_reporting_tree_cycles(cur, company_id=company_id)
        s2 = health_queries.fetch_s2_acl_internal_integrity(cur, company_id=company_id)
        s3 = health_queries.fetch_s3_version_monotonicity(cur, company_id=company_id)
        s4 = health_queries.fetch_s4_cas_and_obligation_integrity(cur, company_id=company_id)
        s5 = health_queries.fetch_s5_index_watermark_lag(cur, company_id=company_id)
        eff_blockage = (
            blockage_report
            if blockage_report is not None
            else diagnose_company_blockages_on_cursor(
                cur,
                company_id=company_id,
                snapshot_seq=eff_seq,
                as_of=eff_time,
                thresholds=diagnosis_thresholds,
            )
        )
        p2 = health_queries.fetch_p2_oneshot_obligation_delivery(cur, company_id=company_id)
        p3 = health_queries.fetch_p3_response_latency(cur, company_id=company_id)
        p4 = health_queries.fetch_p4_causal_edge_density(cur, company_id=company_id)
        b1a = health_queries.fetch_b1a_people_created_entity_mix(cur, company_id=company_id)
        b1b = health_queries.fetch_b1b_people_measurable_action_mix(cur, company_id=company_id)
        b2_matrix = health_queries.fetch_b2_actor_action_tool_matrix(cur, company_id=company_id)
        b3 = health_queries.fetch_b3_no_progress_spin_rate(cur, company_id=company_id)
        b4_pop = health_queries.fetch_b4_behavior_population_items(cur, company_id=company_id)
        m1 = health_queries.fetch_m1_substantive_body_rate(cur, company_id=company_id)
        m2 = health_queries.fetch_m2_multi_version_evolution(cur, company_id=company_id)
        m3 = health_queries.fetch_m3_binary_and_shown_coverage(cur, company_id=company_id)
        m4 = health_queries.fetch_m4_carrier_diversity(cur, company_id=company_id)
        task_supply = fetch_company_verified_task_supply_on_cursor(
            cur, company_id=company_id, suite_id=suite_id
        )
        rlvr = health_queries.fetch_r1_r5_rlvr_readiness(
            cur, company_id=company_id, long_doc_char_threshold=long_doc_char_threshold
        )
        sys_seed = health_queries.fetch_system_seed_entity_share(cur, company_id=company_id)

    return _HealthSnapshotRaw(
        header=header,
        eff_seq=eff_seq,
        eff_time=eff_time,
        suite_id=suite_id,
        s1=s1,
        s2=s2,
        s3=s3,
        s4=s4,
        s5=s5,
        blockage=eff_blockage,
        p2=p2,
        p3=p3,
        p4=p4,
        b1a=b1a,
        b1b=b1b,
        b2_matrix=b2_matrix,
        b3=b3,
        b4_pop=b4_pop,
        m1=m1,
        m2=m2,
        m3=m3,
        m4=m4,
        task_supply=task_supply,
        rlvr=rlvr,
        sys_seed_share=sys_seed,
    )


def _assemble_report(
    raw: _HealthSnapshotRaw,
    *,
    company_id: UUID,
    b4_audit: StratifiedBehaviorAuditReport,
    long_doc_char_threshold: int,
) -> FiveDimHealthReport:
    inst_ver = b4_audit.instrument_version
    win = f"company={company_id} [tick_0..seq={raw.eff_seq}] as_of={raw.eff_time.isoformat()}"

    structural, s4_num = build_structural_readings(
        raw,
        win=win,
        inst_ver=inst_ver,
        card_cls=MetricDefinitionCard,
        reading_cls=HealthMetricReading,
    )
    process, p1_rate, p1_wait, p3_zero = build_process_readings(
        raw,
        win=win,
        inst_ver=inst_ver,
        card_cls=MetricDefinitionCard,
        reading_cls=HealthMetricReading,
    )
    behavioral, b1b_tot, b2_jsd, b2_part, b3_rate = build_behavioral_readings(
        raw,
        b4_audit=b4_audit,
        win=win,
        inst_ver=inst_ver,
        card_cls=MetricDefinitionCard,
        reading_cls=HealthMetricReading,
    )
    material, task_supply, rlvr_slice, m1_rate, m2_ratio, m3_shown = build_material_task_and_rlvr(
        raw,
        win=win,
        inst_ver=inst_ver,
        long_doc_char_threshold=long_doc_char_threshold,
        card_cls=MetricDefinitionCard,
        reading_cls=HealthMetricReading,
        rlvr_cls=RLVRReadinessSlice,
    )
    ts = raw.task_supply
    rv = raw.rlvr
    flags = detect_pathological_flags(
        lifecycle_state=raw.header.lifecycle_state,
        s1_cycles=raw.s1[0],
        s2_acl_violations=raw.s2.total_violations,
        s3_version_violations=raw.s3[0],
        s4_ref_violations=s4_num,
        s5_bm25_lag=raw.s5[3],
        p1_true_blockage_rate=p1_rate,
        p1_reasonable_wait_count=p1_wait,
        p3_zero_delay_ratio=p3_zero,
        b1b_people_acts_total=b1b_tot,
        b2_mean_pairwise_jsd=b2_jsd,
        b2_active_participation_ratio=b2_part,
        active_internal_actors=rv.active_internal_actors,
        b3_spin_rate=b3_rate,
        m1_substantive_rate=m1_rate,
        m2_multiversion_ratio=m2_ratio,
        m3_shown_receipt_rate=m3_shown,
        t1_verified_tasks=ts.verified_tasks,
        t1_unique_clusters=ts.unique_evidence_clusters,
        r1_long_doc_count=rv.r1_long_doc_cnt,
        r3_revocation_count=rv.r3_group_revocations,
        r5_live_entity_count=rv.r5_live_entity_cnt,
        system_seed_live_cnt=raw.sys_seed_share[0],
        all_live_entity_cnt=raw.sys_seed_share[1],
    )
    return FiveDimHealthReport(
        company_id=company_id,
        org_name=raw.header.org_name,
        domain_pack=raw.header.domain_pack,
        lifecycle_state=raw.header.lifecycle_state,
        snapshot_seq=raw.eff_seq,
        as_of=raw.eff_time,
        instrument_version=inst_ver,
        structural_health=structural,
        process_causality=process,
        behavioral_realism=behavioral,
        material_usability=material,
        task_supply=task_supply,
        rlvr_readiness=rlvr_slice,
        pathological_flags=flags,
    )


def _assert_conn_idle_before_llm(conn: psycopg.Connection[Any]) -> None:
    """Refuse open outer transactions when B4 classification will run after the DB snapshot."""
    if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
        raise RuntimeError(
            "generate_company_health_report / agenerate_company_health_report with an active "
            "behavior classifier requires an IDLE psycopg connection (no open outer transaction) "
            "to guarantee Zero-DB-During-LLM (zero 'idle in transaction' sessions)."
        )


def generate_company_health_report(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    snapshot_seq: int | None = None,
    as_of: datetime | None = None,
    suite_id: UUID | None = None,
    blockage_report: FiveStepDiagnosisReport | None = None,
    diagnosis_thresholds: DiagnosisThresholds | None = None,
    behavior_classifier: BehaviorClassifierCallable | None = None,
    behavior_llm_provider: LLMProvider | None = None,
    behavior_classifier_id: str | None = None,
    behavior_profile_id: str | None = None,
    behavior_categories: Sequence[str] = DEFAULT_BEHAVIOR_CATEGORIES,
    sample_seed: str = "tc24-default",
    sample_n0: int = DEFAULT_SAMPLE_N0,
    small_n_threshold: int = DEFAULT_SMALL_N_THRESHOLD,
    max_behavior_sample_budget: int | None = None,
    long_doc_char_threshold: int = DEFAULT_SHORT_RECORD_THRESHOLD,
    base_instrument_version: str = "pgcompany-health-v1",
    prompt_override_dir: str | Path | None = None,
) -> FiveDimHealthReport:
    """Generate a composite-score-free 5-dim health & RLVR readiness report (READ ONLY txn)."""
    if behavior_classifier is None and behavior_llm_provider is not None:
        assert_no_running_loop_for_sync_llm()
    if behavior_classifier is not None or behavior_llm_provider is not None:
        _assert_conn_idle_before_llm(conn)
    raw = _collect_readonly_health_snapshot(
        conn,
        company_id=company_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        suite_id=suite_id,
        blockage_report=blockage_report,
        diagnosis_thresholds=diagnosis_thresholds,
        long_doc_char_threshold=long_doc_char_threshold,
    )
    # Runs strictly AFTER the READ ONLY DB transaction closes (Zero-DB-During-LLM!)
    b4_audit = run_behavior_taxonomy_audit(
        raw.b4_pop,
        company_id=company_id,
        base_instrument_version=base_instrument_version,
        behavior_classifier=behavior_classifier,
        behavior_llm_provider=behavior_llm_provider,
        behavior_classifier_id=behavior_classifier_id,
        behavior_profile_id=behavior_profile_id,
        behavior_categories=behavior_categories,
        sample_seed=sample_seed,
        sample_n0=sample_n0,
        small_n_threshold=small_n_threshold,
        max_budget=max_behavior_sample_budget,
        prompt_override_dir=prompt_override_dir,
    )
    return _assemble_report(
        raw,
        company_id=company_id,
        b4_audit=b4_audit,
        long_doc_char_threshold=long_doc_char_threshold,
    )


async def agenerate_company_health_report(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    behavior_llm_provider: LLMProvider,
    snapshot_seq: int | None = None,
    as_of: datetime | None = None,
    suite_id: UUID | None = None,
    blockage_report: FiveStepDiagnosisReport | None = None,
    diagnosis_thresholds: DiagnosisThresholds | None = None,
    behavior_classifier_id: str | None = None,
    behavior_profile_id: str | None = None,
    behavior_categories: Sequence[str] = DEFAULT_BEHAVIOR_CATEGORIES,
    sample_seed: str = "tc24-default",
    sample_n0: int = DEFAULT_SAMPLE_N0,
    small_n_threshold: int = DEFAULT_SMALL_N_THRESHOLD,
    max_behavior_sample_budget: int | None = None,
    max_behavior_concurrency: int = 8,
    long_doc_char_threshold: int = DEFAULT_SHORT_RECORD_THRESHOLD,
    base_instrument_version: str = "pgcompany-health-v1",
    prompt_override_dir: str | Path | None = None,
) -> FiveDimHealthReport:
    """Async variant using ``LLMProvider`` for ``B4`` behavioral classification outside DB txn."""
    _assert_conn_idle_before_llm(conn)
    raw = _collect_readonly_health_snapshot(
        conn,
        company_id=company_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        suite_id=suite_id,
        blockage_report=blockage_report,
        diagnosis_thresholds=diagnosis_thresholds,
        long_doc_char_threshold=long_doc_char_threshold,
    )
    b4_audit = await arun_behavior_taxonomy_audit(
        raw.b4_pop,
        company_id=company_id,
        behavior_llm_provider=behavior_llm_provider,
        base_instrument_version=base_instrument_version,
        behavior_classifier_id=behavior_classifier_id,
        behavior_profile_id=behavior_profile_id,
        behavior_categories=behavior_categories,
        sample_seed=sample_seed,
        sample_n0=sample_n0,
        small_n_threshold=small_n_threshold,
        max_budget=max_behavior_sample_budget,
        max_concurrency=max_behavior_concurrency,
        prompt_override_dir=prompt_override_dir,
    )
    return _assemble_report(
        raw,
        company_id=company_id,
        b4_audit=b4_audit,
        long_doc_char_threshold=long_doc_char_threshold,
    )


__all__ = [
    "BEHAVIOR_CLASSIFIER_PROMPT",
    "DEFAULT_BEHAVIOR_CATEGORIES",
    "BehaviorClassifierCallable",
    "FiveDimHealthReport",
    "HealthDimension",
    "HealthMetricReading",
    "InstrumentVersionMismatchError",
    "MetricDefinitionCard",
    "MetricTrendSeries",
    "PathologicalFlag",
    "RLVRReadinessSlice",
    "StratifiedBehaviorAuditReport",
    "TargetProvenance",
    "agenerate_company_health_report",
    "build_health_instrument_version",
    "build_metric_trend_series",
    "generate_company_health_report",
]
