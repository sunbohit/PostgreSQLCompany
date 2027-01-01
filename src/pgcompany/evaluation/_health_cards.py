"""Builders for all 20 four-line ``MetricDefinitionCard`` readings & RLVR readiness slice."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pgcompany.evaluation._health_behavior import StratifiedBehaviorAuditReport
from pgcompany.evaluation._health_stats import (
    mean_pairwise_jsd,
    normalized_gini,
    normalized_shannon_entropy,
)

if TYPE_CHECKING:
    from pgcompany.evaluation.health_report import (
        HealthDimension,
        HealthMetricReading,
        MetricDefinitionCard,
        RLVRReadinessSlice,
        TargetProvenance,
        _HealthSnapshotRaw,
    )

TRUE_BLOCKAGE_CATEGORIES: frozenset[str] = frozenset(
    {
        "infeasible_constraints",
        "information_or_acl_gap",
        "capacity_or_approval_bottleneck",
        "actor_stall_or_model_fault",
    }
)

# Exact cross-domain collaborative communication entity types & tools (excludes delete_*/cancel_*)
COMMUNICATION_ENTITY_TYPES: frozenset[str] = frozenset(
    {
        "message",
        "email",
        "comment",
        "doc_comment",
        "code_review",
        "rfq",
        "vendor_quote",
    }
)
COMMUNICATION_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "send_message",
        "comment_on_document",
        "submit_code_review",
        "disclose_issue",
        "issue_rfq",
        "submit_vendor_quote",
    }
)


def ratio(num: int | float, den: int | float) -> float | None:
    return (float(num) / float(den)) if den > 0 else None


def _rd(
    card_cls: type[MetricDefinitionCard],
    reading_cls: type[HealthMetricReading],
    mid: str,
    dim: HealthDimension,
    name: str,
    win: str,
    num_den: str,
    excl: str,
    tier: TargetProvenance,
    inst_ver: str,
    num: int | float,
    den: int | float,
    val: float | None,
    unit: str,
    details: dict[str, object],
    sampling_audit: StratifiedBehaviorAuditReport | None = None,
) -> HealthMetricReading:
    return reading_cls(
        definition=card_cls(
            metric_id=mid,
            dimension=dim,
            metric_name=name,
            population_and_window=win,
            numerator_and_denominator=num_den,
            exclusions_and_instrument=f"{excl}; instrument_version={inst_ver}",
            provenance_tier=tier,
            instrument_version=inst_ver,
        ),
        numerator=num,
        denominator=den,
        value=val,
        unit=unit,
        details=details,
        sampling_audit=sampling_audit,
    )


def build_structural_readings(
    raw: _HealthSnapshotRaw,
    *,
    win: str,
    inst_ver: str,
    card_cls: type[MetricDefinitionCard],
    reading_cls: type[HealthMetricReading],
) -> tuple[tuple[HealthMetricReading, ...], int]:
    s4_num = raw.s4[0] + raw.s4[2]
    s4_den = raw.s4[1] + raw.s4[3]
    c, r = card_cls, reading_cls
    readings = (
        _rd(
            c,
            r,
            "S1_reporting_tree_acyclic",
            "structural_health",
            "Reporting Tree Acyclicity Violations",
            win,
            "active internal actors strictly ON a reports_to cycle / active internal actors",
            "inactive/departed actors, non-cycle branch leaves, and superseded edges",
            "hard_invariant",
            inst_ver,
            raw.s1[0],
            raw.s1[1],
            ratio(raw.s1[0], raw.s1[1]),
            "violation_ratio",
            {"cycle_actors": raw.s1[0], "active_internal_actors": raw.s1[1]},
        ),
        _rd(
            c,
            r,
            "S2_acl_internal_token_integrity",
            "structural_health",
            "@internal & Offboarding ACL Token Integrity Violations",
            win,
            "(active @internal/empty-token violations + departed actors holding live tokens) "
            "/ all non-system actors",
            "actor_kind='system'",
            "hard_invariant",
            inst_ver,
            raw.s2.total_violations,
            raw.s2.total_non_system_actors,
            ratio(raw.s2.total_violations, raw.s2.total_non_system_actors),
            "violation_ratio",
            {
                "violations": raw.s2.total_violations,
                "active_violations": raw.s2.active_violations,
                "departed_with_active_tokens": raw.s2.departed_with_active_tokens,
                "active_non_system_actors": raw.s2.active_non_system_actors,
                "departed_non_system_actors": raw.s2.departed_non_system_actors,
            },
        ),
        _rd(
            c,
            r,
            "S3_entity_version_monotonicity_and_time_order",
            "structural_health",
            "Entity Cross-Version Monotonicity & SHA-256 Integrity Violations",
            win,
            "entities violating 1..N continuity, LAG() commit_seq/available_at, or 64-hex SHA / N",
            "none (single versions may legitimately have available_at < occurred_at)",
            "hard_invariant",
            inst_ver,
            raw.s3[0],
            raw.s3[1],
            ratio(raw.s3[0], raw.s3[1]),
            "violation_ratio",
            {"violations": raw.s3[0], "distinct_entities": raw.s3[1]},
        ),
        _rd(
            c,
            r,
            "S4_cas_blob_and_obligation_referential_integrity",
            "structural_health",
            "CAS Blob & Obligation Referential Integrity Violations",
            win,
            "(dangling CAS refs + dangling obligation refs) / (binary entities + obligations)",
            "none",
            "hard_invariant",
            inst_ver,
            s4_num,
            s4_den,
            ratio(s4_num, s4_den),
            "violation_ratio",
            {
                "dangling_blobs": raw.s4[0],
                "binary_entities": raw.s4[1],
                "dangling_obligations": raw.s4[2],
                "total_obligations": raw.s4[3],
            },
        ),
        _rd(
            c,
            r,
            "S5_index_watermark_lag",
            "structural_health",
            "BM25 Search Index Watermark Lag",
            win,
            "companies.current_commit_seq - company_index_watermarks.bm25_seq",
            "none; must equal 0 on finished/stopped/archived snapshots",
            "hard_invariant",
            inst_ver,
            raw.s5[3],
            raw.s5[1],
            float(raw.s5[3]),
            "commit_seq_lag",
            {
                "lifecycle_state": raw.s5[0],
                "current_commit_seq": raw.s5[1],
                "bm25_seq": raw.s5[2],
                "bm25_lag": raw.s5[3],
            },
        ),
    )
    return readings, s4_num


def build_process_readings(
    raw: _HealthSnapshotRaw,
    *,
    win: str,
    inst_ver: str,
    card_cls: type[MetricDefinitionCard],
    reading_cls: type[HealthMetricReading],
) -> tuple[tuple[HealthMetricReading, ...], float | None, int, float | None]:
    non_routine = [d for d in raw.blockage.obligation_diagnoses if d.obligation_kind != "routine"]
    p1_blocked = sum(1 for d in non_routine if d.category in TRUE_BLOCKAGE_CATEGORIES)
    p1_wait = sum(1 for d in non_routine if d.category == "reasonable_wait")
    p1_healthy = sum(1 for d in non_routine if d.category == "healthy")
    # Include witnessed-done non-routine obligations alongside active open/waiting obligations
    # so a healthy company that already completed 6/7 outcomes is not falsely flagged as 100%
    # blocked (PATHO-04) because 1 open obligation remains. Missed/cancelled items never dilute
    # the denominator.
    p1_done_witnessed = raw.p2[0]
    p1_active_den = len(non_routine)
    p1_den = p1_done_witnessed + p1_active_den
    p1_rate = ratio(p1_blocked, p1_den)
    p3_zero = ratio(raw.p3[0], raw.p3[1])
    c, r = card_cls, reading_cls
    readings = (
        _rd(
            c,
            r,
            "P1_true_blockage_vs_reasonable_wait",
            "process_causality",
            "True Process Blockage Rate (Excluding Reasonable Wait)",
            win,
            (
                "active non-routine Steps 1/2/3/5 true blockage / "
                "(done_witnessed + active non-routine obligations)"
            ),
            (
                "obligation_kind='routine'; missed/cancelled excluded; "
                "Step-4 reasonable_wait excluded from numerator"
            ),
            "derived_hypothesis",
            inst_ver,
            p1_blocked,
            p1_den,
            p1_rate,
            "ratio",
            {
                "true_blockage_count": p1_blocked,
                "reasonable_wait_count": p1_wait,
                "reasonable_wait_rate": ratio(p1_wait, p1_den),
                "healthy_in_progress_count": p1_healthy,
                "active_non_routine_count": p1_active_den,
                "done_witnessed_non_routine_count": p1_done_witnessed,
                "active_only_blockage_rate": ratio(p1_blocked, p1_active_den),
                "overall_diagnosis_category": raw.blockage.overall_category,
                "step_counts": dict(raw.blockage.step_counts),
            },
        ),
        _rd(
            c,
            r,
            "P2_oneshot_obligation_delivery_and_miss_rate",
            "process_causality",
            "One-Shot Obligation Witnessed Delivery Rate",
            win,
            "witnessed done non-routine obligations / total non-routine obligations",
            "obligation_kind='routine'",
            "derived_hypothesis",
            inst_ver,
            raw.p2[0],
            raw.p2[3],
            ratio(raw.p2[0], raw.p2[3]),
            "ratio",
            {
                "done_witnessed": raw.p2[0],
                "missed_count": raw.p2[1],
                "missed_rate": ratio(raw.p2[1], raw.p2[3]),
                "open_or_waiting_count": raw.p2[2],
                "total_oneshot": raw.p2[3],
            },
        ),
        _rd(
            c,
            r,
            "P3_response_latency_and_zero_delay_collapse",
            "process_causality",
            "Sub-60s Instant-Reply Collapse Ratio & Latency Quantiles",
            win,
            "witnessed one-shot completed in < 60s / witnessed completed one-shot obligations",
            "obligation_kind='routine' and unfinished obligations",
            "derived_hypothesis",
            inst_ver,
            raw.p3[0],
            raw.p3[1],
            p3_zero,
            "ratio",
            {"lt_60s": raw.p3[0], "p50_minutes": raw.p3[2], "p90_minutes": raw.p3[3]},
        ),
        _rd(
            c,
            r,
            "P4_causal_edge_propagation_density",
            "process_causality",
            "Non-Seed Causal Edge Propagation Density",
            win,
            "active non-reports_to edges from actor/external_arrival commits / people entities",
            "reports_to edges and origin_kind IN ('seed','system','control_plane')",
            "derived_hypothesis",
            inst_ver,
            raw.p4[0],
            raw.p4[1],
            ratio(raw.p4[0], raw.p4[1]),
            "edges_per_entity",
            {"causal_edges": raw.p4[0], "people_entities": raw.p4[1]},
        ),
    )
    return readings, p1_rate, p1_wait, p3_zero


def build_behavioral_readings(
    raw: _HealthSnapshotRaw,
    *,
    b4_audit: StratifiedBehaviorAuditReport,
    win: str,
    inst_ver: str,
    card_cls: type[MetricDefinitionCard],
    reading_cls: type[HealthMetricReading],
) -> tuple[tuple[HealthMetricReading, ...], int, float | None, float | None, float | None]:
    b1a_tot = sum(raw.b1a.values())
    b1b_tot = sum(raw.b1b.values())
    b1a_matched = sorted(k for k in raw.b1a if k in COMMUNICATION_ENTITY_TYPES)
    b1b_matched = sorted(t for t in raw.b1b if t in COMMUNICATION_TOOL_NAMES)
    b1a_comm = sum(raw.b1a[k] for k in b1a_matched)
    b1b_comm = sum(raw.b1b[t] for t in b1b_matched)
    per_actor = [sum(d.values()) for d in raw.b2_matrix.values()]
    acting_cnt = sum(1 for x in per_actor if x > 0)
    b2_part = ratio(acting_cnt, len(per_actor))
    b2_gini = normalized_gini(per_actor)
    b2_jsd = mean_pairwise_jsd(list(raw.b2_matrix.values()))
    b3_rate = ratio(raw.b3[0], raw.b3[1])
    c, r = card_cls, reading_cls
    b4_num = (
        b4_audit.valid_classified_count
        if b4_audit.classifier_enabled
        else b4_audit.planned_sample_n
    )
    b4_den = b4_audit.sampled_count if b4_audit.classifier_enabled else b4_audit.total_population_n
    readings = (
        _rd(
            c,
            r,
            "B1a_people_created_entity_mix",
            "behavioral_realism",
            "Real-People Proactive Communication Entity Share & Mix",
            win,
            "people-created communication entities (exact set: message/email/comment/"
            "doc_comment/code_review/rfq/vendor_quote) / total people-created entities",
            "actor_kind='system' and origin_kind IN ('seed','system','control_plane','import')",
            "derived_hypothesis",
            inst_ver,
            b1a_comm,
            b1a_tot,
            ratio(b1a_comm, b1a_tot),
            "ratio",
            {
                "matched_communication_entity_types": b1a_matched,
                "by_entity_type": dict(raw.b1a),
                "shares_by_entity_type": {
                    k: v / b1a_tot for k, v in raw.b1a.items() if b1a_tot > 0
                },
            },
        ),
        _rd(
            c,
            r,
            "B1b_people_measurable_action_mix",
            "behavioral_realism",
            "Real-People Proactive Communication Action Share & Mix",
            win,
            "committed/scheduled people communication acts (exact set: send_message/"
            "comment_on_document/submit_code_review/disclose_issue/issue_rfq/submit_vendor_quote) "
            "/ total people measurable acts",
            "actor_kind='system', is_measurable_act=FALSE, and delete_*/cancel_* mutations",
            "derived_hypothesis",
            inst_ver,
            b1b_comm,
            b1b_tot,
            ratio(b1b_comm, b1b_tot),
            "ratio",
            {
                "matched_communication_tools": b1b_matched,
                "by_tool_name": dict(raw.b1b),
                "shares_by_tool_name": {k: v / b1b_tot for k, v in raw.b1b.items() if b1b_tot > 0},
            },
        ),
        _rd(
            c,
            r,
            "B2_actor_behavioral_diversity_gini_and_jsd",
            "behavioral_realism",
            "Actor Behavioral Diversity (Pairwise JSD, Normalized Gini & Participation)",
            win,
            "mean pairwise base-2 JSD across acting internal actors (normalized Gini & "
            "active_participation_ratio over all active internal actors)",
            "actor_kind<>'internal', is_active=FALSE, is_measurable_act=FALSE",
            "derived_hypothesis",
            inst_ver,
            acting_cnt,
            len(per_actor),
            b2_jsd,
            "jsd_base2",
            {
                "active_internal_actors": len(per_actor),
                "acting_internal_actors": acting_cnt,
                "active_participation_ratio": b2_part,
                "activity_gini": b2_gini,
                "mean_pairwise_jsd": b2_jsd,
            },
        ),
        _rd(
            c,
            r,
            "B3_no_progress_spin_rate",
            "behavioral_realism",
            "No-Progress Action Spin Rate",
            win,
            "(rejected/failed + <=30m consecutive identical committed (tool, args_digest)) "
            "/ people acts",
            "actor_kind='system', is_measurable_act=FALSE, cross-window (>30m) routine acts, "
            "and successful post-rejection recovery retries",
            "derived_hypothesis",
            inst_ver,
            raw.b3[0],
            raw.b3[1],
            b3_rate,
            "ratio",
            {"spin_acts": raw.b3[0], "total_people_acts": raw.b3[1]},
        ),
        _rd(
            c,
            r,
            "B4_stratified_behavior_taxonomy_audit",
            "behavioral_realism",
            "FPC-Stratified Behavioral Taxonomy Audit & Parse-Failure Disclosure",
            win,
            "valid_classified_count / sampled_count (HT + boundary-safe 95% Korn-Graubard CI + "
            "sample Manski bounds + joint 95% Imbens-Manski bounds)",
            "actor_kind='system', is_measurable_act=FALSE; parse/provider failures never folded "
            "into 0 (LLMBudgetExceededError propagates)",
            "derived_hypothesis",
            inst_ver,
            b4_num,
            b4_den,
            ratio(b4_num, b4_den),
            "valid_classification_rate" if b4_audit.classifier_enabled else "planned_sample_ratio",
            {
                "classifier_enabled": b4_audit.classifier_enabled,
                "sampling_mode": b4_audit.sampling_mode,
                "parse_failure_rate": b4_audit.parse_failure_rate,
                "schema_parse_error_count": b4_audit.schema_parse_error_count,
                "provider_error_count": b4_audit.provider_error_count,
                "missingness_exceeds_5pct": b4_audit.missingness_exceeds_5pct,
                "uncovered_strata": list(b4_audit.uncovered_strata),
                "uncovered_population_share": b4_audit.uncovered_population_share,
            },
            sampling_audit=b4_audit,
        ),
    )
    return readings, b1b_tot, b2_jsd, b2_part, b3_rate


def build_material_task_and_rlvr(
    raw: _HealthSnapshotRaw,
    *,
    win: str,
    inst_ver: str,
    long_doc_char_threshold: int,
    card_cls: type[MetricDefinitionCard],
    reading_cls: type[HealthMetricReading],
    rlvr_cls: type[RLVRReadinessSlice],
) -> tuple[
    tuple[HealthMetricReading, ...],
    tuple[HealthMetricReading, ...],
    RLVRReadinessSlice,
    float | None,
    float | None,
    float | None,
]:
    c, r = card_cls, reading_cls
    m1_rate = ratio(raw.m1[0], raw.m1[1])
    m2_ratio = ratio(raw.m2[0], raw.m2[1])
    m3_shown = ratio(raw.m3[1], raw.m3[2])
    m4_ent = normalized_shannon_entropy(raw.m4)
    m4_tot = sum(raw.m4.values())
    no_sys = "superseded/deleted versions and origin_kind IN ('system','control_plane')"

    material = (
        _rd(
            c,
            r,
            "M1_substantive_body_non_placeholder_rate",
            "material_usability",
            "Substantive Non-Placeholder Body Rate",
            win,
            "live non-system entities with trimmed len >= 80 and 0 POSIX placeholder hits / live",
            no_sys,
            "derived_hypothesis",
            inst_ver,
            raw.m1[0],
            raw.m1[1],
            m1_rate,
            "ratio",
            {"substantive_count": raw.m1[0], "live_entities": raw.m1[1]},
        ),
        _rd(
            c,
            r,
            "M2_multi_version_evolution_ratio",
            "material_usability",
            "Multi-Version Entity Evolution Ratio",
            win,
            "distinct non-system entities with MAX(version) >= 2 / distinct non-system entities",
            "origin_kind IN ('system','control_plane')",
            "derived_hypothesis",
            inst_ver,
            raw.m2[0],
            raw.m2[1],
            m2_ratio,
            "ratio",
            {
                "evolved_entities": raw.m2[0],
                "distinct_entities": raw.m2[1],
                "median_max_version": raw.m2[2],
            },
        ),
        _rd(
            c,
            r,
            "M3_binary_and_shown_receipt_coverage",
            "material_usability",
            "Non-Author Objective Read (shown) & CAS Binary Coverage",
            win,
            "live non-system entities with >=1 non-author 'shown' receipt / live entities",
            no_sys,
            "derived_hypothesis",
            inst_ver,
            raw.m3[1],
            raw.m3[2],
            m3_shown,
            "ratio",
            {
                "with_cas_blob": raw.m3[0],
                "cas_blob_rate": ratio(raw.m3[0], raw.m3[2]),
                "shown_by_other": raw.m3[1],
                "live_entities": raw.m3[2],
            },
        ),
        _rd(
            c,
            r,
            "M4_carrier_diversity_entropy",
            "material_usability",
            "Cross-Carrier Entity Diversity (Normalized Shannon Entropy)",
            win,
            "H / ln(K) over live non-system entity_type counts (num = distinct entity_type count)",
            no_sys,
            "derived_hypothesis",
            inst_ver,
            len(raw.m4),
            m4_tot,
            m4_ent,
            "normalized_entropy",
            {"distinct_entity_types": len(raw.m4), "by_entity_type": dict(raw.m4)},
        ),
    )

    ts = raw.task_supply
    ts_win = f"{win} suite_id={raw.suite_id}" if raw.suite_id is not None else win
    ts_excl = (
        f"task_cases.stage <> 'verified' or suite_id <> {raw.suite_id}"
        if raw.suite_id is not None
        else "task_cases.stage <> 'verified'"
    )
    task_supply = (
        _rd(
            c,
            r,
            "T1_task_supply_and_independent_evidence_clusters",
            "task_supply",
            "Verified Task Supply vs Independent Evidence Clusters",
            ts_win,
            "verified task_cases count / distinct non-null QualityFacets evidence_cluster_id count",
            ts_excl,
            "derived_hypothesis",
            inst_ver,
            ts.verified_tasks,
            ts.unique_evidence_clusters,
            ratio(ts.verified_tasks, ts.unique_evidence_clusters),
            "tasks_per_cluster",
            {
                "suite_id": str(raw.suite_id) if raw.suite_id is not None else None,
                "verified_task_count": ts.verified_tasks,
                "unique_evidence_cluster_count": ts.unique_evidence_clusters,
                "missing_cluster_id_tasks": ts.missing_cluster_id_tasks,
            },
        ),
        _rd(
            c,
            r,
            "T2_task_quality_facets_and_twin_balance",
            "task_supply",
            "Low-Shortcut Verified Task Share & QualityFacets Balance",
            ts_win,
            "verified tasks with shortcut_risk='low' / verified tasks",
            ts_excl,
            "derived_hypothesis",
            inst_ver,
            ts.low_shortcut_tasks,
            ts.verified_tasks,
            ratio(ts.low_shortcut_tasks, ts.verified_tasks),
            "ratio",
            {
                "suite_id": str(raw.suite_id) if raw.suite_id is not None else None,
                "low_shortcut_tasks": ts.low_shortcut_tasks,
                "non_low_realism_tasks": ts.non_low_realism_tasks,
                "non_low_realism_rate": ratio(ts.non_low_realism_tasks, ts.verified_tasks),
                "paired_twin_tasks": ts.paired_twin_tasks,
                "paired_twin_rate": ratio(ts.paired_twin_tasks, ts.verified_tasks),
                "by_task_kind": dict(ts.by_task_kind),
            },
        ),
    )

    rv = raw.rlvr
    r1_ratio = ratio(rv.r1_long_doc_cnt, rv.r5_live_entity_cnt)
    r2_ratio = ratio(rv.r2_bitemporal_entity_cnt, rv.r2_distinct_entity_cnt)
    r4_ratio = ratio(rv.r4_pending_write_obligations, rv.r4_total_oneshot_obligations)
    r5_per_actor = ratio(rv.r5_live_entity_cnt, rv.active_internal_actors)
    rlvr_readings = (
        _rd(
            c,
            r,
            "R1_long_document_pagination_ratio",
            "rlvr_readiness",
            f"Long Document (> {long_doc_char_threshold} chars) Pagination Share",
            win,
            f"live non-system entities > {long_doc_char_threshold} chars / live entities",
            no_sys,
            "derived_hypothesis",
            inst_ver,
            rv.r1_long_doc_cnt,
            rv.r5_live_entity_cnt,
            r1_ratio,
            "ratio",
            {"long_doc_count": rv.r1_long_doc_cnt, "threshold_chars": long_doc_char_threshold},
        ),
        _rd(
            c,
            r,
            "R2_bitemporal_multiversion_or_future_ratio",
            "rlvr_readiness",
            "Multi-Version / Future-Available Bitemporal Entity Share",
            win,
            "entities with MAX(version)>=2 OR available_at>occurred_at / distinct entities",
            "origin_kind IN ('system','control_plane')",
            "derived_hypothesis",
            inst_ver,
            rv.r2_bitemporal_entity_cnt,
            rv.r2_distinct_entity_cnt,
            r2_ratio,
            "ratio",
            {
                "bitemporal_entities": rv.r2_bitemporal_entity_cnt,
                "distinct_entities": rv.r2_distinct_entity_cnt,
            },
        ),
        _rd(
            c,
            r,
            "R3_dynamic_revocation_and_departure_supply",
            "rlvr_readiness",
            "Dynamic ACL Revocation & Departure Supply",
            win,
            "group_memberships(is_active=FALSE) count (departures & invalidations in details)",
            "counts ONLY is_active=FALSE rows (never double-counts superseded rows)",
            "derived_hypothesis",
            inst_ver,
            rv.r3_group_revocations,
            max(1, rv.active_internal_actors + rv.r3_departed_actors),
            float(rv.r3_group_revocations),
            "revocation_events",
            {
                "group_revocations": rv.r3_group_revocations,
                "departed_internal_actors": rv.r3_departed_actors,
                "invalidated_memories": rv.r3_invalidated_memories,
            },
        ),
        _rd(
            c,
            r,
            "R4_pending_non_routine_write_obligations",
            "rlvr_readiness",
            "Pending Non-Routine Write Obligation Supply",
            win,
            "open/waiting non-routine obligations / total non-routine obligations",
            "obligation_kind='routine'",
            "derived_hypothesis",
            inst_ver,
            rv.r4_pending_write_obligations,
            rv.r4_total_oneshot_obligations,
            r4_ratio,
            "ratio",
            {
                "pending_write_obligations": rv.r4_pending_write_obligations,
                "total_oneshot_obligations": rv.r4_total_oneshot_obligations,
            },
        ),
        _rd(
            c,
            r,
            "R5_distractor_entity_density",
            "rlvr_readiness",
            "Live Non-System Entity Retrieval Density",
            win,
            "live non-system entities / active internal actors",
            no_sys,
            "derived_hypothesis",
            inst_ver,
            rv.r5_live_entity_cnt,
            rv.active_internal_actors,
            r5_per_actor,
            "entities_per_actor",
            {
                "live_entity_count": rv.r5_live_entity_cnt,
                "active_internal_actors": rv.active_internal_actors,
            },
        ),
    )
    rlvr_slice = rlvr_cls(
        long_doc_char_threshold=long_doc_char_threshold,
        long_doc_count=rv.r1_long_doc_cnt,
        long_doc_ratio=r1_ratio,
        multiversion_or_future_count=rv.r2_bitemporal_entity_cnt,
        multiversion_or_future_ratio=r2_ratio,
        dynamic_revocation_count=rv.r3_group_revocations,
        departed_actor_count=rv.r3_departed_actors,
        invalidated_memory_count=rv.r3_invalidated_memories,
        pending_write_obligation_count=rv.r4_pending_write_obligations,
        total_oneshot_obligation_count=rv.r4_total_oneshot_obligations,
        live_entity_count=rv.r5_live_entity_cnt,
        active_internal_actors=rv.active_internal_actors,
        entities_per_internal_actor=r5_per_actor,
        readings=rlvr_readings,
    )
    return material, task_supply, rlvr_slice, m1_rate, m2_ratio, m3_shown


__all__ = [
    "COMMUNICATION_ENTITY_TYPES",
    "COMMUNICATION_TOOL_NAMES",
    "TRUE_BLOCKAGE_CATEGORIES",
    "build_behavioral_readings",
    "build_material_task_and_rlvr",
    "build_process_readings",
    "build_structural_readings",
    "ratio",
]
