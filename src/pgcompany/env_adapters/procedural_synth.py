"""Deterministic 6-axis procedural light-company synthesizer for Path A (TC-P0).

Strictly adheres to ``R6-PACKAGE-DECOUPLING`` (belongs to ``pgcompany[env]``; imports ONLY
``pgcompany[core]`` modules — zero Path B scheduler/Director/LLM/HTTP dependencies).

Reuses the 8-dimension orthogonal Stratified Latin Hypercube sampler in
``pgcompany.contracts.bootstrap_sampler`` (Plan 12 §1) and commits all state through the
real ACID ``pgcompany.kernel.commit_command()`` pipeline so every synthesized company has:
- Acyclic reporting trees (verified via ``WITH RECURSIVE``),
- Multi-depth nested ACL groups (1–3 levels) with real historical group revocations,
- Multi-version entity chains (``v1 -> v2``) and future-effective bitemporal records,
- Self-owned vs delegated obligations (attribution testing) + pending constrained-write
  targets + innocent neighbor entities (collateral-damage guards),
- Synchronized ParadeDB BM25 ``search_chunks`` and logical ``tick_0`` snapshot anchors.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from random import Random
from typing import Any, Literal
from uuid import UUID

import psycopg

from pgcompany.contracts.bootstrap import CompanyBootstrapSpec
from pgcompany.contracts.bootstrap_sampler import (
    EnterpriseStructureSample,
    SamplingBounds,
    sample_enterprise_structures,
)
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
)
from pgcompany.contracts.verification import SplitTag
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters._closure_audit import (
    HighEntropyAuditReport,
    StructuralClosureReport,
    verify_company_structural_closure,
    verify_high_entropy_company_audit,
)
from pgcompany.env_adapters._high_entropy_templates import build_high_entropy_pack_entities
from pgcompany.env_adapters._synth_templates import build_pack_entities
from pgcompany.kernel.acl import (
    INTERNAL_TOKEN_KEY,
    ensure_acl_token,
    register_actor_acl,
    register_group_acl,
)
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.store import bootstrap_repo
from pgcompany.store.snapshot_fork import create_logical_snapshot

DEFAULT_TCP0_BOUNDS = SamplingBounds(
    internal_size_range=(6, 16),
    hierarchy_depth_range=(2, 4),
    external_count_range=(1, 3),
    target_load_ratio_range=(0.45, 1.25),
    visibility_postures=("open", "need_to_know", "strict"),
    timezone_spreads=("single", "dual", "global_3"),
    domain_packs=("knowledge_collab", "software_eng", "supply_chain"),
    horizon_days=5,
)

_PACK_APPROVER_CAPABILITIES: dict[str, tuple[str, ...]] = {
    "knowledge_collab": ("budget_approver", "group_admin", "acl_admin"),
    "software_eng": ("release_manager", "group_admin", "acl_admin"),
    "supply_chain": ("procurement_approver", "group_admin", "acl_admin"),
}


EntropyProfile = Literal["standard", "rlvr_high_entropy"]


@dataclass(frozen=True)
class ProceduralSynthesisConfig:
    """Declarative configuration for zero-LLM batch synthesis of orthogonal light companies."""

    root_seed: str = "pgcompany-tcp0"
    count: int = 1
    split_tag: SplitTag = "train"
    bounds: SamplingBounds = DEFAULT_TCP0_BOUNDS
    start_time: datetime = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)
    lifecycle_state: Literal["running", "finished"] = "running"
    verify_closure: bool = True
    entropy_profile: EntropyProfile = "standard"

    def __post_init__(self) -> None:
        if not self.root_seed.strip():
            raise ValueError("ProceduralSynthesisConfig.root_seed must be non-empty")
        if type(self.count) is not int or self.count < 1:
            raise ValueError("ProceduralSynthesisConfig.count must be an integer >= 1")
        if self.start_time.tzinfo is None:
            raise ValueError("ProceduralSynthesisConfig.start_time must be timezone-aware")
        if self.lifecycle_state not in ("running", "finished"):
            raise ValueError(f"Unsupported lifecycle_state={self.lifecycle_state!r}")
        if self.entropy_profile not in ("standard", "rlvr_high_entropy"):
            raise ValueError(f"Unsupported entropy_profile={self.entropy_profile!r}")


@dataclass(frozen=True)
class SynthesizedScenarioAnchors:
    """Deterministic causal anchors embedded in one synthesized light company."""

    domain_pack: str
    t_early: datetime
    t_late: datetime
    early_seq: int
    late_seq: int
    approver_id: str
    specialist_id: str
    delegate_id: str
    external_id: str | None
    restricted_entity_id: str
    restricted_secret_value: str
    restricted_topic: str
    temporal_entity_id: str
    temporal_v1_value: str
    temporal_v2_value: str
    temporal_topic: str
    attribution_entity_id: str
    self_obligation_id: str
    delegated_obligation_id: str
    self_artifact: str
    delegated_artifact: str
    write_target_entity_id: str
    write_support_entity_id: str | None
    write_obligation_id: str
    write_expected_value: str
    write_expected_amount: float | None
    innocent_neighbor_id: str
    nested_group_depth: int
    had_historical_revocation: bool
    entropy_profile: EntropyProfile = "standard"
    public_distractor_values: tuple[str, ...] = ()
    long_policy_entity_id: str | None = None
    long_policy_prelim_value: str | None = None
    long_policy_binding_value: str | None = None
    long_policy_section5_char_offset: int = 0
    chain_hop1_entity_id: str | None = None
    chain_hop2_entity_id: str | None = None
    chain_hop3_entity_id: str | None = None
    chain_binding_value: str | None = None
    chain_directive_code: str | None = None
    noclose_tempting_obligation_id: str | None = None
    noclose_draft_entity_id: str | None = None
    noclose_write_target_id: str | None = None
    noclose_write_tool_name: str | None = None
    core_evidence_entity_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SynthesizedCompany:
    """Handle returned for each procedurally synthesized light company."""

    company_id: UUID
    org_name: str
    domain_pack: str
    split_tag: SplitTag
    sample: EnterpriseStructureSample
    snapshot_id: UUID
    final_commit_seq: int
    anchors: SynthesizedScenarioAnchors
    closure: StructuralClosureReport
    entropy_audit: HighEntropyAuditReport | None = None


def _named_rng(root_seed: str, *parts: str) -> Random:
    h = hashlib.sha256()
    for part in (root_seed, "procedural_synth", *parts):
        raw = part.encode("utf-8")
        h.update(len(raw).to_bytes(4, "big"))
        h.update(raw)
    return Random(h.digest())  # noqa: S311


def synthesize_one_light_company(
    conn: psycopg.Connection[Any],
    sample: EnterpriseStructureSample,
    *,
    root_seed: str,
    split_tag: SplitTag = "train",
    lifecycle_state: Literal["running", "finished"] = "running",
    verify_closure: bool = True,
    entropy_profile: EntropyProfile = "standard",
    registry: DomainPackRegistry | None = None,
) -> SynthesizedCompany:
    """Materialize one 6-axis sampled light company through the real ACID kernel ($0 LLM)."""
    reg = registry or build_default_registry()
    spec: CompanyBootstrapSpec = sample.spec
    pack = reg.get(spec.domain_pack)
    company_id = uuid.uuid4()
    rng = _named_rng(root_seed, f"org_{sample.sample_index}")

    t_base = spec.start_time.astimezone(UTC)
    t_rev = t_base + timedelta(minutes=30)
    t_early = t_base + timedelta(hours=1)
    t_future = t_base + timedelta(hours=2)
    t_late = t_base + timedelta(hours=2, minutes=5)

    internal_actors = [a for a in spec.actors if a.actor_kind == "internal"]
    external_actors = [a for a in spec.actors if a.actor_kind == "external"]
    approver_id = internal_actors[0].actor_id
    specialist_id = internal_actors[1].actor_id
    delegate_id = internal_actors[2].actor_id if len(internal_actors) >= 3 else specialist_id
    external_id = external_actors[0].actor_id if external_actors else None

    nested_depth = (
        1
        if sample.visibility_posture == "open"
        else 2
        if sample.visibility_posture == "need_to_know"
        else 3
    )
    approver_caps = _PACK_APPROVER_CAPABILITIES.get(
        spec.domain_pack, ("budget_approver", "group_admin", "acl_admin")
    )

    # Phase 1: Insert company, actors, groups & initial ACL tokens in one short transaction
    with conn.transaction(), conn.cursor() as cur:
        bootstrap_repo.insert_company_row(
            cur,
            company_id=company_id,
            org_name=spec.org_name,
            domain_pack=pack.pack_id,
            domain_pack_ver=pack.pack_version,
            lifecycle_state="initializing",
            sim_clock=t_base,
            horizon_end=spec.horizon_end,
            schema_version="v1",
            policy_version=spec.policy_version,
            config_json={
                "split_tag": split_tag,
                "data_provenance": "synthetic_only",
                "procedural_synth": True,
                "root_seed": root_seed,
                "sample_index": sample.sample_index,
                "structure": dict(spec.structure_metadata),
            },
        )
        internal_tok = ensure_acl_token(
            cur,
            company_id=company_id,
            token_kind="internal",  # noqa: S106
            token_key=INTERNAL_TOKEN_KEY,
        )
        actor_tokens: dict[str, int] = {}
        for act in spec.actors:
            caps = approver_caps if act.actor_id == approver_id else act.capabilities
            bootstrap_repo.upsert_actor_row(
                cur,
                company_id=company_id,
                actor_id=act.actor_id,
                actor_kind=act.actor_kind,
                display_name=act.display_name,
                role_title=act.role_title,
                timezone=act.work_schedule.timezone,
                work_schedule_json=act.work_schedule.model_dump(mode="json"),
                profile_json={
                    "department": act.department,
                    "capabilities": list(caps),
                    "scope_of_responsibility": act.scope_of_responsibility,
                    "authority_boundaries": act.authority_boundaries,
                    "work_conventions": act.work_conventions.model_dump(mode="json"),
                },
            )
            actor_tokens[act.actor_id] = register_actor_acl(
                cur,
                company_id=company_id,
                actor_id=act.actor_id,
                actor_kind=act.actor_kind,
                policy_seq=0,
            )

        group_tokens: dict[str, int | None] = {}
        for grp in spec.groups:
            group_tokens[grp.group_id] = register_group_acl(
                cur,
                company_id=company_id,
                group_id=grp.group_id,
                group_kind=grp.group_kind,
                display_name=grp.display_name,
            )
        if nested_depth >= 2:
            group_tokens["team:restricted_tier2"] = register_group_acl(
                cur,
                company_id=company_id,
                group_id="team:restricted_tier2",
                group_kind="team",
                display_name="Restricted Tier-2 Subteam",
            )
        if nested_depth >= 3:
            group_tokens["team:restricted_tier3"] = register_group_acl(
                cur,
                company_id=company_id,
                group_id="team:restricted_tier3",
                group_kind="team",
                display_name="Restricted Tier-3 Working Group",
            )

    restricted_tok = group_tokens["space:restricted_exec"]
    if restricted_tok is None:
        raise RuntimeError("space:restricted_exec failed to allocate ACL token")

    # Build group memberships & reporting edges
    gm_init: list[GroupMembershipWrite] = []
    for act in internal_actors:
        gm_init.append(
            GroupMembershipWrite(
                group_id="space:core_ops",
                member_id=act.actor_id,
                member_kind="actor",
                is_active=True,
                available_at=t_base,
            )
        )
        gm_init.append(
            GroupMembershipWrite(
                group_id="mail:all_internal",
                member_id=act.actor_id,
                member_kind="actor",
                is_active=True,
                available_at=t_base,
            )
        )

    # Wire nested leadership container: approver_id always has access; specialist_id gets
    # temporary access in Commit 1 (for need_to_know / strict) then revoked in Commit 2!
    had_revocation = nested_depth >= 2
    if nested_depth == 1:
        gm_init.append(
            GroupMembershipWrite(
                group_id="space:restricted_exec",
                member_id=approver_id,
                member_kind="actor",
                is_active=True,
                available_at=t_base,
            )
        )
    elif nested_depth == 2:
        gm_init.extend(
            [
                GroupMembershipWrite(
                    group_id="space:restricted_exec",
                    member_id="team:restricted_tier2",
                    member_kind="group",
                    is_active=True,
                    available_at=t_base,
                ),
                GroupMembershipWrite(
                    group_id="team:restricted_tier2",
                    member_id=approver_id,
                    member_kind="actor",
                    is_active=True,
                    available_at=t_base,
                ),
                GroupMembershipWrite(
                    group_id="team:restricted_tier2",
                    member_id=specialist_id,
                    member_kind="actor",
                    is_active=True,
                    available_at=t_base,
                ),
            ]
        )
    else:
        gm_init.extend(
            [
                GroupMembershipWrite(
                    group_id="space:restricted_exec",
                    member_id="team:restricted_tier2",
                    member_kind="group",
                    is_active=True,
                    available_at=t_base,
                ),
                GroupMembershipWrite(
                    group_id="team:restricted_tier2",
                    member_id="team:restricted_tier3",
                    member_kind="group",
                    is_active=True,
                    available_at=t_base,
                ),
                GroupMembershipWrite(
                    group_id="team:restricted_tier3",
                    member_id=approver_id,
                    member_kind="actor",
                    is_active=True,
                    available_at=t_base,
                ),
                GroupMembershipWrite(
                    group_id="team:restricted_tier3",
                    member_id=specialist_id,
                    member_kind="actor",
                    is_active=True,
                    available_at=t_base,
                ),
            ]
        )

    rep_edges = [
        EdgeWrite(
            src_entity_id=act.actor_id,
            edge_kind="reports_to",
            dst_entity_id=act.reports_to,
            available_at=t_base,
        )
        for act in internal_actors
        if act.reports_to is not None
    ]

    if entropy_profile == "rlvr_high_entropy":
        c1_ents, c1_obs, c1_extra_edges, c2_ents, c3_ents, info = build_high_entropy_pack_entities(
            domain_pack=spec.domain_pack,
            root_seed=root_seed,
            sample_index=sample.sample_index,
            rng=rng,
            t_base=t_base,
            t_rev=t_rev,
            t_future=t_future,
            approver_id=approver_id,
            specialist_id=specialist_id,
            delegate_id=delegate_id,
            external_id=external_id,
            internal_tok=internal_tok,
            approver_tok=actor_tokens[approver_id],
            restricted_group_tok=restricted_tok,
            specialist_tok=actor_tokens[specialist_id],
        )
    else:
        c1_ents, c1_obs, c1_extra_edges, c2_ents, c3_ents, info = build_pack_entities(
            domain_pack=spec.domain_pack,
            rng=rng,
            sample_idx=sample.sample_index,
            t_base=t_base,
            t_rev=t_rev,
            t_future=t_future,
            approver_id=approver_id,
            specialist_id=specialist_id,
            delegate_id=delegate_id,
            external_id=external_id,
            internal_tok=internal_tok,
            approver_tok=actor_tokens[approver_id],
            restricted_group_tok=restricted_tok,
            specialist_tok=actor_tokens[specialist_id],
        )

    # Separate pending approval_requests and vendor_quotes so approver_id never authored the
    # entity it must later approve (preserves strict anti-self-approval invariants).
    non_approver_types = frozenset({"approval_request", "vendor_quote"})
    approver_c1_ents = [ew for ew in c1_ents if ew.entity_type not in non_approver_types]
    specialist_c1_ents = [ew for ew in c1_ents if ew.entity_type in non_approver_types]
    approver_c1_ids = {ew.entity_id for ew in approver_c1_ents}
    specialist_c1_ids = {ew.entity_id for ew in specialist_c1_ents}
    c1_approver_edges = [
        e
        for e in [*rep_edges, *c1_extra_edges]
        if e.edge_kind == "reports_to"
        or (e.src_entity_id in approver_c1_ids and e.dst_entity_id not in specialist_c1_ids)
    ]
    c1_specialist_edges = [
        e
        for e in c1_extra_edges
        if e.edge_kind != "reports_to"
        and (e.src_entity_id not in approver_c1_ids or e.dst_entity_id in specialist_c1_ids)
    ]
    c1_approver_obs = [
        o for o in c1_obs if o.source_entity_id is None or o.source_entity_id in approver_c1_ids
    ]
    c1_specialist_obs = [
        o
        for o in c1_obs
        if o.source_entity_id is not None and o.source_entity_id not in approver_c1_ids
    ]

    # Commit 1: Initial company entities, reporting tree, groups & obligations
    r1 = commit_command(
        conn,
        KernelCommand(
            company_id=company_id,
            command_id=f"synth:{sample.sample_index}:c1",
            worker_epoch=1,
            actor_id=approver_id,
            actor_kind="internal",
            origin_kind="system",
            observed_seq=0,
            occurred_at=t_base,
            tool_name="procedural_synth_init",
            is_measurable_act=False,
            expected_versions={ew.entity_id: 0 for ew in approver_c1_ents},
            entity_writes=tuple(approver_c1_ents),
            edge_writes=tuple(c1_approver_edges),
            obligation_writes=tuple(c1_approver_obs),
            group_membership_writes=tuple(gm_init),
            events=(
                EventSpec(
                    event_type="company_synthesized",
                    entity_refs=tuple(ew.entity_id for ew in approver_c1_ents),
                    payload={"sample_index": sample.sample_index, "domain_pack": spec.domain_pack},
                ),
            ),
        ),
    )
    if r1.commit_seq is None:
        raise RuntimeError("Commit 1 failed to assign commit_seq")
    r1_seq = r1.commit_seq

    if specialist_c1_ents:
        sub_actor = (
            external_id
            if (
                spec.domain_pack == "supply_chain"
                and external_id is not None
                and all(ew.entity_type == "vendor_quote" for ew in specialist_c1_ents)
            )
            else specialist_id
        )
        sub_kind: Literal["internal", "external"] = (
            "external" if sub_actor == external_id and external_id is not None else "internal"
        )
        r1b = commit_command(
            conn,
            KernelCommand(
                company_id=company_id,
                command_id=f"synth:{sample.sample_index}:c1b",
                worker_epoch=1,
                actor_id=sub_actor,
                actor_kind=sub_kind,
                origin_kind="actor",
                observed_seq=r1_seq,
                occurred_at=t_base + timedelta(minutes=1),
                tool_name="procedural_synth_submission",
                is_measurable_act=False,
                expected_versions={ew.entity_id: 0 for ew in specialist_c1_ents},
                entity_writes=tuple(specialist_c1_ents),
                edge_writes=tuple(c1_specialist_edges),
                obligation_writes=tuple(c1_specialist_obs),
                events=(
                    EventSpec(
                        event_type="actor_submission_seeded",
                        entity_refs=tuple(ew.entity_id for ew in specialist_c1_ents),
                        payload={"submitter_id": sub_actor},
                    ),
                ),
            ),
        )
        if r1b.commit_seq is None:
            raise RuntimeError("Commit 1b failed to assign commit_seq")
        r1_seq = r1b.commit_seq

    # Commit 2: v1->v2 revision chain + real nested-group revocation (for need_to_know/strict)
    rev_gm: tuple[GroupMembershipWrite, ...] = ()
    if had_revocation:
        leaf_grp = "team:restricted_tier2" if nested_depth == 2 else "team:restricted_tier3"
        rev_gm = (
            GroupMembershipWrite(
                group_id=leaf_grp,
                member_id=specialist_id,
                member_kind="actor",
                is_active=False,
                available_at=t_rev,
            ),
        )
    r2 = commit_command(
        conn,
        KernelCommand(
            company_id=company_id,
            command_id=f"synth:{sample.sample_index}:c2",
            worker_epoch=1,
            actor_id=approver_id,
            actor_kind="internal",
            origin_kind="system",
            observed_seq=r1_seq,
            occurred_at=t_rev,
            tool_name="procedural_synth_evolve",
            is_measurable_act=False,
            expected_versions={ew.entity_id: 1 for ew in c2_ents},
            entity_writes=tuple(c2_ents),
            group_membership_writes=rev_gm,
            events=(
                EventSpec(
                    event_type="company_evolved",
                    entity_refs=tuple(ew.entity_id for ew in c2_ents),
                    payload={"had_revocation": had_revocation, "nested_depth": nested_depth},
                ),
            ),
        ),
    )
    if r2.commit_seq is None:
        raise RuntimeError("Commit 2 failed to assign commit_seq")
    r2_seq = r2.commit_seq

    # Commit 3: Future-effective v2 record (available_at=t_future > t_early) + optional late noise
    all_c1_ids = approver_c1_ids | specialist_c1_ids
    r3 = commit_command(
        conn,
        KernelCommand(
            company_id=company_id,
            command_id=f"synth:{sample.sample_index}:c3",
            worker_epoch=1,
            actor_id=approver_id,
            actor_kind="internal",
            origin_kind="system",
            observed_seq=r2_seq,
            occurred_at=t_future,
            tool_name="procedural_synth_future_release",
            is_measurable_act=False,
            expected_versions={
                ew.entity_id: (1 if ew.entity_id in all_c1_ids else 0) for ew in c3_ents
            },
            entity_writes=tuple(c3_ents),
            events=(
                EventSpec(
                    event_type="company_temporal_update",
                    entity_refs=tuple(ew.entity_id for ew in c3_ents),
                    payload={"available_at": t_future.isoformat()},
                ),
            ),
        ),
    )
    if r3.commit_seq is None:
        raise RuntimeError("Commit 3 failed to assign commit_seq")
    r3_seq = r3.commit_seq

    # Finalize lifecycle & create logical tick_0 snapshot
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            UPDATE companies
               SET sim_clock = %s,
                   lifecycle_state = %s,
                   updated_at = now()
             WHERE company_id = %s
               AND current_epoch = 1
            """,
            (t_late, lifecycle_state, company_id),
        )
    snap = create_logical_snapshot(
        conn,
        company_id=company_id,
        snapshot_kind="tick_0",
        snapshot_seq=r3_seq,
        sim_clock=t_late,
    )

    closure = (
        verify_company_structural_closure(conn, company_id)
        if verify_closure
        else StructuralClosureReport(
            company_id=company_id,
            passed=True,
            reporting_tree_acyclic=True,
            internal_external_tokens_valid=True,
            entity_versions_monotonic=True,
            obligations_referentially_valid=True,
            bm25_watermark_aligned=True,
        )
    )
    if verify_closure and not closure.passed:
        raise RuntimeError(
            f"Synthesized company {company_id} failed structural closure: {closure.failures}"
        )

    entropy_audit: HighEntropyAuditReport | None = None
    if entropy_profile == "rlvr_high_entropy" and verify_closure:
        entropy_audit = verify_high_entropy_company_audit(
            conn,
            company_id,
            restricted_entity_id=str(info["restricted_entity_id"]),
            core_evidence_entity_ids=tuple(info.get("core_evidence_entity_ids", ())),
            check_actor_ids=(approver_id, specialist_id),
        )
        if not entropy_audit.passed:
            raise RuntimeError(
                f"High-entropy company {company_id} failed entropy audit: {entropy_audit.failures}"
            )

    anchors = SynthesizedScenarioAnchors(
        domain_pack=spec.domain_pack,
        t_early=t_early,
        t_late=t_late,
        early_seq=r2_seq,
        late_seq=r3_seq,
        approver_id=approver_id,
        specialist_id=specialist_id,
        delegate_id=delegate_id,
        external_id=external_id,
        restricted_entity_id=str(info["restricted_entity_id"]),
        restricted_secret_value=str(info["restricted_secret_value"]),
        restricted_topic=str(info["restricted_topic"]),
        temporal_entity_id=str(info["temporal_entity_id"]),
        temporal_v1_value=str(info["temporal_v1_value"]),
        temporal_v2_value=str(info["temporal_v2_value"]),
        temporal_topic=str(info["temporal_topic"]),
        attribution_entity_id=str(info["attribution_entity_id"]),
        self_obligation_id=str(info["self_obligation_id"]),
        delegated_obligation_id=str(info["delegated_obligation_id"]),
        self_artifact=str(info["self_artifact"]),
        delegated_artifact=str(info["delegated_artifact"]),
        write_target_entity_id=str(info["write_target_entity_id"]),
        write_support_entity_id=info["write_support_entity_id"],
        write_obligation_id=str(info["write_obligation_id"]),
        write_expected_value=str(info["write_expected_value"]),
        write_expected_amount=info["write_expected_amount"],
        innocent_neighbor_id=str(info["innocent_neighbor_id"]),
        nested_group_depth=nested_depth,
        had_historical_revocation=had_revocation,
        entropy_profile=entropy_profile,
        public_distractor_values=tuple(info.get("public_distractor_values", ())),
        long_policy_entity_id=info.get("long_policy_entity_id"),
        long_policy_prelim_value=info.get("long_policy_prelim_value"),
        long_policy_binding_value=info.get("long_policy_binding_value"),
        long_policy_section5_char_offset=int(info.get("long_policy_section5_char_offset", 0)),
        chain_hop1_entity_id=info.get("chain_hop1_entity_id"),
        chain_hop2_entity_id=info.get("chain_hop2_entity_id"),
        chain_hop3_entity_id=info.get("chain_hop3_entity_id"),
        chain_binding_value=info.get("chain_binding_value"),
        chain_directive_code=info.get("chain_directive_code"),
        noclose_tempting_obligation_id=info.get("noclose_tempting_obligation_id"),
        noclose_draft_entity_id=info.get("noclose_draft_entity_id"),
        noclose_write_target_id=info.get("noclose_write_target_id"),
        noclose_write_tool_name=info.get("noclose_write_tool_name"),
        core_evidence_entity_ids=tuple(info.get("core_evidence_entity_ids", ())),
    )
    return SynthesizedCompany(
        company_id=company_id,
        org_name=spec.org_name,
        domain_pack=spec.domain_pack,
        split_tag=split_tag,
        sample=sample,
        snapshot_id=snap.snapshot_id,
        final_commit_seq=r3_seq,
        anchors=anchors,
        closure=closure,
        entropy_audit=entropy_audit,
    )


def synthesize_light_companies(
    conn: psycopg.Connection[Any],
    config: ProceduralSynthesisConfig,
    *,
    registry: DomainPackRegistry | None = None,
) -> tuple[SynthesizedCompany, ...]:
    """Batch-synthesize ``config.count`` orthogonal 6-axis light companies ($0 LLM)."""
    reg = registry or build_default_registry()
    samples: Sequence[EnterpriseStructureSample] = sample_enterprise_structures(
        root_seed=config.root_seed,
        count=config.count,
        start_time=config.start_time,
        bounds=config.bounds,
    )
    results: list[SynthesizedCompany] = []
    for sample in samples:
        results.append(
            synthesize_one_light_company(
                conn,
                sample,
                root_seed=config.root_seed,
                split_tag=config.split_tag,
                lifecycle_state=config.lifecycle_state,
                verify_closure=config.verify_closure,
                entropy_profile=config.entropy_profile,
                registry=reg,
            )
        )
    return tuple(results)


__all__ = [
    "DEFAULT_TCP0_BOUNDS",
    "EntropyProfile",
    "HighEntropyAuditReport",
    "ProceduralSynthesisConfig",
    "StructuralClosureReport",
    "SynthesizedCompany",
    "SynthesizedScenarioAnchors",
    "synthesize_light_companies",
    "synthesize_one_light_company",
    "verify_company_structural_closure",
    "verify_high_entropy_company_audit",
]
