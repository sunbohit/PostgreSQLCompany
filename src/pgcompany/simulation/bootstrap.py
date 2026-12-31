"""Five-step deterministic company Bootstrap & zero-copy Terminal Continuation (TC-15).

Core guarantees (Chapter 07 + Plan 12 §2):
1. **100% Deterministic, Zero-LLM Engine**: consumes strict versioned ``CompanyBootstrapSpec``
   (``extra="forbid"``); any validation error fails BEFORE opening a write transaction (0 rows
   left in PG) and returns machine-readable ``BootstrapValidationErrorItem`` entries.
2. **Five Atomic Stages**:
   - Step 1: Boundary & strict spec validation (headcount separation, no dangling refs, acyclic
     reporting tree, valid timezones, registered DomainPack).
   - Step 2: Org skeleton (``companies``, ``actors`` with local work schedules & structured role
     briefs, ``org_groups``, ``INT4`` ACL tokens, bitemporal ``entity_edges(reports_to)`` &
     ``group_memberships`` — NEVER an overwrite column on ``actors``!) verified via PG
     ``WITH RECURSIVE`` cycle query.
   - Step 3: Five-layer work supply (Charter, Roles, Outcomes, Routines, Arrivals) + pre-launch
     capacity load arithmetic + future queue triggers strictly in ``[start_time, horizon_end]``.
   - Step 4: Open seed materials committed with ``origin_kind='seed', is_measurable_act=False``
     (never faking actor runtime actions).
   - Step 5: Transition to active lifecycle state and freeze ``tick-0`` logical snapshot.
3. **Terminal Continuation (``continue_company``)**:
   - Reuses ``TC-17`` zero-copy ``fork_company()`` (``0 B`` CAS disk copy, parent permanently
     immutable); enforces ``start_time >= parent_as_of`` (no clock regression); honestly carries
     over all unresolved ``open``/``waiting`` ``obligations`` (no erasing overdue debt); applies
     optional atomic ``ContinuationDelta`` (new charter/outcomes/routines/hires/bitemporal
     transfers/departures with revocation) and freezes new ``tick-0`` snapshot.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import UTC
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.bootstrap import (
    BootstrapResult,
    BootstrapValidationError,
    BootstrapValidationErrorItem,
    CompanyBootstrapSpec,
)
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    ObligationWrite,
)
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.verification import SplitTag
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, INTERNAL_TOKEN_KEY, ensure_acl_token
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.simulation._bootstrap_validate import validate_bootstrap_spec
from pgcompany.simulation._continuation import (
    continue_company,
    insert_actors_and_groups,
    resolve_seed_acl_tokens,
)
from pgcompany.simulation.arrivals import schedule_arrival_flows
from pgcompany.simulation.local_clock import ActorLocalClock
from pgcompany.simulation.work_supply import (
    compute_company_capacity_report,
    schedule_routine_triggers,
)
from pgcompany.store import bootstrap_repo
from pgcompany.store.snapshot_fork import create_logical_snapshot, fork_company


def bootstrap_company(
    conn: psycopg.Connection[Any],
    raw_or_spec: CompanyBootstrapSpec | Mapping[str, Any],
    *,
    registry: DomainPackRegistry | None = None,
    company_id: UUID | None = None,
    initial_lifecycle_state: str = "running",
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    prompt_override_dir: str | Path | None = None,
    split_tag: SplitTag | None = None,
) -> BootstrapResult:
    """Execute the deterministic 5-step company initialization pipeline inside one atomic txn."""
    if split_tag is not None and split_tag not in ("train", "val", "eval_holdout"):
        raise ValueError(
            f"Unsupported split_tag={split_tag!r}; expected 'train', 'val', or 'eval_holdout'"
        )
    # Step 1: Boundary & strict fail-closed validation (ZERO DB writes if invalid!)
    val = validate_bootstrap_spec(raw_or_spec, registry=registry)
    if not val.is_valid or val.spec is None:
        raise BootstrapValidationError(val.errors)
    spec = val.spec

    cid = company_id or uuid.uuid4()
    capacity_report = compute_company_capacity_report(spec, company_id_for_rng=cid)
    t0 = spec.start_time.astimezone(UTC)
    horizon_end = spec.horizon_end.astimezone(UTC)

    persisted_cfg: dict[str, Any] = {
        "continuation_generation": 0,
        "structure_metadata": dict(spec.structure_metadata),
        "work_supply": {
            "root_seed": spec.root_seed,
            "series_origin": t0.isoformat(),
            "org_holidays": [d.isoformat() for d in spec.org_holidays],
            "arrival_flows": [f.model_dump(mode="json") for f in spec.arrival_flows],
        },
    }
    if split_tag is not None:
        persisted_cfg["split_tag"] = split_tag
        persisted_cfg["data_provenance"] = "synthetic_only"

    with conn.transaction():
        # Step 2: Org skeleton (companies, actors, groups, ACLs, bitemporal reports_to edges)
        with conn.cursor() as cur:
            bootstrap_repo.insert_company_row(
                cur,
                company_id=cid,
                org_name=spec.org_name,
                domain_pack=spec.domain_pack,
                domain_pack_ver=spec.domain_pack_ver,
                lifecycle_state="initializing",
                sim_clock=t0,
                horizon_end=horizon_end,
                schema_version=f"v{spec.schema_version}",
                policy_version=spec.policy_version,
                config_json=persisted_cfg,
            )
            ensure_acl_token(
                cur,
                company_id=cid,
                token_kind="internal",  # noqa: S106
                token_key=INTERNAL_TOKEN_KEY,
            )
            group_tokens = insert_actors_and_groups(
                cur,
                company_id=cid,
                actors=spec.actors,
                groups=spec.groups,
                org_holidays=spec.org_holidays,
                policy_seq=0,
                prompt_override_dir=prompt_override_dir,
            )

        gm_writes: list[GroupMembershipWrite] = []
        for grp in spec.groups:
            for aid in grp.member_actor_ids:
                gm_writes.append(
                    GroupMembershipWrite(
                        group_id=grp.group_id,
                        member_id=aid,
                        member_kind="actor",
                        is_active=True,
                        available_at=t0,
                    )
                )
            for sub_gid in grp.member_group_ids:
                gm_writes.append(
                    GroupMembershipWrite(
                        group_id=grp.group_id,
                        member_id=sub_gid,
                        member_kind="group",
                        is_active=True,
                        available_at=t0,
                    )
                )

        # Bitemporal reporting tree strictly in entity_edges(edge_kind='reports_to')!
        report_edges = tuple(
            EdgeWrite(
                src_entity_id=a.actor_id,
                edge_kind="reports_to",
                dst_entity_id=a.reports_to,
                available_at=t0,
                is_active=True,
            )
            for a in spec.actors
            if a.reports_to is not None
        )

        # Step 3 & Step 4: Charter + Seed materials + Outcomes + Routines (origin_kind='seed')
        with conn.cursor() as cur:
            charter_ew = EntityWrite(
                entity_id=spec.charter.entity_id,
                entity_type="charter",
                title=spec.charter.title,
                body_text=spec.charter.body_text,
                acl_tokens=(INTERNAL_TOKEN_ID,),
                available_at=t0,
                metadata={"approval_rules": list(spec.charter.approval_rules)},
            )
            seed_ews: list[EntityWrite] = [charter_ew]
            expected_vers: dict[str, int] = {spec.charter.entity_id: 0}
            for se in spec.seed_entities:
                acl_toks = resolve_seed_acl_tokens(
                    cur, company_id=cid, se=se, group_tokens=group_tokens
                )
                seed_ews.append(
                    EntityWrite(
                        entity_id=se.entity_id,
                        entity_type=se.entity_type,
                        parent_entity_id=se.parent_entity_id,
                        title=se.title,
                        body_text=se.body_text,
                        acl_tokens=acl_toks,
                        available_at=se.available_at or t0,
                        metadata=dict(se.metadata),
                    )
                )
                expected_vers[se.entity_id] = 0

        actor_clocks = {
            a.actor_id: ActorLocalClock.from_schedule(
                a.work_schedule, org_holidays=spec.org_holidays
            )
            for a in spec.actors
        }

        ob_writes: list[ObligationWrite] = []
        for oc in spec.outcomes:
            ob_writes.append(
                ObligationWrite(
                    obligation_id=oc.obligation_id,
                    owner_id=oc.owner_id,
                    requester_id=oc.requester_id,
                    source_entity_id=oc.source_entity_id,
                    obligation_kind=oc.obligation_kind,
                    state="open",
                    due_at=oc.due_at,
                    required_artifact=oc.required_artifact,
                    cadence=(
                        {"estimated_effort_minutes": oc.estimated_effort_minutes}
                        if oc.estimated_effort_minutes
                        else None
                    ),
                )
            )
        for rt in spec.routines:
            occs = actor_clocks[rt.owner_id].iter_routine_occurrences(
                rt.cadence, t0, horizon_end, series_origin=t0
            )
            ob_writes.append(
                ObligationWrite(
                    obligation_id=rt.obligation_id,
                    owner_id=rt.owner_id,
                    requester_id=rt.requester_id,
                    source_entity_id=rt.source_entity_id,
                    obligation_kind="routine",
                    state="open",
                    due_at=occs[0] if occs else None,
                    required_artifact=rt.required_artifact,
                    cadence={
                        "spec": rt.cadence.model_dump(mode="json"),
                        "estimated_effort_minutes_per_cycle": rt.estimated_effort_minutes_per_cycle,
                        "cycles_triggered": 0,
                        "cycles_completed": 0,
                    },
                )
            )

        seed_cmd = KernelCommand(
            company_id=cid,
            command_id=f"bootstrap:seed:{cid}",
            worker_epoch=1,
            actor_id="system",
            actor_kind="system",
            origin_kind="seed",
            observed_seq=0,
            occurred_at=t0,
            tool_name="bootstrap_company",
            expected_versions=expected_vers,
            entity_writes=tuple(seed_ews),
            edge_writes=report_edges,
            obligation_writes=tuple(ob_writes),
            group_membership_writes=tuple(gm_writes),
            events=(
                EventSpec(
                    event_type="company_bootstrapped",
                    entity_refs=tuple(expected_vers.keys()),
                    payload={
                        "org_name": spec.org_name,
                        "internal_actors": spec.expected_internal_headcount,
                        "external_actors": spec.expected_external_count,
                        "company_load_ratio": capacity_report.company_load_ratio,
                    },
                ),
            ),
            is_measurable_act=False,
        )
        seed_receipt = commit_command(
            conn,
            seed_cmd,
            allowed_lifecycle_states=("initializing",),
            memory_revocation_mode=memory_revocation_mode,
        )

        # Authoritative PostgreSQL WITH RECURSIVE reporting-tree acyclicity proof!
        with conn.cursor() as cur:
            sql_cycle = bootstrap_repo.detect_reporting_cycle_sql(cur, company_id=cid)
            if sql_cycle is not None:
                raise BootstrapValidationError(
                    (
                        BootstrapValidationErrorItem(
                            field_path="actors.reports_to",
                            error_code="REPORTING_CYCLE",
                            message=f"SQL WITH RECURSIVE detected cycle: {' -> '.join(sql_cycle)}",
                        ),
                    )
                )

            sched_routines = schedule_routine_triggers(
                cur,
                company_id=cid,
                worker_epoch=1,
                routines=spec.routines,
                actor_clocks=actor_clocks,
                window_start=t0,
                window_end=horizon_end,
                series_origin=t0,
            )
            sched_arrivals = schedule_arrival_flows(
                cur,
                company_id=cid,
                worker_epoch=1,
                flows=spec.arrival_flows,
                root_seed=spec.root_seed,
                series_origin=t0,
                window_start=t0,
                window_end=horizon_end,
            )

            # Step 5: Transition initializing -> running & freeze tick-0 logical snapshot
            bootstrap_repo.set_company_lifecycle_state(
                cur, company_id=cid, worker_epoch=1, new_state=initial_lifecycle_state
            )

        tick0_snap = create_logical_snapshot(
            conn,
            company_id=cid,
            snapshot_kind="tick_0",
            snapshot_seq=seed_receipt.commit_seq,
            sim_clock=t0,
        )

    return BootstrapResult(
        company_id=cid,
        org_name=spec.org_name,
        domain_pack=spec.domain_pack,
        internal_actor_count=spec.expected_internal_headcount,
        external_actor_count=spec.expected_external_count,
        group_count=len(spec.groups),
        seed_entity_count=len(seed_ews),
        outcome_count=len(spec.outcomes),
        routine_count=len(spec.routines),
        scheduled_routine_events=len(sched_routines),
        scheduled_arrival_events=len(sched_arrivals),
        tick0_snapshot_id=tick0_snap.snapshot_id,
        tick0_commit_seq=seed_receipt.commit_seq or 0,
        capacity_report=capacity_report,
    )


__all__ = [
    "bootstrap_company",
    "continue_company",
    "fork_company",
    "validate_bootstrap_spec",
]
