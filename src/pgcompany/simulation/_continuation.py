"""Zero-copy terminal continuation ``continue_company()`` (TC-15 / Plan 12 §2).

Reuses ``TC-17`` ``fork_company()`` inside a single ``REPEATABLE READ`` transaction so parent
companies remain permanently immutable (0 B CAS disk copy) and any continuation validation or
reporting-cycle failure rolls back with zero orphaned child companies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    ArrivalFlowSpec,
    BootstrapValidationError,
    BootstrapValidationErrorItem,
    ContinuationResult,
    ContinuationSpec,
    GroupBootstrapSpec,
    RoutineBootstrapSpec,
    RoutineCadenceSpec,
    SeedEntitySpec,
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
from pgcompany.contracts.simulation import ClockRegressionError
from pgcompany.kernel.acl import (
    INTERNAL_TOKEN_ID,
    ensure_acl_token,
    register_actor_acl,
    register_group_acl,
)
from pgcompany.kernel.commit import commit_command
from pgcompany.simulation._bootstrap_validate import render_actor_role_brief
from pgcompany.simulation._continuation_validate import validate_continuation_delta
from pgcompany.simulation.arrivals import schedule_arrival_flows
from pgcompany.simulation.local_clock import ActorLocalClock, validate_timezone_name
from pgcompany.simulation.work_supply import schedule_routine_triggers
from pgcompany.store import bootstrap_repo
from pgcompany.store.snapshot_fork import (
    CompanyNotFoundError,
    create_logical_snapshot,
    fork_company,
)


def serialize_actor_schedule_and_profile(
    actor: ActorBootstrapSpec,
    *,
    org_holidays: Sequence[date],
    prompt_override_dir: str | Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    role_brief, role_prompt_sha = render_actor_role_brief(actor, override_dir=prompt_override_dir)
    ws_dict: dict[str, Any] = actor.work_schedule.model_dump(mode="json")
    ws_dict["org_holidays"] = [d.isoformat() for d in org_holidays]

    profile: dict[str, Any] = dict(actor.extra_profile)
    if actor.department:
        profile["department"] = actor.department
    if actor.capabilities:
        profile["capabilities"] = list(actor.capabilities)
    profile["role_brief"] = role_brief
    profile["role_prompt_sha256"] = role_prompt_sha
    profile["work_conventions"] = actor.work_conventions.model_dump(mode="json")
    profile["work_schedule"] = ws_dict
    return ws_dict, profile


def resolve_seed_acl_tokens(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    se: SeedEntitySpec,
    group_tokens: Mapping[str, int | None],
) -> tuple[int, ...]:
    tokens: set[int] = set()
    author_tok = ensure_acl_token(
        cur,
        company_id=company_id,
        token_kind="principal",  # noqa: S106
        token_key=se.author_actor_id,
    )
    tokens.add(author_tok)
    if se.visibility == "internal":
        tokens.add(INTERNAL_TOKEN_ID)
    for aid in se.shared_with_actor_ids:
        tokens.add(
            ensure_acl_token(
                cur,
                company_id=company_id,
                token_kind="principal",  # noqa: S106
                token_key=aid,
            )
        )
    for gid in se.shared_with_group_ids:
        gtok = group_tokens.get(gid)
        if gtok is not None:
            tokens.add(gtok)
    if se.parent_entity_id is not None and se.parent_entity_id in group_tokens:
        ptok = group_tokens[se.parent_entity_id]
        if ptok is not None:
            tokens.add(ptok)
    return tuple(sorted(tokens))


def insert_actors_and_groups(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actors: Sequence[ActorBootstrapSpec],
    groups: Sequence[GroupBootstrapSpec],
    org_holidays: Sequence[date],
    policy_seq: int,
    prompt_override_dir: str | Path | None,
) -> dict[str, int | None]:
    for actor in actors:
        ws_dict, profile = serialize_actor_schedule_and_profile(
            actor, org_holidays=org_holidays, prompt_override_dir=prompt_override_dir
        )
        bootstrap_repo.upsert_actor_row(
            cur,
            company_id=company_id,
            actor_id=actor.actor_id,
            actor_kind=actor.actor_kind,
            display_name=actor.display_name,
            role_title=actor.role_title,
            timezone=actor.work_schedule.timezone,
            work_schedule_json=ws_dict,
            profile_json=profile,
            is_active=True,
        )
        register_actor_acl(
            cur,
            company_id=company_id,
            actor_id=actor.actor_id,
            actor_kind=actor.actor_kind,
            policy_seq=policy_seq,
        )

    group_tokens: dict[str, int | None] = {}
    for grp in groups:
        gtok = register_group_acl(
            cur,
            company_id=company_id,
            group_id=grp.group_id,
            group_kind=grp.group_kind,
            display_name=grp.display_name,
        )
        group_tokens[grp.group_id] = gtok
    return group_tokens


def continue_company(
    conn: psycopg.Connection[Any],
    *,
    parent_company_id: UUID,
    continuation_spec: ContinuationSpec,
    from_snapshot_seq: int | None = None,
    snapshot_id: UUID | None = None,
    child_company_id: UUID | None = None,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    prompt_override_dir: str | Path | None = None,
) -> ContinuationResult:
    """Create a deterministic terminal continuation child company via zero-copy ``fork_company()``.

    Strictly enforces:
    - Parent company remains 100% immutable (``0 B`` CAS disk copy);
    - ``continuation_spec.start_time >= parent_as_of`` (blocks clock regression);
    - All unresolved parent ``open`` / ``waiting`` ``obligations`` carry over honestly;
    - Optional ``ContinuationDelta`` applies bitemporal org transitions, new quarterly
      outcomes/routines/arrivals, and charter upgrade atomically before freezing ``tick-0``.
    """
    new_start = continuation_spec.start_time.astimezone(UTC)
    new_horizon = continuation_spec.horizon_end.astimezone(UTC)

    for na in continuation_spec.delta.new_actors:
        validate_timezone_name(na.work_schedule.timezone)

    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            parent_meta = bootstrap_repo.fetch_company_config_and_clock(
                cur, company_id=parent_company_id
            )
            if parent_meta is None:
                raise CompanyNotFoundError(f"Parent company {parent_company_id} does not exist")
            parent_clock, _p_horizon, parent_seq, _p_state, parent_cfg = parent_meta
            target_seq = parent_seq if from_snapshot_seq is None else from_snapshot_seq

            parent_as_of = parent_clock
            if snapshot_id is not None:
                cur.execute(
                    "SELECT snapshot_seq, sim_clock FROM company_snapshots WHERE snapshot_id = %s",
                    (snapshot_id,),
                )
                srow = cur.fetchone()
                if srow is not None:
                    target_seq = int(srow[0])
                    parent_as_of = srow[1]
            elif from_snapshot_seq is not None and from_snapshot_seq < parent_seq:
                parent_as_of = bootstrap_repo.fetch_snapshot_as_of_clock(
                    cur,
                    company_id=parent_company_id,
                    snapshot_seq=from_snapshot_seq,
                    fallback_clock=parent_clock,
                )

            if new_start < parent_as_of.astimezone(UTC):
                raise ClockRegressionError(
                    f"Cannot continue company {parent_company_id} at {new_start.isoformat()} "
                    f"before parent snapshot clock {parent_as_of.astimezone(UTC).isoformat()}"
                )

        parent_gen = int(parent_cfg.get("continuation_generation", 0))
        child_gen = parent_gen + 1
        eff_seed = (
            continuation_spec.root_seed
            or f"{parent_cfg.get('work_supply', {}).get('root_seed', 'pgc')}:gen{child_gen}"
        )

        fork_res = fork_company(
            conn,
            parent_company_id=parent_company_id,
            fork_snapshot_seq=target_seq if snapshot_id is None else None,
            snapshot_id=snapshot_id,
            child_company_id=child_company_id,
            org_name=continuation_spec.new_org_name,
            lifecycle_state="running",
            sim_clock=new_start,
            record_pre_fork_snapshot=False,
        )
        cid = fork_res.child_company_id
        delta = continuation_spec.delta

        parent_ws = (
            parent_cfg.get("work_supply", {})
            if isinstance(parent_cfg.get("work_supply"), dict)
            else {}
        )
        merged_holidays: list[date] = list(continuation_spec.org_holidays)
        if not merged_holidays and isinstance(parent_ws.get("org_holidays"), list):
            merged_holidays = [date.fromisoformat(str(d)) for d in parent_ws["org_holidays"]]

        merged_flows_by_id: dict[str, ArrivalFlowSpec] = {}
        if continuation_spec.inherit_parent_arrival_flows and isinstance(
            parent_ws.get("arrival_flows"), list
        ):
            for raw_flow in parent_ws["arrival_flows"]:
                parsed = ArrivalFlowSpec.model_validate(raw_flow)
                merged_flows_by_id[parsed.flow_id] = parsed
        for nf in delta.new_arrival_flows:
            merged_flows_by_id[nf.flow_id] = nf
        effective_arrival_flows = tuple(merged_flows_by_id.values())

        child_cfg = dict(parent_cfg)
        child_cfg["continuation_generation"] = child_gen
        child_cfg["continued_from_snapshot_seq"] = fork_res.fork_snapshot_seq
        child_cfg["work_supply"] = {
            "root_seed": eff_seed,
            "series_origin": new_start.isoformat(),
            "org_holidays": [d.isoformat() for d in merged_holidays],
            "arrival_flows": [f.model_dump(mode="json") for f in effective_arrival_flows],
        }

        with conn.cursor() as cur:
            bootstrap_repo.update_company_horizon_and_config(
                cur,
                company_id=cid,
                sim_clock=new_start,
                horizon_end=new_horizon,
                config_json=child_cfg,
            )
            bootstrap_repo.clear_stale_continuation_queue_and_reservations(
                cur, company_id=cid, new_start_time=new_start
            )
            carried_obs = bootstrap_repo.list_obligations_by_kind(
                cur, company_id=cid, states=("open", "waiting")
            )
            carried_ids = tuple(ob.obligation_id for ob in carried_obs)

            # Fail-closed validation of EVERY ContinuationDelta field BEFORE mutating actors/groups
            cur.execute(
                "SELECT actor_id, actor_kind, is_active FROM actors WHERE company_id = %s",
                (cid,),
            )
            existing_actors: dict[str, tuple[str, bool]] = {
                str(r[0]): (str(r[1]), bool(r[2])) for r in cur.fetchall()
            }
            cur.execute("SELECT group_id FROM org_groups WHERE company_id = %s", (cid,))
            existing_group_ids = {str(r[0]) for r in cur.fetchall()}
            cur.execute(
                "SELECT DISTINCT entity_id FROM entity_versions "
                "WHERE company_id = %s AND superseded_seq IS NULL AND is_deleted = FALSE",
                (cid,),
            )
            existing_entity_ids = {str(r[0]) for r in cur.fetchall()}
            cur.execute("SELECT obligation_id FROM obligations WHERE company_id = %s", (cid,))
            existing_obligation_ids = {str(r[0]) for r in cur.fetchall()}
            active_reporting_map = bootstrap_repo.fetch_active_reporting_map(cur, company_id=cid)

            delta_errors = validate_continuation_delta(
                delta,
                existing_actors=existing_actors,
                existing_group_ids=existing_group_ids,
                existing_entity_ids=existing_entity_ids,
                existing_obligation_ids=existing_obligation_ids,
                active_reporting_map=active_reporting_map,
                effective_arrival_flows=effective_arrival_flows,
            )
            if delta_errors:
                raise BootstrapValidationError(delta_errors)

            new_group_tokens = insert_actors_and_groups(
                cur,
                company_id=cid,
                actors=delta.new_actors,
                groups=delta.new_groups,
                org_holidays=merged_holidays,
                policy_seq=fork_res.fork_snapshot_seq,
                prompt_override_dir=prompt_override_dir,
            )
            cur.execute(
                "SELECT group_id, acl_token_id FROM org_groups WHERE company_id = %s", (cid,)
            )
            all_group_tokens: dict[str, int | None] = {
                str(r[0]): (int(r[1]) if r[1] is not None else None) for r in cur.fetchall()
            }
            all_group_tokens.update(new_group_tokens)

            entity_writes: list[EntityWrite] = []
            expected_vers: dict[str, int] = {}
            edge_writes: list[EdgeWrite] = []
            gm_writes: list[GroupMembershipWrite] = []
            ob_writes: list[ObligationWrite] = []
            added_ob_ids: list[str] = []
            revoked_actor_ids = tuple(dep.actor_id for dep in delta.departures)

            if delta.new_charter is not None:
                c_eid = delta.new_charter.entity_id
                expected_vers[c_eid] = bootstrap_repo.fetch_latest_entity_version(
                    cur, company_id=cid, entity_id=c_eid
                )
                entity_writes.append(
                    EntityWrite(
                        entity_id=c_eid,
                        entity_type="charter",
                        title=delta.new_charter.title,
                        body_text=delta.new_charter.body_text,
                        acl_tokens=(INTERNAL_TOKEN_ID,),
                        available_at=new_start,
                        metadata={"approval_rules": list(delta.new_charter.approval_rules)},
                    )
                )

            for se in delta.new_seed_entities:
                expected_vers[se.entity_id] = bootstrap_repo.fetch_latest_entity_version(
                    cur, company_id=cid, entity_id=se.entity_id
                )
                entity_writes.append(
                    EntityWrite(
                        entity_id=se.entity_id,
                        entity_type=se.entity_type,
                        parent_entity_id=se.parent_entity_id,
                        title=se.title,
                        body_text=se.body_text,
                        acl_tokens=resolve_seed_acl_tokens(
                            cur, company_id=cid, se=se, group_tokens=all_group_tokens
                        ),
                        available_at=se.available_at or new_start,
                        metadata=dict(se.metadata),
                    )
                )

            for na in delta.new_actors:
                if na.reports_to is not None:
                    edge_writes.append(
                        EdgeWrite(
                            src_entity_id=na.actor_id,
                            edge_kind="reports_to",
                            dst_entity_id=na.reports_to,
                            available_at=new_start,
                            is_active=True,
                        )
                    )
            for grp in delta.new_groups:
                for aid in grp.member_actor_ids:
                    gm_writes.append(
                        GroupMembershipWrite(
                            group_id=grp.group_id,
                            member_id=aid,
                            member_kind="actor",
                            is_active=True,
                            available_at=new_start,
                        )
                    )
                for sub_gid in grp.member_group_ids:
                    gm_writes.append(
                        GroupMembershipWrite(
                            group_id=grp.group_id,
                            member_id=sub_gid,
                            member_kind="group",
                            is_active=True,
                            available_at=new_start,
                        )
                    )

            for tr in delta.transfers:
                if tr.new_role_title is not None:
                    bootstrap_repo.update_actor_role_title(
                        cur, company_id=cid, actor_id=tr.actor_id, role_title=tr.new_role_title
                    )
                if tr.new_reports_to is not None:
                    edge_writes.append(
                        EdgeWrite(
                            src_entity_id=tr.actor_id,
                            edge_kind="reports_to",
                            dst_entity_id=tr.new_reports_to,
                            available_at=new_start,
                            is_active=True,
                            supersede_by_src_kind=True,
                        )
                    )
                for gid in tr.add_group_ids:
                    gm_writes.append(
                        GroupMembershipWrite(
                            group_id=gid,
                            member_id=tr.actor_id,
                            member_kind="actor",
                            is_active=True,
                            available_at=new_start,
                        )
                    )
                for gid in tr.remove_group_ids:
                    gm_writes.append(
                        GroupMembershipWrite(
                            group_id=gid,
                            member_id=tr.actor_id,
                            member_kind="actor",
                            is_active=False,
                            available_at=new_start,
                        )
                    )

            for dep in delta.departures:
                for gid in bootstrap_repo.fetch_actor_active_group_ids(
                    cur, company_id=cid, actor_id=dep.actor_id
                ):
                    gm_writes.append(
                        GroupMembershipWrite(
                            group_id=gid,
                            member_id=dep.actor_id,
                            member_kind="actor",
                            is_active=False,
                            available_at=new_start,
                        )
                    )
                old_mgr = active_reporting_map.get(dep.actor_id)
                if old_mgr is not None:
                    edge_writes.append(
                        EdgeWrite(
                            src_entity_id=dep.actor_id,
                            edge_kind="reports_to",
                            dst_entity_id=old_mgr,
                            available_at=new_start,
                            is_active=False,
                            supersede_by_src_kind=True,
                        )
                    )
                if dep.reassign_open_obligations_to is not None:
                    for ob in carried_obs:
                        if ob.owner_id == dep.actor_id:
                            ob_writes.append(
                                ObligationWrite(
                                    obligation_id=ob.obligation_id,
                                    owner_id=dep.reassign_open_obligations_to,
                                    requester_id=ob.requester_id,
                                    source_entity_id=ob.source_entity_id,
                                    obligation_kind=ob.obligation_kind,
                                    state="open" if ob.state == "open" else "waiting",
                                    due_at=ob.due_at,
                                    required_artifact=ob.required_artifact,
                                    cadence=ob.cadence or None,
                                )
                            )

            actor_scheds = bootstrap_repo.fetch_actor_work_schedules(
                cur, company_id=cid, only_active=True
            )
            departed_set = set(revoked_actor_ids)
            actor_clocks = {
                aid: ActorLocalClock.from_work_schedule_json(
                    ws_json, default_timezone=tz_name, org_holidays=merged_holidays
                )
                for aid, (tz_name, ws_json) in actor_scheds.items()
                if aid not in departed_set
            }

            for oc in delta.new_outcomes:
                added_ob_ids.append(oc.obligation_id)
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
                    )
                )
            for rt in delta.new_routines:
                added_ob_ids.append(rt.obligation_id)
                clk = actor_clocks.get(rt.owner_id)
                occs = (
                    clk.iter_routine_occurrences(
                        rt.cadence, new_start, new_horizon, series_origin=new_start
                    )
                    if clk is not None
                    else ()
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
                            "estimated_effort_minutes_per_cycle": (
                                rt.estimated_effort_minutes_per_cycle
                            ),
                            "cycles_triggered": 0,
                            "cycles_completed": 0,
                        },
                    )
                )

        tick0_seq = fork_res.fork_snapshot_seq
        if entity_writes or edge_writes or gm_writes or ob_writes or revoked_actor_ids:
            delta_cmd = KernelCommand(
                company_id=cid,
                command_id=f"continue:delta:{cid}:gen{child_gen}",
                worker_epoch=1,
                actor_id="system",
                actor_kind="system",
                origin_kind="seed",
                observed_seq=fork_res.fork_snapshot_seq,
                occurred_at=new_start,
                tool_name="continue_company",
                expected_versions=expected_vers,
                entity_writes=tuple(entity_writes),
                edge_writes=tuple(edge_writes),
                obligation_writes=tuple(ob_writes),
                group_membership_writes=tuple(gm_writes),
                revoked_actor_ids=revoked_actor_ids,
                events=(
                    EventSpec(
                        event_type="company_continued",
                        entity_refs=tuple(expected_vers.keys()),
                        payload={
                            "parent_company_id": str(parent_company_id),
                            "from_snapshot_seq": fork_res.fork_snapshot_seq,
                            "continuation_generation": child_gen,
                        },
                    ),
                ),
                is_measurable_act=False,
            )
            delta_receipt = commit_command(
                conn,
                delta_cmd,
                memory_revocation_mode=memory_revocation_mode,
            )
            if delta_receipt.commit_seq is not None:
                tick0_seq = delta_receipt.commit_seq

        with conn.cursor() as cur:
            sql_cycle = bootstrap_repo.detect_reporting_cycle_sql(cur, company_id=cid)
            if sql_cycle is not None:
                raise BootstrapValidationError(
                    (
                        BootstrapValidationErrorItem(
                            field_path="delta.transfers",
                            error_code="REPORTING_CYCLE",
                            message=(
                                "Continuation created reporting cycle: " + " -> ".join(sql_cycle)
                            ),
                        ),
                    )
                )

            db_routines = bootstrap_repo.list_obligations_by_kind(
                cur, company_id=cid, kinds=("routine",), states=("open", "waiting")
            )
            all_routines: list[RoutineBootstrapSpec] = []
            for entry in db_routines:
                cad_raw = entry.cadence.get("spec") if isinstance(entry.cadence, dict) else None
                cad_spec = (
                    RoutineCadenceSpec.model_validate(cad_raw)
                    if isinstance(cad_raw, dict)
                    else RoutineCadenceSpec()
                )
                all_routines.append(
                    RoutineBootstrapSpec(
                        obligation_id=entry.obligation_id,
                        owner_id=entry.owner_id,
                        requester_id=entry.requester_id,
                        source_entity_id=entry.source_entity_id,
                        required_artifact=entry.required_artifact or entry.obligation_id,
                        cadence=cad_spec,
                    )
                )

            sched_routines = schedule_routine_triggers(
                cur,
                company_id=cid,
                worker_epoch=1,
                routines=all_routines,
                actor_clocks=actor_clocks,
                window_start=new_start,
                window_end=new_horizon,
                series_origin=new_start,
            )
            sched_arrivals = schedule_arrival_flows(
                cur,
                company_id=cid,
                worker_epoch=1,
                flows=effective_arrival_flows,
                root_seed=eff_seed,
                series_origin=new_start,
                window_start=new_start,
                window_end=new_horizon,
            )

        tick0_snap = create_logical_snapshot(
            conn,
            company_id=cid,
            snapshot_kind="tick_0",
            snapshot_seq=tick0_seq,
            sim_clock=new_start,
        )

    return ContinuationResult(
        child_company_id=cid,
        parent_company_id=parent_company_id,
        from_snapshot_seq=fork_res.fork_snapshot_seq,
        continuation_generation=child_gen,
        start_time=new_start,
        horizon_end=new_horizon,
        carried_open_obligation_ids=carried_ids,
        added_obligation_ids=tuple(added_ob_ids),
        scheduled_routine_events=len(sched_routines),
        scheduled_arrival_events=len(sched_arrivals),
        shared_blob_count=fork_res.shared_blob_count,
        shared_blob_bytes=fork_res.shared_blob_bytes,
        tick0_snapshot_id=tick0_snap.snapshot_id,
        tick0_commit_seq=tick0_seq,
    )
