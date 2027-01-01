"""Endogenous 5-class ``phase=0`` Business Shock engine (TC-30).

Every shock executes strictly at ``phase=0`` (``PHASE_DELIVERY``) so actors waking at the
same timestamp's ``phase=1`` Decision Barrier immediately observe the mutated state, and
EVERY state change commits strictly through ``kernel.commit.commit_command()`` (leaving full
bitemporal ``events`` + ``command_receipts`` audit trails so historical ``fork_company()``
slices NEVER leak future shocks!).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal
from uuid import UUID

import psycopg

from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    ObligationWrite,
)
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.shocks import BusinessShockSchedule
from pgcompany.contracts.simulation import PHASE_DELIVERY, SimEvent
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.reservations import cancel_future_reservations
from pgcompany.simulation._shock_content_handlers import (
    SHOCK_KIND_DEPARTURE,
    SHOCK_KIND_EXTERNAL_REVERSAL,
    SHOCK_KIND_GROUP_REVOCATION,
    SHOCK_KIND_QUOTA_TIGHTENING,
    SHOCK_KIND_RICH_ARTIFACT,
    enqueue_active_wakeups,
    fetch_latest_entity_snapshot,
    handle_external_reversal,
    handle_quota_tightening,
    handle_rich_artifact,
)
from pgcompany.simulation.barrier import ConnFactory
from pgcompany.store import bootstrap_repo, sim_queue_repo

ShockPhaseHandler = Callable[
    [ConnFactory, SimEvent, int],
    int | None | Awaitable[int | None],
]


def _find_reporting_cycle_in_map(rep_map: Mapping[str, str]) -> list[str] | None:
    """Detect any cycle in a candidate ``actor_id -> manager_id`` map BEFORE writing to PG."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    for start in sorted(rep_map):
        if state.get(start, 0) != 0:
            continue
        path: list[str] = []
        path_idx: dict[str, int] = {}
        cur: str | None = start
        while cur is not None:
            st = state.get(cur, 0)
            if st == 1:
                return [*path[path_idx[cur] :], cur]
            if st == 2:
                break
            state[cur] = 1
            path_idx[cur] = len(path)
            path.append(cur)
            cur = rep_map.get(cur)
        for node in path:
            state[node] = 2
    return None


def _validate_active_internal_target(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    dep_actor_id: str,
    field_name: str,
) -> None:
    if actor_id == dep_actor_id:
        raise ValueError(f"{field_name} cannot equal departing actor {dep_actor_id!r}")
    cur.execute(
        "SELECT actor_kind, is_active FROM actors WHERE company_id = %s AND actor_id = %s",
        (company_id, actor_id),
    )
    row = cur.fetchone()
    if row is None:
        raise ValueError(f"{field_name}={actor_id!r} does not exist in company {company_id}")
    akind, active = str(row[0]), bool(row[1])
    if akind != "internal" or not active:
        raise ValueError(
            f"{field_name}={actor_id!r} must be an active internal actor "
            f"(got actor_kind={akind!r}, is_active={active})"
        )


def schedule_business_shocks(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    schedule: BusinessShockSchedule,
    allowed_lifecycle_states: Sequence[str] = sim_queue_repo.DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> tuple[SimEvent, ...]:
    """Idempotently enqueue all 5 endogenous business shock classes at ``phase=0``."""
    enqueued: list[SimEvent] = []
    with conn.transaction(), conn.cursor() as cur:
        for dep in schedule.departures:
            enqueued.append(
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=company_id,
                    worker_epoch=worker_epoch,
                    scheduled_time=dep.scheduled_time,
                    phase=PHASE_DELIVERY,
                    event_kind=SHOCK_KIND_DEPARTURE,
                    dedup_token=f"shock:depart:{dep.shock_id}",
                    payload={
                        "shock_id": dep.shock_id,
                        "actor_id": dep.actor_id,
                        "reassign_subordinates_to": dep.reassign_subordinates_to,
                        "reassign_open_obligations_to": dep.reassign_open_obligations_to,
                        "wake_actor_ids": list(dep.wake_actor_ids),
                        "summary": dep.summary or f"Departure handover for {dep.actor_id}",
                    },
                    allowed_states=allowed_lifecycle_states,
                )
            )
        for rev in schedule.group_revocations:
            enqueued.append(
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=company_id,
                    worker_epoch=worker_epoch,
                    scheduled_time=rev.scheduled_time,
                    phase=PHASE_DELIVERY,
                    event_kind=SHOCK_KIND_GROUP_REVOCATION,
                    dedup_token=f"shock:revoke:{rev.shock_id}",
                    payload={
                        "shock_id": rev.shock_id,
                        "group_id": rev.group_id,
                        "remove_actor_ids": list(rev.remove_actor_ids),
                        "tighten_entity_ids": list(rev.tighten_entity_ids),
                        "tighten_to_group_id": rev.tighten_to_group_id,
                        "wake_actor_ids": list(rev.wake_actor_ids),
                        "summary": rev.summary or f"ACL revocation on {rev.group_id}",
                    },
                    allowed_states=allowed_lifecycle_states,
                )
            )
        for ext in schedule.external_reversals:
            enqueued.append(
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=company_id,
                    worker_epoch=worker_epoch,
                    scheduled_time=ext.scheduled_time,
                    phase=PHASE_DELIVERY,
                    event_kind=SHOCK_KIND_EXTERNAL_REVERSAL,
                    dedup_token=f"shock:extrev:{ext.shock_id}",
                    payload={
                        "shock_id": ext.shock_id,
                        "external_actor_id": ext.external_actor_id,
                        "target_entity_id": ext.target_entity_id,
                        "entity_type": ext.entity_type,
                        "title": ext.title,
                        "revised_body_text": ext.revised_body_text,
                        "metadata_patch": dict(ext.metadata_patch),
                        "follow_up_delay_minutes": ext.follow_up_delay_minutes,
                        "recipient_actor_ids": list(ext.recipient_actor_ids),
                        "obligation_id": ext.obligation_id,
                        "obligation_due_offset_hours": ext.obligation_due_offset_hours,
                        "summary": ext.summary or f"External reversal on {ext.target_entity_id}",
                    },
                    allowed_states=allowed_lifecycle_states,
                )
            )
        for qt in schedule.quota_tightenings:
            enqueued.append(
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=company_id,
                    worker_epoch=worker_epoch,
                    scheduled_time=qt.scheduled_time,
                    phase=PHASE_DELIVERY,
                    event_kind=SHOCK_KIND_QUOTA_TIGHTENING,
                    dedup_token=f"shock:quota:{qt.shock_id}",
                    payload={
                        "shock_id": qt.shock_id,
                        "author_actor_id": qt.author_actor_id,
                        "target_entity_id": qt.target_entity_id,
                        "entity_type": qt.entity_type,
                        "title": qt.title,
                        "revised_body_text": qt.revised_body_text,
                        "metadata_patch": dict(qt.metadata_patch),
                        "wake_actor_ids": list(qt.wake_actor_ids),
                        "summary": qt.summary or f"Quota tightening on {qt.target_entity_id}",
                    },
                    allowed_states=allowed_lifecycle_states,
                )
            )
        for ra in schedule.rich_artifacts:
            enqueued.append(
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=company_id,
                    worker_epoch=worker_epoch,
                    scheduled_time=ra.scheduled_time,
                    phase=PHASE_DELIVERY,
                    event_kind=SHOCK_KIND_RICH_ARTIFACT,
                    dedup_token=f"shock:artifact:{ra.shock_id}",
                    payload={
                        "shock_id": ra.shock_id,
                        "author_actor_id": ra.author_actor_id,
                        "entity_id": ra.entity_id,
                        "entity_type": ra.entity_type,
                        "template_kind": ra.template_kind,
                        "title": ra.title,
                        "topic": ra.topic,
                        "visibility": ra.visibility,
                        "parent_entity_id": ra.parent_entity_id,
                        "shared_with_group_ids": list(ra.shared_with_group_ids),
                        "shared_with_actor_ids": list(ra.shared_with_actor_ids),
                        "extra_params": dict(ra.extra_params),
                        "create_obligation_id": ra.create_obligation_id,
                        "obligation_owner_id": ra.obligation_owner_id,
                        "obligation_due_offset_hours": ra.obligation_due_offset_hours,
                        "wake_actor_ids": list(ra.wake_actor_ids),
                        "summary": ra.summary or f"New rich artifact published: {ra.entity_id}",
                    },
                    allowed_states=allowed_lifecycle_states,
                )
            )
    return tuple(enqueued)


def _handle_actor_departure(
    conn_factory: ConnFactory,
    ev: SimEvent,
    worker_epoch: int,
    *,
    memory_revocation_mode: MemoryRevocationMode,
    allowed_states: Sequence[str],
) -> int | None:
    p = ev.payload
    shock_id = str(p["shock_id"])
    dep_actor_id = str(p["actor_id"])
    sub_target_req = p.get("reassign_subordinates_to")
    ob_target_req = p.get("reassign_open_obligations_to")
    wake_ids = [str(x) for x in p.get("wake_actor_ids", ())]
    summary = str(p.get("summary") or f"Departure handover for {dep_actor_id}")

    with conn_factory() as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s",
                (ev.company_id,),
            )
            crow = cur.fetchone()
            obs_seq = int(crow[0]) if crow is not None else 0
            cur.execute(
                "SELECT is_active FROM actors WHERE company_id = %s AND actor_id = %s",
                (ev.company_id, dep_actor_id),
            )
            arow = cur.fetchone()
            if arow is None or not bool(arow[0]):
                return None

            active_groups = bootstrap_repo.fetch_actor_active_group_ids(
                cur, company_id=ev.company_id, actor_id=dep_actor_id
            )
            rep_map = bootstrap_repo.fetch_active_reporting_map(cur, company_id=ev.company_id)
            old_mgr = rep_map.get(dep_actor_id)
            subordinates = sorted(src for src, dst in rep_map.items() if dst == dep_actor_id)
            open_obs = [
                ob
                for ob in bootstrap_repo.list_obligations_by_kind(
                    cur, company_id=ev.company_id, states=("open", "waiting")
                )
                if ob.owner_id == dep_actor_id and ob.obligation_kind != "routine"
            ]

            # P1-1: Fail-closed validation of explicit reassignment targets BEFORE any DB write!
            if isinstance(sub_target_req, str) and sub_target_req.strip():
                _validate_active_internal_target(
                    cur,
                    company_id=ev.company_id,
                    actor_id=sub_target_req.strip(),
                    dep_actor_id=dep_actor_id,
                    field_name="reassign_subordinates_to",
                )
                sub_target: str | None = sub_target_req.strip()
            else:
                sub_target = None
                if old_mgr is not None and old_mgr != dep_actor_id:
                    cur.execute(
                        "SELECT actor_kind, is_active FROM actors "
                        "WHERE company_id = %s AND actor_id = %s",
                        (ev.company_id, old_mgr),
                    )
                    mrow = cur.fetchone()
                    if mrow is not None and str(mrow[0]) == "internal" and bool(mrow[1]):
                        sub_target = old_mgr

            if subordinates and sub_target is None:
                cur.execute(
                    """
                    SELECT actor_id FROM actors
                     WHERE company_id = %s AND actor_kind = 'internal'
                       AND is_active = TRUE AND actor_id <> %s
                     ORDER BY actor_id ASC LIMIT 1
                    """,
                    (ev.company_id, dep_actor_id),
                )
                fallback = cur.fetchone()
                sub_target = str(fallback[0]) if fallback is not None else None
            if subordinates and (sub_target is None or sub_target == dep_actor_id):
                raise RuntimeError(
                    f"Cannot depart {dep_actor_id!r} with active subordinates {subordinates} "
                    "without an active internal replacement manager"
                )

            if isinstance(ob_target_req, str) and ob_target_req.strip():
                _validate_active_internal_target(
                    cur,
                    company_id=ev.company_id,
                    actor_id=ob_target_req.strip(),
                    dep_actor_id=dep_actor_id,
                    field_name="reassign_open_obligations_to",
                )
                ob_target: str | None = ob_target_req.strip()
            else:
                ob_target = sub_target

            if open_obs and (ob_target is None or ob_target == dep_actor_id):
                cur.execute(
                    """
                    SELECT actor_id FROM actors
                     WHERE company_id = %s AND actor_kind = 'internal'
                       AND is_active = TRUE AND actor_id <> %s
                     ORDER BY actor_id ASC LIMIT 1
                    """,
                    (ev.company_id, dep_actor_id),
                )
                fb_ob = cur.fetchone()
                ob_target = str(fb_ob[0]) if fb_ob is not None else None
            if open_obs and ob_target is None:
                raise RuntimeError(
                    f"Cannot depart {dep_actor_id!r} with open obligations without "
                    "an active internal successor"
                )

            # P0-2: Simulate post-departure reporting tree & check for cycles BEFORE commit_command!
            projected_rep = dict(rep_map)
            projected_rep.pop(dep_actor_id, None)
            if sub_target is not None:
                for sub_id in subordinates:
                    if sub_id == sub_target:
                        # Direct subordinate promoted to lead: re-parent to old_mgr (or root)
                        if old_mgr is not None and old_mgr != sub_target:
                            projected_rep[sub_id] = old_mgr
                        else:
                            projected_rep.pop(sub_id, None)
                    else:
                        projected_rep[sub_id] = sub_target
            pre_cycle = _find_reporting_cycle_in_map(projected_rep)
            if pre_cycle is not None:
                raise ValueError(
                    f"Actor departure shock {shock_id!r} rejected pre-commit: reassigning "
                    f"subordinates to {sub_target!r} would create reporting cycle: "
                    f"{' -> '.join(pre_cycle)}"
                )

            cur.execute(
                """
                SELECT reservation_id
                  FROM resource_reservations
                 WHERE company_id = %s
                   AND resource_id = %s
                   AND is_active = TRUE
                   AND upper(occupied_range) > %s
                """,
                (ev.company_id, dep_actor_id, ev.scheduled_time),
            )
            future_res_ids = [UUID(str(r[0])) for r in cur.fetchall()]

        gm_writes = [
            GroupMembershipWrite(
                group_id=gid,
                member_id=dep_actor_id,
                member_kind="actor",
                is_active=False,
                available_at=ev.scheduled_time,
            )
            for gid in active_groups
        ]
        edge_writes: list[EdgeWrite] = []
        if old_mgr is not None:
            edge_writes.append(
                EdgeWrite(
                    src_entity_id=dep_actor_id,
                    edge_kind="reports_to",
                    dst_entity_id=old_mgr,
                    available_at=ev.scheduled_time,
                    is_active=False,
                    supersede_by_src_kind=True,
                )
            )
        if sub_target is not None:
            for sub_id in subordinates:
                if sub_id == sub_target:
                    if old_mgr is not None and old_mgr != sub_target:
                        edge_writes.append(
                            EdgeWrite(
                                src_entity_id=sub_id,
                                edge_kind="reports_to",
                                dst_entity_id=old_mgr,
                                available_at=ev.scheduled_time,
                                is_active=True,
                                supersede_by_src_kind=True,
                            )
                        )
                    else:
                        edge_writes.append(
                            EdgeWrite(
                                src_entity_id=sub_id,
                                edge_kind="reports_to",
                                dst_entity_id=dep_actor_id,
                                available_at=ev.scheduled_time,
                                is_active=False,
                                supersede_by_src_kind=True,
                            )
                        )
                else:
                    edge_writes.append(
                        EdgeWrite(
                            src_entity_id=sub_id,
                            edge_kind="reports_to",
                            dst_entity_id=sub_target,
                            available_at=ev.scheduled_time,
                            is_active=True,
                            supersede_by_src_kind=True,
                        )
                    )
        ob_writes = (
            [
                ObligationWrite(
                    obligation_id=ob.obligation_id,
                    owner_id=ob_target,
                    requester_id=ob.requester_id,
                    source_entity_id=ob.source_entity_id,
                    obligation_kind=ob.obligation_kind,
                    state="open" if ob.state == "open" else "waiting",
                    due_at=ob.due_at,
                    required_artifact=ob.required_artifact,
                    cadence=ob.cadence or None,
                )
                for ob in open_obs
            ]
            if ob_target is not None
            else []
        )

        receipt = commit_command(
            conn,
            KernelCommand(
                company_id=ev.company_id,
                command_id=f"shock:depart:{shock_id}",
                worker_epoch=worker_epoch,
                actor_id="system",
                actor_kind="system",
                origin_kind="system",
                observed_seq=obs_seq,
                occurred_at=ev.scheduled_time,
                tool_name=SHOCK_KIND_DEPARTURE,
                expected_versions={},
                edge_writes=tuple(edge_writes),
                obligation_writes=tuple(ob_writes),
                group_membership_writes=tuple(gm_writes),
                revoked_actor_ids=(dep_actor_id,),
                events=(
                    EventSpec(
                        event_type="business_shock_actor_departure",
                        entity_refs=(dep_actor_id,),
                        payload={
                            "shock_id": shock_id,
                            "departed_actor_id": dep_actor_id,
                            "reassigned_subordinates_to": sub_target,
                            "reassigned_obligations_to": ob_target,
                            "reassigned_obligation_count": len(ob_writes),
                        },
                    ),
                ),
                is_measurable_act=False,
            ),
            allowed_lifecycle_states=allowed_states,
            memory_revocation_mode=memory_revocation_mode,
        )

        # Fail-closed acyclicity verification (S1 == 0 stop condition!)
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            cycle = bootstrap_repo.detect_reporting_cycle_sql(cur, company_id=ev.company_id)
            if cycle is not None:
                raise RuntimeError(
                    f"Actor departure shock {shock_id!r} created reporting cycle: {cycle}"
                )

        if future_res_ids:
            cancel_future_reservations(
                conn,
                company_id=ev.company_id,
                worker_epoch=worker_epoch,
                reservation_ids=future_res_ids,
                as_of=ev.scheduled_time,
                command_id=f"shock:depart:{shock_id}:cancel_res",
                allowed_lifecycle_states=allowed_states,
            )

        with conn.transaction(), conn.cursor() as cur:
            # P2-2: Mark departed actor's cancelled future routine/pending events as 'done' with
            # suppressed_by_departure=true so they NEVER pollute true 'missed' failure panels!
            cur.execute(
                """
                UPDATE sim_event_queue
                   SET status = 'done',
                       completed_commit_seq = COALESCE(completed_commit_seq, %s),
                       payload_json = COALESCE(payload_json, '{}'::jsonb)
                           || '{"suppressed_by_departure": true}'::jsonb
                 WHERE company_id = %s
                   AND actor_id = %s
                   AND status = 'pending'
                """,
                (receipt.commit_seq, ev.company_id, dep_actor_id),
            )
            all_wakes = [*wake_ids, *([ob_target] if ob_target else [])]
            enqueue_active_wakeups(
                cur,
                company_id=ev.company_id,
                worker_epoch=worker_epoch,
                scheduled_time=ev.scheduled_time,
                actor_ids=all_wakes,
                dedup_prefix=f"shock:depart:{shock_id}",
                event_kind="shock_handover_alert",
                summary=summary,
                extra_payload={"shock_id": shock_id, "departed_actor_id": dep_actor_id},
                allowed_states=allowed_states,
            )
        return receipt.commit_seq


def _handle_group_revocation(
    conn_factory: ConnFactory,
    ev: SimEvent,
    worker_epoch: int,
    *,
    memory_revocation_mode: MemoryRevocationMode,
    allowed_states: Sequence[str],
) -> int | None:
    p = ev.payload
    shock_id = str(p["shock_id"])
    group_id = str(p["group_id"])
    remove_ids = [str(x) for x in p.get("remove_actor_ids", ())]
    tighten_eids = [str(x) for x in p.get("tighten_entity_ids", ())]
    tighten_group = str(p.get("tighten_to_group_id") or group_id)
    wake_ids = [str(x) for x in p.get("wake_actor_ids", ())]
    summary = str(p.get("summary") or f"Access revocation on {group_id}")

    with conn_factory() as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s",
                (ev.company_id,),
            )
            crow = cur.fetchone()
            obs_seq = int(crow[0]) if crow is not None else 0
            cur.execute(
                "SELECT acl_token_id FROM org_groups WHERE company_id = %s AND group_id = %s",
                (ev.company_id, tighten_group),
            )
            grow = cur.fetchone()
            tighten_tok = int(grow[0]) if grow is not None and grow[0] is not None else None
            if tighten_eids and tighten_tok is None:
                raise ValueError(
                    f"Group revocation shock {shock_id!r} cannot tighten entities: "
                    f"group {tighten_group!r} does not exist or has no acl_token_id"
                )

            # Identify a remaining active actor in tighten_group (excluding remove_ids) for
            # non-system document provenance when tightening live business documents.
            remove_set = set(remove_ids)
            remaining_group_actors: list[tuple[str, str]] = []
            if tighten_eids and tighten_tok is not None:
                cur.execute(
                    """
                    SELECT a.actor_id, a.actor_kind
                      FROM actors a
                      JOIN principal_token_sets pts
                        ON pts.company_id = a.company_id AND pts.principal_id = a.actor_id
                     WHERE a.company_id = %s
                       AND a.is_active = TRUE
                       AND %s = ANY(pts.token_ids)
                     ORDER BY (a.actor_kind = 'internal') DESC, a.actor_id ASC
                    """,
                    (ev.company_id, tighten_tok),
                )
                remaining_group_actors = [
                    (str(r[0]), str(r[1])) for r in cur.fetchall() if str(r[0]) not in remove_set
                ]

            entity_writes: list[EntityWrite] = []
            expected_vers: dict[str, int] = {}
            fallback_author_id: str | None = None
            for eid in tighten_eids:
                snap = fetch_latest_entity_snapshot(cur, company_id=ev.company_id, entity_id=eid)
                if snap is None or tighten_tok is None:
                    continue
                ver, etype, pid, ptitle, _old_acl, meta, author_id = snap
                cur.execute(
                    "SELECT body_text, title FROM entity_versions "
                    "WHERE company_id = %s AND entity_id = %s AND version = %s",
                    (ev.company_id, eid, ver),
                )
                brow = cur.fetchone()
                if brow is None:
                    continue
                if fallback_author_id is None and author_id != "system":
                    fallback_author_id = author_id
                new_meta = dict(meta)
                new_meta["classification"] = "restricted"
                new_meta["tightened_by_shock"] = shock_id
                expected_vers[eid] = ver
                # P1-2: Strictly tighten acl_tokens to (tighten_tok,) — NEVER unconditionally
                # re-add author_tok, so a revoked author immediately loses access & triggers
                # strict_revoke memory invalidation while remaining group members keep access!
                entity_writes.append(
                    EntityWrite(
                        entity_id=eid,
                        entity_type=etype,
                        parent_entity_id=pid,
                        parent_title=ptitle,
                        title=str(brow[1]),
                        body_text=str(brow[0]),
                        acl_tokens=(tighten_tok,),
                        available_at=ev.scheduled_time,
                        metadata=new_meta,
                    )
                )

            cmd_actor = "system"
            cmd_actor_kind: Literal["internal", "external", "system"] = "system"
            cmd_origin: Literal["actor", "system"] = "system"
            if entity_writes:
                if remaining_group_actors:
                    cmd_actor, raw_kind = remaining_group_actors[0]
                    cmd_actor_kind = (
                        "internal"
                        if raw_kind == "internal"
                        else "external"
                        if raw_kind == "external"
                        else "system"
                    )
                    cmd_origin = "actor" if cmd_actor_kind != "system" else "system"
                elif fallback_author_id is not None:
                    cur.execute(
                        "SELECT actor_kind FROM actors WHERE company_id = %s AND actor_id = %s",
                        (ev.company_id, fallback_author_id),
                    )
                    arow = cur.fetchone()
                    if arow is not None and str(arow[0]) in ("internal", "external"):
                        cmd_actor = fallback_author_id
                        cmd_actor_kind = "internal" if str(arow[0]) == "internal" else "external"
                        cmd_origin = "actor"

        gm_writes = [
            GroupMembershipWrite(
                group_id=group_id,
                member_id=aid,
                member_kind="actor",
                is_active=False,
                available_at=ev.scheduled_time,
            )
            for aid in remove_ids
        ]
        receipt = commit_command(
            conn,
            KernelCommand(
                company_id=ev.company_id,
                command_id=f"shock:revoke:{shock_id}",
                worker_epoch=worker_epoch,
                actor_id=cmd_actor,
                actor_kind=cmd_actor_kind,
                origin_kind=cmd_origin,
                observed_seq=obs_seq,
                occurred_at=ev.scheduled_time,
                tool_name=SHOCK_KIND_GROUP_REVOCATION,
                expected_versions=expected_vers,
                entity_writes=tuple(entity_writes),
                group_membership_writes=tuple(gm_writes),
                events=(
                    EventSpec(
                        event_type="business_shock_acl_revocation",
                        entity_refs=tuple(expected_vers.keys()),
                        payload={
                            "shock_id": shock_id,
                            "group_id": group_id,
                            "removed_actors": remove_ids,
                            "tightened_entities": list(expected_vers.keys()),
                        },
                    ),
                ),
                is_measurable_act=False,
            ),
            allowed_lifecycle_states=allowed_states,
            memory_revocation_mode=memory_revocation_mode,
        )
        with conn.transaction(), conn.cursor() as cur:
            enqueue_active_wakeups(
                cur,
                company_id=ev.company_id,
                worker_epoch=worker_epoch,
                scheduled_time=ev.scheduled_time,
                actor_ids=wake_ids,
                dedup_prefix=f"shock:revoke:{shock_id}",
                event_kind="shock_acl_notice",
                summary=summary,
                extra_payload={"shock_id": shock_id, "group_id": group_id},
                allowed_states=allowed_states,
            )
        return receipt.commit_seq


def build_business_shock_phase0_handlers(
    *,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    allowed_lifecycle_states: Sequence[str] = sim_queue_repo.DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> dict[str, ShockPhaseHandler]:
    """Return ``phase=0`` handlers for all 5 endogenous Business Shock classes."""
    states = tuple(allowed_lifecycle_states)
    return {
        SHOCK_KIND_DEPARTURE: lambda cf, ev, ep: _handle_actor_departure(
            cf, ev, ep, memory_revocation_mode=memory_revocation_mode, allowed_states=states
        ),
        SHOCK_KIND_GROUP_REVOCATION: lambda cf, ev, ep: _handle_group_revocation(
            cf, ev, ep, memory_revocation_mode=memory_revocation_mode, allowed_states=states
        ),
        SHOCK_KIND_EXTERNAL_REVERSAL: lambda cf, ev, ep: handle_external_reversal(
            cf, ev, ep, memory_revocation_mode=memory_revocation_mode, allowed_states=states
        ),
        SHOCK_KIND_QUOTA_TIGHTENING: lambda cf, ev, ep: handle_quota_tightening(
            cf, ev, ep, memory_revocation_mode=memory_revocation_mode, allowed_states=states
        ),
        SHOCK_KIND_RICH_ARTIFACT: lambda cf, ev, ep: handle_rich_artifact(
            cf, ev, ep, memory_revocation_mode=memory_revocation_mode, allowed_states=states
        ),
    }


__all__ = [
    "SHOCK_KIND_DEPARTURE",
    "SHOCK_KIND_EXTERNAL_REVERSAL",
    "SHOCK_KIND_GROUP_REVOCATION",
    "SHOCK_KIND_QUOTA_TIGHTENING",
    "SHOCK_KIND_RICH_ARTIFACT",
    "build_business_shock_phase0_handlers",
    "schedule_business_shocks",
]
