"""Content/artifact ``phase=0`` Business Shock handlers & shared shock SQL helpers (TC-30)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand, ObligationWrite
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.shocks import RichArtifactShockSpec
from pgcompany.contracts.simulation import PHASE_DECISION, SimEvent
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, ensure_acl_token
from pgcompany.kernel.commit import commit_command
from pgcompany.simulation._rich_artifacts import render_rich_artifact_body
from pgcompany.simulation.barrier import ConnFactory
from pgcompany.store import bootstrap_repo, sim_queue_repo

SHOCK_KIND_DEPARTURE = "shock_actor_departure"
SHOCK_KIND_GROUP_REVOCATION = "shock_group_acl_revocation"
SHOCK_KIND_EXTERNAL_REVERSAL = "shock_external_requirement_reversal"
SHOCK_KIND_QUOTA_TIGHTENING = "shock_quota_budget_tightening"
SHOCK_KIND_RICH_ARTIFACT = "shock_rich_artifact_publication"


def enqueue_active_wakeups(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    scheduled_time: datetime,
    actor_ids: Sequence[str],
    dedup_prefix: str,
    event_kind: str,
    summary: str,
    extra_payload: Mapping[str, Any] | None = None,
    allowed_states: Sequence[str],
) -> None:
    """Enqueue ``phase=1`` wakeups strictly for currently active actors."""
    unique_ids = list(dict.fromkeys(a.strip() for a in actor_ids if a and a.strip()))
    if not unique_ids:
        return
    cur.execute(
        """
        SELECT actor_id
          FROM actors
         WHERE company_id = %s
           AND actor_id = ANY(%s::text[])
           AND is_active = TRUE
        """,
        (company_id, unique_ids),
    )
    active_set = {str(r[0]) for r in cur.fetchall()}
    for idx, aid in enumerate(unique_ids):
        if aid not in active_set:
            continue
        payload: dict[str, Any] = {"summary": summary}
        if extra_payload:
            payload.update(extra_payload)
        sim_queue_repo.enqueue_sim_event(
            cur,
            company_id=company_id,
            worker_epoch=worker_epoch,
            scheduled_time=scheduled_time,
            phase=PHASE_DECISION,
            event_kind=event_kind,
            actor_id=aid,
            dedup_token=f"{dedup_prefix}:wake:{idx:02d}:{aid}",
            payload=payload,
            allowed_states=allowed_states,
        )


def fetch_latest_entity_snapshot(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
) -> tuple[int, str, str | None, str, tuple[int, ...], dict[str, Any], str] | None:
    """Return latest ``(version, entity_type, parent_id, parent_title, acl, meta, actor_id)``."""
    cur.execute(
        """
        SELECT ev.version, ev.entity_type, ev.parent_entity_id,
               COALESCE(og.display_name, ''),
               ev.acl_tokens, ev.metadata_json, ev.actor_id
          FROM entity_versions ev
          LEFT JOIN org_groups og
            ON og.company_id = ev.company_id
           AND og.group_id = ev.parent_entity_id
         WHERE ev.company_id = %s
           AND ev.entity_id = %s
         ORDER BY ev.version DESC
         LIMIT 1
        """,
        (company_id, entity_id),
    )
    row = cur.fetchone()
    if row is None:
        return None
    return (
        int(row[0]),
        str(row[1]),
        str(row[2]) if row[2] is not None else None,
        str(row[3] or ""),
        tuple(int(t) for t in (row[4] or ())),
        dict(row[5]) if isinstance(row[5], dict) else {},
        str(row[6]),
    )


def handle_external_reversal(
    conn_factory: ConnFactory,
    ev: SimEvent,
    worker_epoch: int,
    *,
    memory_revocation_mode: MemoryRevocationMode,
    allowed_states: Sequence[str],
) -> int | None:
    p = ev.payload
    shock_id = str(p["shock_id"])
    ext_actor = str(p["external_actor_id"])
    target_eid = str(p["target_entity_id"])
    etype = str(p.get("entity_type") or "message")
    title = str(p["title"])
    body = str(p["revised_body_text"])
    meta_patch = dict(p.get("metadata_patch") or {})
    follow_delay = p.get("follow_up_delay_minutes")
    recips = [str(x) for x in p.get("recipient_actor_ids", ())]
    ob_id = str(p["obligation_id"]) if p.get("obligation_id") else None
    due_hrs = float(p.get("obligation_due_offset_hours", 24.0))
    summary = str(p.get("summary") or f"External reversal on {target_eid}: {title}")

    with conn_factory() as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq, horizon_end FROM companies WHERE company_id = %s",
                (ev.company_id,),
            )
            crow = cur.fetchone()
            obs_seq = int(crow[0]) if crow is not None else 0
            horizon_end: datetime = crow[1] if crow is not None else ev.scheduled_time
            snap = fetch_latest_entity_snapshot(cur, company_id=ev.company_id, entity_id=target_eid)
            cur_ver = snap[0] if snap is not None else 0
            eff_type = snap[1] if snap is not None else etype
            parent_eid = snap[2] if snap is not None else None
            parent_title = snap[3] if snap is not None else ""
            tokens: set[int] = set(snap[4]) if snap is not None else {INTERNAL_TOKEN_ID}
            tokens.add(
                ensure_acl_token(
                    cur,
                    company_id=ev.company_id,
                    token_kind="principal",  # noqa: S106
                    token_key=ext_actor,
                )
            )
            for rid in recips:
                tokens.add(
                    ensure_acl_token(
                        cur,
                        company_id=ev.company_id,
                        token_kind="principal",  # noqa: S106
                        token_key=rid,
                    )
                )
            merged_meta = dict(snap[5]) if snap is not None else {}
            merged_meta.update(meta_patch)
            merged_meta["shock_id"] = shock_id
            if recips:
                merged_meta["recipients"] = recips
            if isinstance(follow_delay, int) and follow_delay > 0:
                merged_meta["follow_up_delay_minutes"] = follow_delay

        ob_writes: tuple[ObligationWrite, ...] = ()
        if ob_id and recips:
            ob_writes = (
                ObligationWrite(
                    obligation_id=ob_id,
                    owner_id=recips[0],
                    requester_id=ext_actor,
                    source_entity_id=target_eid,
                    obligation_kind="task",
                    state="open",
                    due_at=ev.scheduled_time + timedelta(hours=due_hrs),
                    required_artifact=f"Respond to revised requirement on {target_eid}",
                ),
            )
        receipt = commit_command(
            conn,
            KernelCommand(
                company_id=ev.company_id,
                command_id=f"shock:extrev:{shock_id}",
                worker_epoch=worker_epoch,
                actor_id=ext_actor,
                actor_kind="external",
                origin_kind="external_arrival",
                observed_seq=obs_seq,
                occurred_at=ev.scheduled_time,
                tool_name=SHOCK_KIND_EXTERNAL_REVERSAL,
                expected_versions={target_eid: cur_ver},
                entity_writes=(
                    EntityWrite(
                        entity_id=target_eid,
                        entity_type=eff_type,
                        parent_entity_id=parent_eid,
                        parent_title=parent_title,
                        title=title,
                        body_text=body,
                        acl_tokens=tuple(sorted(tokens)),
                        available_at=ev.scheduled_time,
                        metadata=merged_meta,
                    ),
                ),
                obligation_writes=ob_writes,
                events=(
                    EventSpec(
                        event_type="business_shock_external_reversal",
                        entity_refs=(target_eid,),
                        payload={
                            "shock_id": shock_id,
                            "external_actor_id": ext_actor,
                            "new_version": cur_ver + 1,
                        },
                    ),
                ),
                is_measurable_act=True,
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
                actor_ids=recips,
                dedup_prefix=f"shock:extrev:{shock_id}",
                event_kind="shock_external_reversal_alert",
                summary=summary,
                extra_payload={"shock_id": shock_id, "entity_id": target_eid},
                allowed_states=allowed_states,
            )
            if isinstance(follow_delay, int) and follow_delay > 0:
                cb_time = ev.scheduled_time + timedelta(minutes=follow_delay)
                if cb_time < horizon_end:
                    sim_queue_repo.enqueue_sim_event(
                        cur,
                        company_id=ev.company_id,
                        worker_epoch=worker_epoch,
                        scheduled_time=cb_time,
                        phase=PHASE_DECISION,
                        event_kind="external_promise_callback",
                        actor_id=ext_actor,
                        dedup_token=f"shock:extrev:{shock_id}:followup",
                        payload={
                            "in_reply_to_entity_id": target_eid,
                            "delay_minutes": follow_delay,
                            "summary": (
                                f"Scheduled external follow-up (+{follow_delay}m) on "
                                f"{target_eid} ({title})."
                            ),
                        },
                        allowed_states=allowed_states,
                    )
        return receipt.commit_seq


def handle_quota_tightening(
    conn_factory: ConnFactory,
    ev: SimEvent,
    worker_epoch: int,
    *,
    memory_revocation_mode: MemoryRevocationMode,
    allowed_states: Sequence[str],
) -> int | None:
    p = ev.payload
    shock_id = str(p["shock_id"])
    author = str(p["author_actor_id"])
    target_eid = str(p["target_entity_id"])
    etype = str(p.get("entity_type") or "document")
    title = str(p["title"])
    body = str(p["revised_body_text"])
    meta_patch = dict(p.get("metadata_patch") or {})
    wake_ids = [str(x) for x in p.get("wake_actor_ids", ())]
    summary = str(p.get("summary") or f"Quota tightening on {target_eid}: {title}")

    with conn_factory() as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s",
                (ev.company_id,),
            )
            crow = cur.fetchone()
            obs_seq = int(crow[0]) if crow is not None else 0
            snap = fetch_latest_entity_snapshot(cur, company_id=ev.company_id, entity_id=target_eid)
            cur_ver = snap[0] if snap is not None else 0
            eff_type = snap[1] if snap is not None else etype
            parent_eid = snap[2] if snap is not None else None
            parent_title = snap[3] if snap is not None else ""
            tokens: set[int] = set(snap[4]) if snap is not None else {INTERNAL_TOKEN_ID}
            tokens.add(
                ensure_acl_token(
                    cur,
                    company_id=ev.company_id,
                    token_kind="principal",  # noqa: S106
                    token_key=author,
                )
            )
            merged_meta = dict(snap[5]) if snap is not None else {}
            merged_meta.update(meta_patch)
            merged_meta["shock_id"] = shock_id

        receipt = commit_command(
            conn,
            KernelCommand(
                company_id=ev.company_id,
                command_id=f"shock:quota:{shock_id}",
                worker_epoch=worker_epoch,
                actor_id=author,
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=obs_seq,
                occurred_at=ev.scheduled_time,
                tool_name=SHOCK_KIND_QUOTA_TIGHTENING,
                expected_versions={target_eid: cur_ver},
                entity_writes=(
                    EntityWrite(
                        entity_id=target_eid,
                        entity_type=eff_type,
                        parent_entity_id=parent_eid,
                        parent_title=parent_title,
                        title=title,
                        body_text=body,
                        acl_tokens=tuple(sorted(tokens)),
                        available_at=ev.scheduled_time,
                        metadata=merged_meta,
                    ),
                ),
                events=(
                    EventSpec(
                        event_type="business_shock_quota_tightening",
                        entity_refs=(target_eid,),
                        payload={"shock_id": shock_id, "new_version": cur_ver + 1},
                    ),
                ),
                is_measurable_act=True,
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
                dedup_prefix=f"shock:quota:{shock_id}",
                event_kind="shock_quota_alert",
                summary=summary,
                extra_payload={"shock_id": shock_id, "entity_id": target_eid},
                allowed_states=allowed_states,
            )
        return receipt.commit_seq


def handle_rich_artifact(
    conn_factory: ConnFactory,
    ev: SimEvent,
    worker_epoch: int,
    *,
    memory_revocation_mode: MemoryRevocationMode,
    allowed_states: Sequence[str],
) -> int | None:
    p = ev.payload
    spec = RichArtifactShockSpec(
        shock_id=str(p["shock_id"]),
        scheduled_time=ev.scheduled_time,
        author_actor_id=str(p["author_actor_id"]),
        entity_id=str(p["entity_id"]),
        entity_type=str(p["entity_type"]),
        template_kind=p["template_kind"],
        title=str(p["title"]),
        topic=str(p["topic"]),
        visibility=p.get("visibility", "internal"),
        parent_entity_id=str(p["parent_entity_id"]) if p.get("parent_entity_id") else None,
        shared_with_group_ids=tuple(str(x) for x in p.get("shared_with_group_ids", ())),
        shared_with_actor_ids=tuple(str(x) for x in p.get("shared_with_actor_ids", ())),
        extra_params=dict(p.get("extra_params") or {}),
        create_obligation_id=(
            str(p["create_obligation_id"]) if p.get("create_obligation_id") else None
        ),
        obligation_owner_id=(
            str(p["obligation_owner_id"]) if p.get("obligation_owner_id") else None
        ),
        obligation_due_offset_hours=float(p.get("obligation_due_offset_hours", 24.0)),
        wake_actor_ids=tuple(str(x) for x in p.get("wake_actor_ids", ())),
        summary=str(p.get("summary") or ""),
    )
    body_text, meta = render_rich_artifact_body(spec)
    meta["shock_id"] = spec.shock_id

    with conn_factory() as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s",
                (ev.company_id,),
            )
            crow = cur.fetchone()
            obs_seq = int(crow[0]) if crow is not None else 0
            cur_ver = bootstrap_repo.fetch_latest_entity_version(
                cur, company_id=ev.company_id, entity_id=spec.entity_id
            )
            tokens: set[int] = {
                ensure_acl_token(
                    cur,
                    company_id=ev.company_id,
                    token_kind="principal",  # noqa: S106
                    token_key=spec.author_actor_id,
                )
            }
            if spec.visibility == "internal":
                tokens.add(INTERNAL_TOKEN_ID)
            for aid in spec.shared_with_actor_ids:
                tokens.add(
                    ensure_acl_token(
                        cur,
                        company_id=ev.company_id,
                        token_kind="principal",  # noqa: S106
                        token_key=aid,
                    )
                )
            grp_ids = list(spec.shared_with_group_ids)
            if spec.parent_entity_id:
                grp_ids.append(spec.parent_entity_id)
            parent_title = ""
            if grp_ids:
                cur.execute(
                    "SELECT group_id, acl_token_id, display_name FROM org_groups "
                    "WHERE company_id = %s AND group_id = ANY(%s::text[])",
                    (ev.company_id, grp_ids),
                )
                for gid, gtok, gname in cur.fetchall():
                    if gtok is not None:
                        tokens.add(int(gtok))
                    if spec.parent_entity_id and str(gid) == spec.parent_entity_id:
                        parent_title = str(gname or "")

        ob_writes: tuple[ObligationWrite, ...] = ()
        if spec.create_obligation_id and spec.obligation_owner_id:
            ob_writes = (
                ObligationWrite(
                    obligation_id=spec.create_obligation_id,
                    owner_id=spec.obligation_owner_id,
                    requester_id=spec.author_actor_id,
                    source_entity_id=spec.entity_id,
                    obligation_kind="task",
                    state="open",
                    due_at=ev.scheduled_time + timedelta(hours=spec.obligation_due_offset_hours),
                    required_artifact=f"Review & process {spec.entity_id} ({spec.title})",
                ),
            )
        receipt = commit_command(
            conn,
            KernelCommand(
                company_id=ev.company_id,
                command_id=f"shock:artifact:{spec.shock_id}",
                worker_epoch=worker_epoch,
                actor_id=spec.author_actor_id,
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=obs_seq,
                occurred_at=ev.scheduled_time,
                tool_name=SHOCK_KIND_RICH_ARTIFACT,
                expected_versions={spec.entity_id: cur_ver},
                entity_writes=(
                    EntityWrite(
                        entity_id=spec.entity_id,
                        entity_type=spec.entity_type,
                        parent_entity_id=spec.parent_entity_id,
                        parent_title=parent_title,
                        title=spec.title,
                        body_text=body_text,
                        acl_tokens=tuple(sorted(tokens)),
                        available_at=ev.scheduled_time,
                        metadata=meta,
                    ),
                ),
                obligation_writes=ob_writes,
                events=(
                    EventSpec(
                        event_type="business_shock_rich_artifact",
                        entity_refs=(spec.entity_id,),
                        payload={
                            "shock_id": spec.shock_id,
                            "template_kind": spec.template_kind,
                            "version": cur_ver + 1,
                        },
                    ),
                ),
                is_measurable_act=True,
            ),
            allowed_lifecycle_states=allowed_states,
            memory_revocation_mode=memory_revocation_mode,
        )
        with conn.transaction(), conn.cursor() as cur:
            all_wakes = [
                *spec.wake_actor_ids,
                *([spec.obligation_owner_id] if spec.obligation_owner_id else []),
            ]
            enqueue_active_wakeups(
                cur,
                company_id=ev.company_id,
                worker_epoch=worker_epoch,
                scheduled_time=ev.scheduled_time,
                actor_ids=all_wakes,
                dedup_prefix=f"shock:artifact:{spec.shock_id}",
                event_kind="shock_artifact_notice",
                summary=spec.summary or f"Rich artifact {spec.entity_id} published: {spec.title}",
                extra_payload={"shock_id": spec.shock_id, "entity_id": spec.entity_id},
                allowed_states=allowed_states,
            )
        return receipt.commit_seq
