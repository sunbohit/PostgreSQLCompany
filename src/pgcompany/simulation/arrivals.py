"""External & system inbound Arrival work-supply engine (TC-15 / Chapter 07).

Core invariants:
1. **"Who sends, who writes" (``谁发信，谁写信``)**:
   - ``external_written``: wakes the actual external actor in a ``phase=1`` barrier turn
     (carrying externalized ``agents/external_arrival_author.md``) so the counterparty writes
     and sends the message themselves;
   - ``direct_venue`` (phone / in-person): enters the internal recipient's work queue as a
     ``phase=1`` activation so the recipient decides how to document and follow up;
   - ``system_notice``: commits on an explicit ``actor_kind='system', origin_kind='system'``
     channel (never masquerading as an employee email).
2. **Named RNG + Deterministic ``dedup_token``**:
   - Uses ``NamedRNGRegistry(root_seed, company_id).stream("external_arrivals", flow_id)``;
   - Stable ``arrival:{flow_id}:{occ_idx:05d}`` tokens guarantee zero duplicate delivery on
     crash-restart and zero fabricated past arrivals before ``current_sim_clock``.
3. **Explicit Expiration (``missed``)**:
   - Time-sensitive arrivals with ``ttl_minutes`` schedule a ``phase=0`` deadline check; if
     unanswered at deadline, they exit active work cleanly as ``missed``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.bootstrap import ArrivalFlowSpec
from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
)
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    PHASE_DELIVERY,
    PHASE_EXTERNAL,
    SimEvent,
)
from pgcompany.kernel.acl import ensure_acl_token
from pgcompany.kernel.commit import commit_command
from pgcompany.prompts import render_prompt
from pgcompany.simulation.barrier import ConnFactory
from pgcompany.simulation.rng import NamedRNGRegistry
from pgcompany.simulation.scheduler import PhaseEventHandler
from pgcompany.store import bootstrap_repo, kernel_repo, sim_queue_repo

_MAX_PLANNED_OCCURRENCES_SAFETY: int = 10_000
_NOTICE_VAR_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def render_notice_template(template: str, variables: Mapping[str, str]) -> str:
    """Single-pass safe substitution for arrival templates (preserves literal JSON ``{braces}``)."""
    return _NOTICE_VAR_RE.sub(
        lambda m: variables[m.group(1)] if m.group(1) in variables else m.group(0),
        template,
    )


@dataclass(frozen=True)
class PlannedArrival:
    flow_id: str
    occurrence_index: int
    scheduled_time: datetime
    deadline_time: datetime | None
    dedup_token: str
    flow: ArrivalFlowSpec


def plan_arrival_occurrences(
    flow: ArrivalFlowSpec,
    *,
    company_id: UUID,
    root_seed: str | int,
    series_origin: datetime,
    window_start: datetime,
    window_end: datetime,
) -> tuple[PlannedArrival, ...]:
    """Deterministically plan arrival occurrences strictly within ``[window_start, window_end]``.

    Advancing from ``series_origin`` guarantees that crash-recovery at Day 21 produces the
    EXACT same occurrence indices and ``dedup_token``s for Day 21..horizon while emitting ZERO
    fabricated Day 1..20 past events.
    """
    if series_origin.tzinfo is None or window_start.tzinfo is None or window_end.tzinfo is None:
        raise ValueError("plan_arrival_occurrences() requires timezone-aware datetimes")
    origin_utc = series_origin.astimezone(UTC)
    w_start = window_start.astimezone(UTC)
    w_end = window_end.astimezone(UTC)
    if w_end < w_start:
        return ()

    rng = NamedRNGRegistry(root_seed=root_seed, company_id=company_id).stream(
        "external_arrivals", flow.flow_id
    )
    cap = min(
        flow.max_occurrences
        if flow.max_occurrences is not None
        else _MAX_PLANNED_OCCURRENCES_SAFETY,
        _MAX_PLANNED_OCCURRENCES_SAFETY,
    )

    cur_time = origin_utc + timedelta(minutes=flow.first_offset_minutes)
    planned: list[PlannedArrival] = []
    for occ_idx in range(1, cap + 1):
        if occ_idx > 1:
            if flow.distribution == "fixed_interval":
                gap_min = flow.mean_interval_minutes
            else:
                # Poisson inter-arrival (exponential, bounded >= 1 min to prevent zero-gap bursts)
                gap_min = max(1.0, rng.expovariate(1.0 / flow.mean_interval_minutes))
            cur_time = cur_time + timedelta(minutes=gap_min)
        if cur_time > w_end:
            break
        if cur_time >= w_start:
            deadline = (
                cur_time + timedelta(minutes=flow.ttl_minutes)
                if flow.ttl_minutes is not None
                else None
            )
            planned.append(
                PlannedArrival(
                    flow_id=flow.flow_id,
                    occurrence_index=occ_idx,
                    scheduled_time=cur_time,
                    deadline_time=deadline,
                    dedup_token=f"arrival:{flow.flow_id}:{occ_idx:05d}",
                    flow=flow,
                )
            )
    return tuple(planned)


def schedule_arrival_flows(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    flows: Sequence[ArrivalFlowSpec],
    root_seed: str | int,
    series_origin: datetime,
    window_start: datetime,
    window_end: datetime,
) -> tuple[SimEvent, ...]:
    """Idempotently enqueue ``phase=2`` ``arrival_trigger`` events into ``sim_event_queue``."""
    enqueued: list[SimEvent] = []
    for flow in flows:
        occurrences = plan_arrival_occurrences(
            flow,
            company_id=company_id,
            root_seed=root_seed,
            series_origin=series_origin,
            window_start=window_start,
            window_end=window_end,
        )
        for occ in occurrences:
            ev = sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=company_id,
                worker_epoch=worker_epoch,
                scheduled_time=occ.scheduled_time,
                phase=PHASE_EXTERNAL,
                event_kind="arrival_trigger",
                actor_id=flow.sender_actor_id,
                dedup_token=occ.dedup_token,
                payload={
                    "flow_id": flow.flow_id,
                    "title": flow.title,
                    "channel": flow.channel,
                    "sender_actor_id": flow.sender_actor_id,
                    "recipient_actor_ids": list(flow.recipient_actor_ids),
                    "occurrence_index": occ.occurrence_index,
                    "scenario_brief": flow.scenario_brief,
                    "subject_template": flow.subject_template,
                    "body_template": flow.body_template,
                    "deadline_iso": occ.deadline_time.isoformat()
                    if occ.deadline_time is not None
                    else None,
                    "ttl_minutes": flow.ttl_minutes,
                },
            )
            if not ev.replayed:
                enqueued.append(ev)
    return tuple(enqueued)


def render_external_arrival_prompt(
    *,
    sender_display_name: str,
    sender_role_title: str,
    org_name: str,
    sim_time: datetime,
    flow_title: str,
    recipients: Sequence[str],
    scenario_brief: str,
    ttl_minutes: float | None = None,
    style_guidance: str = "Concise, direct, business-focused correspondence.",
    override_dir: str | Path | None = None,
) -> tuple[str, str]:
    """Render externalized ``agents/external_arrival_author.md`` and return ``(text, sha256)``."""
    sla_note = (
        f"Response expected within {ttl_minutes:.0f} simulated minutes before the request expires."
        if ttl_minutes is not None
        else "Standard business turnaround."
    )
    rendered = render_prompt(
        "agents/external_arrival_author",
        {
            "sender_display_name": sender_display_name,
            "sender_role_title": sender_role_title,
            "org_name": org_name,
            "sim_time_iso": sim_time.isoformat(),
            "flow_title": flow_title,
            "recipients_csv": ", ".join(recipients),
            "scenario_brief": scenario_brief,
            "sla_note": sla_note,
            "style_guidance": style_guidance,
        },
        override_dir=override_dir,
    )
    return rendered.text, rendered.prompt_sha256


def _enqueue_deadline_check_if_needed(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    flow_id: str,
    occ_idx: int,
    deadline_iso: str | None,
    obligation_id: str,
) -> None:
    if not deadline_iso:
        return
    deadline_dt = datetime.fromisoformat(deadline_iso)
    sim_queue_repo.enqueue_sim_event(
        cur,
        company_id=company_id,
        worker_epoch=worker_epoch,
        scheduled_time=deadline_dt,
        phase=PHASE_DELIVERY,
        event_kind="arrival_deadline_check",
        dedup_token=f"arrival_expire:{flow_id}:{occ_idx:05d}",
        payload={
            "flow_id": flow_id,
            "occurrence_index": occ_idx,
            "obligation_id": obligation_id,
        },
    )


def build_arrival_phase2_handler(
    *,
    org_name: str,
    prompt_override_dir: str | Path | None = None,
) -> PhaseEventHandler:
    """Create the ``phase=2`` handler executing 'who sends, who writes' arrival dispatch."""

    def _handle(conn_factory: ConnFactory, ev: SimEvent, worker_epoch: int) -> int | None:
        p = ev.payload
        flow_id = str(p["flow_id"])
        occ_idx = int(p["occurrence_index"])
        channel = str(p["channel"])
        sender_id = str(p["sender_actor_id"])
        recipients = [str(r) for r in p.get("recipient_actor_ids", [])]
        title = str(p.get("title") or flow_id)
        brief = str(p.get("scenario_brief") or "")
        deadline_iso = p.get("deadline_iso")
        ttl_raw = p.get("ttl_minutes")
        ttl_min = float(ttl_raw) if ttl_raw is not None else None
        ob_id = f"ob:arrival:{flow_id}:{occ_idx:05d}"

        if channel == "external_written":
            due_dt = datetime.fromisoformat(str(deadline_iso)) if deadline_iso else None
            if due_dt is not None and recipients:
                with conn_factory() as conn:
                    with conn.transaction(), conn.cursor() as cur:
                        cur.execute(
                            "SELECT current_commit_seq FROM companies WHERE company_id = %s",
                            (ev.company_id,),
                        )
                        srow = cur.fetchone()
                        obs_seq = int(srow[0]) if srow else 0
                        charter_eid = bootstrap_repo.fetch_charter_entity_id(
                            cur, company_id=ev.company_id
                        )
                    ob_cmd = KernelCommand(
                        company_id=ev.company_id,
                        command_id=f"ext_arrival_ob:{flow_id}:{occ_idx:05d}",
                        worker_epoch=worker_epoch,
                        actor_id=sender_id,
                        actor_kind="external",
                        origin_kind="external_arrival",
                        observed_seq=obs_seq,
                        occurred_at=ev.scheduled_time,
                        tool_name="external_written_arrival",
                        expected_versions={},
                        obligation_writes=(
                            ObligationWrite(
                                obligation_id=ob_id,
                                owner_id=recipients[0],
                                requester_id=sender_id,
                                source_entity_id=charter_eid,
                                obligation_kind="task",
                                state="open",
                                due_at=due_dt,
                                required_artifact=f"Respond to {title} (#{occ_idx})",
                            ),
                        ),
                        events=(
                            EventSpec(
                                event_type="external_arrival_scheduled",
                                payload={
                                    "flow_id": flow_id,
                                    "occurrence_index": occ_idx,
                                    "obligation_id": ob_id,
                                },
                            ),
                        ),
                        is_measurable_act=False,
                    )
                    commit_command(conn, ob_cmd)

            with conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT display_name, role_title FROM actors "
                    "WHERE company_id = %s AND actor_id = %s",
                    (ev.company_id, sender_id),
                )
                arow = cur.fetchone()
                s_name = str(arow[0]) if arow else sender_id
                s_role = str(arow[1]) if arow else "External Stakeholder"

                author_prompt, prompt_sha = render_external_arrival_prompt(
                    sender_display_name=s_name,
                    sender_role_title=s_role,
                    org_name=org_name,
                    sim_time=ev.scheduled_time,
                    flow_title=title,
                    recipients=recipients,
                    scenario_brief=brief,
                    ttl_minutes=ttl_min,
                    override_dir=prompt_override_dir,
                )
                # Wake the EXTERNAL actor in phase=1 so THEY author & send the message!
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=ev.company_id,
                    worker_epoch=worker_epoch,
                    scheduled_time=ev.scheduled_time,
                    phase=PHASE_DECISION,
                    event_kind="external_arrival_author",
                    actor_id=sender_id,
                    dedup_token=f"arrival_author:{flow_id}:{occ_idx:05d}",
                    payload={
                        "flow_id": flow_id,
                        "occurrence_index": occ_idx,
                        "recipients": recipients,
                        "obligation_id": ob_id,
                        "summary": author_prompt,
                        "author_prompt_sha256": prompt_sha,
                        "subject_template": str(p.get("subject_template") or title),
                        "body_template": str(p.get("body_template") or brief),
                    },
                )
                _enqueue_deadline_check_if_needed(
                    cur,
                    company_id=ev.company_id,
                    worker_epoch=worker_epoch,
                    flow_id=flow_id,
                    occ_idx=occ_idx,
                    deadline_iso=str(deadline_iso) if deadline_iso else None,
                    obligation_id=ob_id,
                )
            return None

        if channel == "direct_venue":
            # Phone / in-person trigger enters each recipient's work queue directly
            due_dt = datetime.fromisoformat(str(deadline_iso)) if deadline_iso else None
            if due_dt is not None and recipients:
                with conn_factory() as conn:
                    with conn.transaction(), conn.cursor() as cur:
                        cur.execute(
                            "SELECT current_commit_seq FROM companies WHERE company_id = %s",
                            (ev.company_id,),
                        )
                        srow = cur.fetchone()
                        obs_seq = int(srow[0]) if srow else 0
                        charter_eid = bootstrap_repo.fetch_charter_entity_id(
                            cur, company_id=ev.company_id
                        )
                    cmd = KernelCommand(
                        company_id=ev.company_id,
                        command_id=f"venue_arrival:{flow_id}:{occ_idx:05d}",
                        worker_epoch=worker_epoch,
                        actor_id=sender_id,
                        actor_kind="external",
                        origin_kind="external_arrival",
                        observed_seq=obs_seq,
                        occurred_at=ev.scheduled_time,
                        tool_name="direct_venue_arrival",
                        expected_versions={},
                        obligation_writes=(
                            ObligationWrite(
                                obligation_id=ob_id,
                                owner_id=recipients[0],
                                requester_id=sender_id,
                                source_entity_id=charter_eid,
                                obligation_kind="task",
                                state="open",
                                due_at=due_dt,
                                required_artifact=f"Follow up on {title} (#{occ_idx})",
                            ),
                        ),
                        events=(
                            EventSpec(
                                event_type="direct_venue_arrived",
                                payload={"flow_id": flow_id, "occurrence_index": occ_idx},
                            ),
                        ),
                        is_measurable_act=False,
                    )
                    commit_command(conn, cmd)

            with conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
                for r_idx, rid in enumerate(recipients):
                    sim_queue_repo.enqueue_sim_event(
                        cur,
                        company_id=ev.company_id,
                        worker_epoch=worker_epoch,
                        scheduled_time=ev.scheduled_time,
                        phase=PHASE_DECISION,
                        event_kind="direct_venue_arrival",
                        actor_id=rid,
                        dedup_token=f"arrival_venue:{flow_id}:{occ_idx:05d}:{r_idx}",
                        payload={
                            "flow_id": flow_id,
                            "occurrence_index": occ_idx,
                            "caller_actor_id": sender_id,
                            "obligation_id": ob_id,
                            "summary": (
                                f"Direct phone/in-person inquiry from {sender_id} ({title}): "
                                f"{brief}. Decide how to record and follow up."
                            ),
                        },
                    )
                _enqueue_deadline_check_if_needed(
                    cur,
                    company_id=ev.company_id,
                    worker_epoch=worker_epoch,
                    flow_id=flow_id,
                    occ_idx=occ_idx,
                    deadline_iso=str(deadline_iso) if deadline_iso else None,
                    obligation_id=ob_id,
                )
            return None

        # channel == "system_notice": explicit system channel (origin_kind='system')
        subj_tpl = str(p.get("subject_template") or "[System Notice] {title} (#{occurrence})")
        body_tpl = str(p.get("body_template") or "{brief}")
        tpl_vars = {"title": title, "occurrence": str(occ_idx), "brief": brief}
        subject = render_notice_template(subj_tpl, tpl_vars)
        body_text = render_notice_template(body_tpl, tpl_vars)
        notice_eid = f"notice:{flow_id}:{occ_idx:05d}"

        with conn_factory() as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s",
                    (ev.company_id,),
                )
                srow = cur.fetchone()
                obs_seq = int(srow[0]) if srow else 0
                acl_toks: list[int] = [
                    ensure_acl_token(
                        cur,
                        company_id=ev.company_id,
                        token_kind="principal",  # noqa: S106
                        token_key=rid,
                    )
                    for rid in recipients
                ]

            due_dt = datetime.fromisoformat(str(deadline_iso)) if deadline_iso else None
            ob_writes: tuple[ObligationWrite, ...] = (
                (
                    ObligationWrite(
                        obligation_id=ob_id,
                        owner_id=recipients[0],
                        requester_id=sender_id,
                        source_entity_id=notice_eid,
                        obligation_kind="task",
                        state="open",
                        due_at=due_dt,
                        required_artifact=f"Response to {title} (#{occ_idx})",
                    ),
                )
                if recipients and due_dt is not None
                else ()
            )
            cmd = KernelCommand(
                company_id=ev.company_id,
                command_id=f"sys_notice:{flow_id}:{occ_idx:05d}",
                worker_epoch=worker_epoch,
                actor_id=sender_id,
                actor_kind="system",
                origin_kind="system",
                observed_seq=obs_seq,
                occurred_at=ev.scheduled_time,
                tool_name="system_notice_arrival",
                expected_versions={notice_eid: 0},
                entity_writes=(
                    EntityWrite(
                        entity_id=notice_eid,
                        entity_type="system_notice",
                        title=subject,
                        body_text=body_text,
                        acl_tokens=tuple(sorted(set(acl_toks))),
                        available_at=ev.scheduled_time,
                        metadata={
                            "flow_id": flow_id,
                            "occurrence_index": occ_idx,
                            "recipients": recipients,
                            "system_generated": True,
                        },
                    ),
                ),
                obligation_writes=ob_writes,
                events=(
                    EventSpec(
                        event_type="system_notice_delivered",
                        entity_refs=(notice_eid,),
                        payload={"flow_id": flow_id, "occurrence_index": occ_idx},
                    ),
                ),
                is_measurable_act=False,
            )
            receipt = commit_command(conn, cmd)
            with conn.transaction(), conn.cursor() as cur:
                for r_idx, rid in enumerate(recipients):
                    sim_queue_repo.enqueue_sim_event(
                        cur,
                        company_id=ev.company_id,
                        worker_epoch=worker_epoch,
                        scheduled_time=ev.scheduled_time,
                        phase=PHASE_DECISION,
                        event_kind="system_notice_received",
                        actor_id=rid,
                        dedup_token=f"arrival_sys_wake:{flow_id}:{occ_idx:05d}:{r_idx}",
                        payload={
                            "entity_id": notice_eid,
                            "obligation_id": ob_id,
                            "summary": f"System notice {notice_eid}: {subject}",
                        },
                    )
                _enqueue_deadline_check_if_needed(
                    cur,
                    company_id=ev.company_id,
                    worker_epoch=worker_epoch,
                    flow_id=flow_id,
                    occ_idx=occ_idx,
                    deadline_iso=str(deadline_iso) if deadline_iso else None,
                    obligation_id=ob_id,
                )
            return receipt.commit_seq

    return _handle


def expire_arrival_obligation_if_open(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    obligation_id: str,
    occurred_at: datetime,
) -> int | None:
    """Transition an ``open``/``waiting`` arrival obligation to ``missed`` via ``commit_command``.

    Enforces ``worker_epoch`` storage-level fencing and writes ``witness_commit_seq`` +
    ``events`` so historical bitemporal ``observe_actor_obligations()`` slices prior to
    ``occurred_at`` roll back accurately to ``open``.
    """
    with conn.transaction(), conn.cursor() as cur:
        kernel_repo.lock_company_and_verify_epoch(
            cur,
            company_id=company_id,
            worker_epoch=worker_epoch,
            allowed_states=("running", "initializing"),
        )
        cur.execute(
            "SELECT current_commit_seq FROM companies WHERE company_id = %s",
            (company_id,),
        )
        crow = cur.fetchone()
        obs_seq = int(crow[0]) if crow is not None else 0
        ob = bootstrap_repo.fetch_obligation_by_id(
            cur, company_id=company_id, obligation_id=obligation_id
        )
        if ob is None or ob.state not in ("open", "waiting"):
            return None

    cmd = KernelCommand(
        company_id=company_id,
        command_id=f"arrival_expire:{obligation_id}",
        worker_epoch=worker_epoch,
        actor_id="system",
        actor_kind="system",
        origin_kind="system",
        observed_seq=obs_seq,
        occurred_at=occurred_at,
        tool_name="expire_arrival_obligation",
        expected_versions={},
        obligation_writes=(
            ObligationWrite(
                obligation_id=ob.obligation_id,
                owner_id=ob.owner_id,
                requester_id=ob.requester_id,
                source_entity_id=ob.source_entity_id,
                obligation_kind=ob.obligation_kind,
                state="missed",
                due_at=ob.due_at,
                required_artifact=ob.required_artifact,
                close_with_witness=True,
                cadence=ob.cadence or None,
            ),
        ),
        events=(
            EventSpec(
                event_type="arrival_obligation_missed",
                payload={"obligation_id": ob.obligation_id, "owner_id": ob.owner_id},
            ),
        ),
        is_measurable_act=False,
    )
    receipt = commit_command(conn, cmd)
    return receipt.commit_seq


def build_arrival_deadline_phase0_handler() -> PhaseEventHandler:
    """Create the ``phase=0`` handler expiring unanswered arrivals to ``missed`` atomically."""

    def _handle(conn_factory: ConnFactory, ev: SimEvent, worker_epoch: int) -> int | None:
        ob_id = str(ev.payload.get("obligation_id") or "")
        if not ob_id:
            return None
        with conn_factory() as conn:
            return expire_arrival_obligation_if_open(
                conn,
                company_id=ev.company_id,
                worker_epoch=worker_epoch,
                obligation_id=ob_id,
                occurred_at=ev.scheduled_time,
            )

    return _handle


__all__ = [
    "PlannedArrival",
    "build_arrival_deadline_phase0_handler",
    "build_arrival_phase2_handler",
    "expire_arrival_obligation_if_open",
    "plan_arrival_occurrences",
    "render_external_arrival_prompt",
    "render_notice_template",
    "schedule_arrival_flows",
]
