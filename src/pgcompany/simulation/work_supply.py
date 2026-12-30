"""Five-layer work supply, capacity load arithmetic, Routine rolling & recovery (TC-15).

Core guarantees (Chapter 07):
1. **Capacity Load Arithmetic**: computes ``load_ratio = required_minutes / available_minutes``
   per internal actor across local timezones, shifts, meeting overhead, and holidays before
   starting simulation (identifies overloaded > 1.2 backlog actors and load == 0 idle actors;
   ZERO synthetic message-count KPIs!).
2. **Routine Separate Ledger**: recurring ``Routine`` obligations roll across days/weeks/months
   in their own ``cadence_json`` maintenance ledger and are STRICTLY excluded from one-shot
   delivery completion/overdue denominators.
3. **Crash/Restart Commitment Recovery**: ``recover_work_supply()`` anchors strictly at the
   company's current ``sim_clock``, requeues crashed ``in_flight`` events, preserves every
   ``open``/``waiting`` obligation intact, and schedules ONLY remaining future ``Routine`` and
   ``Arrival`` triggers (zero past fabrication, zero duplicate delivery).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.bootstrap import (
    ActorCapacityEntry,
    ArrivalFlowSpec,
    CompanyBootstrapSpec,
    CompanyCapacityReport,
    DeliveryMetricsReport,
    LoadStatus,
    RoutineBootstrapSpec,
    RoutineCadenceSpec,
    WorkSupplyRecoverySummary,
)
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    PHASE_EXTERNAL,
    SimEvent,
)
from pgcompany.simulation.arrivals import (
    expire_arrival_obligation_if_open,
    plan_arrival_occurrences,
    schedule_arrival_flows,
)
from pgcompany.simulation.barrier import ConnFactory
from pgcompany.simulation.local_clock import ActorLocalClock
from pgcompany.simulation.scheduler import PhaseEventHandler
from pgcompany.store import bootstrap_repo, sim_queue_repo


def _classify_load_ratio(required_minutes: float, load_ratio: float) -> LoadStatus:
    if required_minutes <= 0.0:
        return "idle"
    if load_ratio < 0.7:
        return "relaxed"
    if load_ratio <= 1.05:
        return "balanced"
    if load_ratio <= 1.2:
        return "strained"
    return "overloaded"


def compute_company_capacity_report(
    spec: CompanyBootstrapSpec,
    *,
    company_id_for_rng: UUID | None = None,
) -> CompanyCapacityReport:
    """Compute pre-launch deterministic capacity load arithmetic for every internal actor."""
    rng_cid = company_id_for_rng or UUID("00000000-0000-0000-0000-000000000000")
    internal_actors = [a for a in spec.actors if a.actor_kind == "internal"]
    clocks = {
        a.actor_id: ActorLocalClock.from_schedule(a.work_schedule, org_holidays=spec.org_holidays)
        for a in internal_actors
    }

    outcome_mins: dict[str, float] = {a.actor_id: 0.0 for a in internal_actors}
    routine_mins: dict[str, float] = {a.actor_id: 0.0 for a in internal_actors}
    arrival_mins: dict[str, float] = {a.actor_id: 0.0 for a in internal_actors}

    for oc in spec.outcomes:
        if oc.owner_id in outcome_mins:
            outcome_mins[oc.owner_id] += oc.estimated_effort_minutes

    for rt in spec.routines:
        clock = clocks.get(rt.owner_id)
        if clock is not None:
            occs = clock.iter_routine_occurrences(rt.cadence, spec.start_time, spec.horizon_end)
            routine_mins[rt.owner_id] += len(occs) * rt.estimated_effort_minutes_per_cycle

    for flow in spec.arrival_flows:
        planned = plan_arrival_occurrences(
            flow,
            company_id=rng_cid,
            root_seed=spec.root_seed,
            series_origin=spec.start_time,
            window_start=spec.start_time,
            window_end=spec.horizon_end,
        )
        internal_recipients = [r for r in flow.recipient_actor_ids if r in arrival_mins]
        if internal_recipients and planned:
            per_recipient = (len(planned) * flow.estimated_handling_minutes) / len(
                internal_recipients
            )
            for rid in internal_recipients:
                arrival_mins[rid] += per_recipient

    entries: list[ActorCapacityEntry] = []
    overloaded: list[str] = []
    idle: list[str] = []
    total_avail = 0.0
    total_req = 0.0

    for actor in sorted(internal_actors, key=lambda a: a.actor_id):
        aid = actor.actor_id
        avail = clocks[aid].available_work_minutes(spec.start_time, spec.horizon_end)
        o_m = round(outcome_mins[aid], 2)
        r_m = round(routine_mins[aid], 2)
        a_m = round(arrival_mins[aid], 2)
        req = round(o_m + r_m + a_m, 2)
        ratio = round(req / avail, 4) if avail > 0.0 else (0.0 if req == 0.0 else 999.0)
        status = _classify_load_ratio(req, ratio)
        if status == "overloaded":
            overloaded.append(aid)
        elif status == "idle":
            idle.append(aid)
        total_avail += avail
        total_req += req
        entries.append(
            ActorCapacityEntry(
                actor_id=aid,
                timezone=actor.work_schedule.timezone,
                available_minutes=avail,
                outcome_minutes=o_m,
                routine_minutes=r_m,
                arrival_minutes=a_m,
                required_minutes=req,
                load_ratio=ratio,
                status=status,
            )
        )

    company_ratio = (
        round(total_req / total_avail, 4)
        if total_avail > 0.0
        else (0.0 if total_req == 0.0 else 999.0)
    )
    return CompanyCapacityReport(
        start_time=spec.start_time,
        horizon_end=spec.horizon_end,
        actor_entries=tuple(entries),
        total_available_minutes=round(total_avail, 2),
        total_required_minutes=round(total_req, 2),
        company_load_ratio=company_ratio,
        overloaded_actor_ids=tuple(overloaded),
        idle_actor_ids=tuple(idle),
    )


def schedule_routine_triggers(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    routines: Sequence[RoutineBootstrapSpec],
    actor_clocks: Mapping[str, ActorLocalClock],
    window_start: datetime,
    window_end: datetime,
    series_origin: datetime | None = None,
) -> tuple[SimEvent, ...]:
    """Idempotently enqueue ``phase=2`` ``routine_due`` events in ``[window_start, window_end]``."""
    enqueued: list[SimEvent] = []
    for rt in routines:
        clock = actor_clocks.get(rt.owner_id)
        if clock is None:
            continue
        occs = clock.iter_routine_occurrences(
            rt.cadence, window_start, window_end, series_origin=series_origin
        )
        for idx, occ_utc in enumerate(occs):
            next_due = occs[idx + 1] if idx + 1 < len(occs) else None
            dedup_tok = f"routine:{rt.obligation_id}:{occ_utc.astimezone(UTC).isoformat()}"
            ev = sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=company_id,
                worker_epoch=worker_epoch,
                scheduled_time=occ_utc,
                phase=PHASE_EXTERNAL,
                event_kind="routine_due",
                actor_id=rt.owner_id,
                dedup_token=dedup_tok,
                payload={
                    "obligation_id": rt.obligation_id,
                    "owner_id": rt.owner_id,
                    "required_artifact": rt.required_artifact,
                    "description": rt.description,
                    "cycle_time_iso": occ_utc.astimezone(UTC).isoformat(),
                    "next_due_iso": next_due.astimezone(UTC).isoformat()
                    if next_due is not None
                    else None,
                },
            )
            if not ev.replayed:
                enqueued.append(ev)
    return tuple(enqueued)


def build_routine_phase2_handler() -> PhaseEventHandler:
    """Create the ``phase=2`` handler rolling a recurring ``Routine`` & waking its owner."""

    def _handle(conn_factory: ConnFactory, ev: SimEvent, worker_epoch: int) -> int | None:
        ob_id = str(ev.payload["obligation_id"])
        owner_id = str(ev.payload["owner_id"])
        artifact = str(ev.payload.get("required_artifact") or ob_id)
        desc = str(ev.payload.get("description") or "").strip()
        next_due_iso = ev.payload.get("next_due_iso")
        next_due = datetime.fromisoformat(str(next_due_iso)) if next_due_iso else None

        with conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            rows = bootstrap_repo.list_obligations_by_kind(
                cur, company_id=ev.company_id, kinds=("routine",)
            )
            cur_ob = next((r for r in rows if r.obligation_id == ob_id), None)
            cadence_state: dict[str, Any] = dict(cur_ob.cadence) if cur_ob is not None else {}
            triggered_n = int(cadence_state.get("cycles_triggered", 0)) + 1
            cadence_state["cycles_triggered"] = triggered_n
            cadence_state["last_triggered_at"] = ev.scheduled_time.astimezone(UTC).isoformat()
            cadence_state["next_due_at"] = (
                next_due.astimezone(UTC).isoformat() if next_due is not None else None
            )
            history = list(cadence_state.get("triggered_history", []))
            history.append(ev.scheduled_time.astimezone(UTC).isoformat())
            cadence_state["triggered_history"] = history[-30:]

            bootstrap_repo.update_routine_cadence_state(
                cur,
                company_id=ev.company_id,
                obligation_id=ob_id,
                next_due_at=next_due,
                cadence_json=cadence_state,
            )

            summary = f"Periodic routine {ob_id} due (cycle #{triggered_n}): {artifact}."
            if desc:
                summary += f" {desc}"
            sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=ev.company_id,
                worker_epoch=worker_epoch,
                scheduled_time=ev.scheduled_time,
                phase=PHASE_DECISION,
                event_kind="routine_check",
                actor_id=owner_id,
                dedup_token=f"routine_wakeup:{ob_id}:{ev.scheduled_time.astimezone(UTC).isoformat()}",
                payload={
                    "obligation_id": ob_id,
                    "cycle_number": triggered_n,
                    "summary": summary,
                },
            )
        return None

    return _handle


def record_routine_cycle_completed(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    obligation_id: str,
    completed_at: datetime,
    commit_seq: int | None = None,
) -> bool:
    """Record a completed maintenance cycle on a recurring Routine (consumed by TC-24)."""
    if completed_at.tzinfo is None:
        raise ValueError("record_routine_cycle_completed() requires timezone-aware completed_at")
    with conn.transaction(), conn.cursor() as cur:
        return bootstrap_repo.increment_routine_cycles_completed(
            cur,
            company_id=company_id,
            obligation_id=obligation_id,
            completed_at=completed_at.astimezone(UTC),
            commit_seq=commit_seq,
        )


def compute_delivery_metrics(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    as_of: datetime,
) -> DeliveryMetricsReport:
    """Read strictly separated one-shot delivery metrics vs recurring Routine metrics."""
    if as_of.tzinfo is None:
        raise ValueError("compute_delivery_metrics() requires timezone-aware as_of")
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return bootstrap_repo.query_delivery_metrics(cur, company_id=company_id, as_of=as_of)


def recover_work_supply(
    conn_factory: ConnFactory,
    *,
    company_id: UUID,
    worker_epoch: int,
    routines: Sequence[RoutineBootstrapSpec] | None = None,
    arrival_flows: Sequence[ArrivalFlowSpec] | None = None,
    root_seed: str | None = None,
    series_origin: datetime | None = None,
    org_holidays: Sequence[date] = (),
) -> WorkSupplyRecoverySummary:
    """Crash-restart work-supply recovery strictly anchored at current ``companies.sim_clock``.

    - Requeues crashed ``in_flight`` events (never replaying ``done`` rows);
    - Preserves all ``open`` / ``waiting`` ``obligations`` untouched;
    - Schedules ONLY remaining future ``Routine`` and ``Arrival`` triggers in
      ``[current_sim_clock, horizon_end]`` using deterministic ``dedup_token``s (ZERO duplicate
      delivery of already-sent arrivals and ZERO fabricated past events!).
    """
    with conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
        requeued = sim_queue_repo.recover_in_flight_events(
            cur, company_id=company_id, worker_epoch=worker_epoch
        )
        meta = bootstrap_repo.fetch_company_config_and_clock(cur, company_id=company_id)
        if meta is None:
            raise ValueError(f"Company {company_id} does not exist")
        sim_clock, horizon_end, _commit_seq, _state, cfg = meta

        # Reconstruct persisted work-supply definitions from companies.config_json if omitted
        ws_cfg = cfg.get("work_supply", {}) if isinstance(cfg.get("work_supply"), dict) else {}
        eff_seed = root_seed or str(ws_cfg.get("root_seed") or "pgcompany-seed-v1")
        raw_origin = ws_cfg.get("series_origin")
        eff_origin = (
            series_origin
            if series_origin is not None
            else (datetime.fromisoformat(str(raw_origin)) if raw_origin else sim_clock)
        )
        eff_holidays: list[date] = list(org_holidays)
        if not eff_holidays and isinstance(ws_cfg.get("org_holidays"), list):
            eff_holidays = [date.fromisoformat(str(d)) for d in ws_cfg["org_holidays"]]

        eff_flows: tuple[ArrivalFlowSpec, ...]
        if arrival_flows is not None:
            eff_flows = tuple(arrival_flows)
        elif isinstance(ws_cfg.get("arrival_flows"), list):
            eff_flows = tuple(
                ArrivalFlowSpec.model_validate(item) for item in ws_cfg["arrival_flows"]
            )
        else:
            eff_flows = ()

        actor_scheds = bootstrap_repo.fetch_actor_work_schedules(
            cur, company_id=company_id, only_active=True
        )
        actor_clocks = {
            aid: ActorLocalClock.from_work_schedule_json(
                ws_json, default_timezone=tz_name, org_holidays=eff_holidays
            )
            for aid, (tz_name, ws_json) in actor_scheds.items()
        }

        eff_routines: list[RoutineBootstrapSpec] = []
        if routines is not None:
            eff_routines = list(routines)
        else:
            db_routines = bootstrap_repo.list_obligations_by_kind(
                cur, company_id=company_id, kinds=("routine",), states=("open", "waiting")
            )
            for entry in db_routines:
                cad_raw = entry.cadence.get("spec") if isinstance(entry.cadence, dict) else None
                cad_spec = (
                    RoutineCadenceSpec.model_validate(cad_raw)
                    if isinstance(cad_raw, dict)
                    else RoutineCadenceSpec()
                )
                eff_routines.append(
                    RoutineBootstrapSpec(
                        obligation_id=entry.obligation_id,
                        owner_id=entry.owner_id,
                        requester_id=entry.requester_id,
                        source_entity_id=entry.source_entity_id,
                        required_artifact=entry.required_artifact or entry.obligation_id,
                        cadence=cad_spec,
                    )
                )

        new_routines = schedule_routine_triggers(
            cur,
            company_id=company_id,
            worker_epoch=worker_epoch,
            routines=eff_routines,
            actor_clocks=actor_clocks,
            window_start=sim_clock,
            window_end=horizon_end,
            series_origin=eff_origin,
        )
        new_arrivals = schedule_arrival_flows(
            cur,
            company_id=company_id,
            worker_epoch=worker_epoch,
            flows=eff_flows,
            root_seed=eff_seed,
            series_origin=eff_origin,
            window_start=sim_clock,
            window_end=horizon_end,
        )

        # Expire any already-past-deadline arrival task obligations cleanly via commit_command()
        expired = 0
        open_obs = bootstrap_repo.list_obligations_by_kind(
            cur, company_id=company_id, states=("open", "waiting")
        )
        for ob in open_obs:
            if (
                ob.obligation_id.startswith("ob:arrival:")
                and ob.due_at is not None
                and ob.due_at <= sim_clock
            ):
                exp_seq = expire_arrival_obligation_if_open(
                    conn,
                    company_id=company_id,
                    worker_epoch=worker_epoch,
                    obligation_id=ob.obligation_id,
                    occurred_at=sim_clock,
                )
                if exp_seq is not None:
                    expired += 1

        remaining_open = bootstrap_repo.list_obligations_by_kind(
            cur, company_id=company_id, states=("open", "waiting")
        )

    return WorkSupplyRecoverySummary(
        company_id=company_id,
        sim_clock=sim_clock,
        requeued_in_flight=requeued,
        preserved_open_obligations=len(remaining_open),
        scheduled_routine_events=len(new_routines),
        scheduled_arrival_events=len(new_arrivals),
        expired_missed_arrivals=expired,
    )


__all__ = [
    "build_routine_phase2_handler",
    "compute_company_capacity_report",
    "compute_delivery_metrics",
    "record_routine_cycle_completed",
    "recover_work_supply",
    "schedule_routine_triggers",
]
