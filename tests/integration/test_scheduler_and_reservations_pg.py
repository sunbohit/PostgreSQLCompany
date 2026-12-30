"""Live PG 17 integration tests for TC-14 virtual scheduler, queue order & tstzrange (Part 1).

Covers:
- Acceptance #1: scrambled enqueue + reverse-latency async proposals -> strict total order +
  16h overnight 0ms jump;
- P1-2 regression: same-timestamp ``phase=1`` enqueuing ``phase=0`` while ``phase=2`` is pending
  dynamically drains ``MIN(phase)`` (``0 -> 2``) with zero ``BarrierOrderingError``;
- P1-5a regression: cross-timezone equivalent timestamps (UTC vs UTC+8) replay idempotently;
- Acceptance #3 + P1-1 regression: ``[start, end)`` GiST adjacent/overlap, audited
  ``cancel_future_reservations()`` advancing ``commit_seq`` so historical ``fork_company()``
  retains 100% active reservations, idempotent ``command_id`` retry, past-reservation no-op,
  and long-action ``scheduled`` + future ``phase=0`` completion split;
- Acceptance #5: crash-restart zero replay, surviving reservations, stale-epoch fencing, and
  past-clock enqueue rejection.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import psycopg
import pytest
from tests.acceptance.golden_fixture import build_meridian_company

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import CommandConflictError, StaleEpochError
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    PHASE_DELIVERY,
    PHASE_EXTERNAL,
    BarrierDecisionContext,
    ClockRegressionError,
    SimEvent,
    SimEventConflictError,
)
from pgcompany.contracts.tools import ERR_RESERVATION_CONFLICT, ERR_VERSION_CONFLICT
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.domains import build_default_registry
from pgcompany.kernel.reservations import (
    cancel_future_reservations,
    is_resource_available,
)
from pgcompany.simulation.barrier import StubBarrierDecider
from pgcompany.simulation.scheduler import DiscreteEventScheduler
from pgcompany.store import sim_queue_repo
from pgcompany.store.snapshot_fork import fork_company

T1400 = datetime(2026, 9, 21, 14, 0, tzinfo=UTC)


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    return _open


def _seed_running_meridian(
    db_cfg: DatabaseConfig, *, sim_clock: datetime, horizon_end: datetime
) -> uuid.UUID:
    dom_reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        info = build_meridian_company(conn, registry=dom_reg, max_step=8)
    with (
        psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
        dconn.cursor() as cur,
    ):
        cur.execute("DELETE FROM sim_event_queue WHERE company_id = %s", (info.company_id,))
        cur.execute(
            "UPDATE companies SET sim_clock = %s, horizon_end = %s, next_event_seq = 0 "
            "WHERE company_id = %s",
            (sim_clock, horizon_end, info.company_id),
        )
    return info.company_id


@pytest.mark.pg_integration
def test_acceptance_1_out_of_order_enqueue_async_arrival_and_cross_tz_idempotency(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    dom_reg = build_default_registry()
    t_early = T1400
    t_barrier = T1400 + timedelta(minutes=30)
    t_next_morning = T1400 + timedelta(hours=16)
    cid = _seed_running_meridian(
        db_cfg, sim_clock=T1400, horizon_end=t_next_morning + timedelta(hours=2)
    )

    try:
        trace: list[str] = []
        seq3_done = asyncio.Event()
        seq2_done = asyncio.Event()

        async def _reverse_arrival_decider(ctx: BarrierDecisionContext) -> ActionProposal:
            tok = ctx.event.dedup_token
            if tok == "p1:seq3":
                seq3_done.set()
                return ActionProposal.tool_call(
                    "send_message",
                    {
                        "recipients": ["actor:priya"],
                        "subject": "Seq3 note",
                        "body": "Sent from seq=3",
                    },
                )
            if tok == "p1:seq2":
                await seq3_done.wait()
                seq2_done.set()
                return ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:meridian_plan",
                        "title": "Meridian Plan",
                        "body": "Seq2 losing edit",
                    },
                )
            if tok == "p1:seq1":
                await seq2_done.wait()
                return ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:meridian_plan",
                        "title": "Meridian Plan",
                        "body": "Seq1 authoritative edit",
                    },
                )
            return ActionProposal.wait("no_actionable_work", content_text=f"quiet:{tok}")

        def _p0_handler(_cf: Any, ev: SimEvent, _epoch: int) -> None:
            trace.append(f"p0:{ev.dedup_token}:seq={ev.reserved_seq}")

        def _p2_handler(_cf: Any, ev: SimEvent, _epoch: int) -> None:
            trace.append(f"p2:{ev.dedup_token}:seq={ev.reserved_seq}")

        sched = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_reverse_arrival_decider),
            phase0_handlers={"*": _p0_handler},
            phase2_handlers={"*": _p2_handler},
        )

        # Insert events deliberately OUT OF ORDER (timestamps, phases, and explicit reserved_seq!)
        sched.enqueue_event(
            scheduled_time=t_next_morning,
            phase=PHASE_DELIVERY,
            event_kind="morning_bell",
            dedup_token="morning:1",
            reserved_seq=20,
        )
        sched.enqueue_event(
            scheduled_time=t_barrier,
            phase=PHASE_EXTERNAL,
            event_kind="ext_arrival",
            dedup_token="p2:ext_b",
            reserved_seq=12,
        )
        sched.enqueue_event(
            scheduled_time=t_barrier,
            phase=PHASE_DECISION,
            event_kind="actor_turn",
            actor_id="actor:daniel",
            dedup_token="p1:seq3",
            reserved_seq=9,
        )
        sched.enqueue_event(
            scheduled_time=t_barrier,
            phase=PHASE_DELIVERY,
            event_kind="delivery",
            dedup_token="p0:deliv_b",
            reserved_seq=6,
        )
        sched.enqueue_event(
            scheduled_time=t_barrier,
            phase=PHASE_DECISION,
            event_kind="actor_turn",
            actor_id="actor:priya",
            dedup_token="p1:seq2",
            reserved_seq=8,
        )
        sched.enqueue_event(
            scheduled_time=t_early,
            phase=PHASE_DELIVERY,
            event_kind="early_tick",
            dedup_token="early:0",
            reserved_seq=1,
        )
        sched.enqueue_event(
            scheduled_time=t_barrier,
            phase=PHASE_DELIVERY,
            event_kind="delivery",
            dedup_token="p0:deliv_a",
            reserved_seq=5,
        )
        sched.enqueue_event(
            scheduled_time=t_barrier,
            phase=PHASE_DECISION,
            event_kind="actor_turn",
            actor_id="actor:maya",
            dedup_token="p1:seq1",
            reserved_seq=7,
        )
        sched.enqueue_event(
            scheduled_time=t_barrier,
            phase=PHASE_EXTERNAL,
            event_kind="ext_arrival",
            dedup_token="p2:ext_a",
            reserved_seq=11,
        )

        # P1-5a: Idempotent re-enqueue using equivalent UTC+8 timestamp (22:00+08:00 == 14:00Z)!
        tz_plus_8 = timezone(timedelta(hours=8))
        replay = sched.enqueue_event(
            scheduled_time=t_early.astimezone(tz_plus_8),
            phase=PHASE_DELIVERY,
            event_kind="early_tick",
            dedup_token="early:0",
        )
        assert replay.replayed is True
        with pytest.raises(SimEventConflictError):
            sched.enqueue_event(
                scheduled_time=t_early,
                phase=PHASE_DELIVERY,
                event_kind="different_kind",
                dedup_token="early:0",
            )

        t_wall_start = time.perf_counter()
        run_res = asyncio.run(sched.run_until())
        wall_elapsed = time.perf_counter() - t_wall_start

        assert run_res.stop_reason == "queue_empty"
        assert run_res.timestamps_processed == 3
        assert run_res.end_clock == t_next_morning
        assert wall_elapsed < 5.0

        assert trace == [
            "p0:early:0:seq=1",
            "p0:p0:deliv_a:seq=5",
            "p0:p0:deliv_b:seq=6",
            "p2:p2:ext_a:seq=11",
            "p2:p2:ext_b:seq=12",
            "p0:morning:1:seq=20",
        ]

        barrier_step = run_res.steps[1]
        committed = barrier_step.decision_outcomes[0].committed_records
        assert [c.reserved_seq for c in committed] == [7, 8, 9]
        assert committed[0].status == "committed"
        assert committed[1].status == "rejected"
        assert committed[1].error_code == ERR_VERSION_CONFLICT
        assert committed[2].status == "committed"

        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as cur,
        ):
            cur.execute(
                "SELECT body_text FROM entity_versions "
                "WHERE company_id = %s AND entity_id = 'doc:meridian_plan' "
                "AND superseded_seq IS NULL",
                (cid,),
            )
            assert cur.fetchone() == ("Seq1 authoritative edit",)
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_p1_2_same_timestamp_phase1_spawning_phase0_drains_min_phase_before_phase2(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-2 regression: if phase=1 spawns a same-T phase=0 event while phase=2 is pending,
    the scheduler dynamically drains phase=0 BEFORE phase=2 with zero BarrierOrderingError."""
    dom_reg = build_default_registry()
    cid = _seed_running_meridian(db_cfg, sim_clock=T1400, horizon_end=T1400 + timedelta(hours=1))

    try:
        order: list[str] = []
        cf = _conn_factory(db_cfg.pooled_dsn)

        def _decider(ctx: BarrierDecisionContext) -> ActionProposal:
            order.append(f"p1:{ctx.event.dedup_token}")
            # Enqueue an immediate same-timestamp phase=0 delivery while phase=2 is still pending!
            with cf() as conn, conn.transaction(), conn.cursor() as cur:
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=ctx.barrier_time,
                    phase=PHASE_DELIVERY,
                    event_kind="immediate_delivery",
                    dedup_token="p0:spawned_by_p1",
                )
            return ActionProposal.wait("no_actionable_work")

        sched = DiscreteEventScheduler(
            conn_factory=cf,
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_decider),
            phase0_handlers={"*": lambda _cf, ev, _ep: order.append(f"p0:{ev.dedup_token}")},
            phase2_handlers={"*": lambda _cf, ev, _ep: order.append(f"p2:{ev.dedup_token}")},
        )
        sched.enqueue_event(
            scheduled_time=T1400,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:maya",
            dedup_token="turn:maya",
        )
        sched.enqueue_event(
            scheduled_time=T1400,
            phase=PHASE_EXTERNAL,
            event_kind="ext_arrival",
            dedup_token="ext:pending",
        )

        step = asyncio.run(sched.step_next_timestamp())
        assert step is not None
        assert order == ["p1:turn:maya", "p0:p0:spawned_by_p1", "p2:ext:pending"]
        assert [e.dedup_token for e in step.delivered_events] == ["p0:spawned_by_p1"]
        assert [e.dedup_token for e in step.external_events] == ["ext:pending"]
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_acceptance_3_tstzrange_audited_cancel_preserves_historical_fork_and_long_action_split(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    dom_reg = build_default_registry()
    t1400 = T1400
    t1430 = t1400 + timedelta(minutes=30)
    t1431 = t1400 + timedelta(minutes=31)
    t1500 = t1400 + timedelta(minutes=60)
    t1530 = t1400 + timedelta(minutes=90)
    cid = _seed_running_meridian(db_cfg, sim_clock=t1400, horizon_end=t1530 + timedelta(hours=1))
    forked_cid: uuid.UUID | None = None

    try:
        completed_phase0_tokens: list[str] = []

        def _decider(ctx: BarrierDecisionContext) -> ActionProposal:
            tok = ctx.event.dedup_token
            if tok == "book:1400_1430":
                return ActionProposal.tool_call(
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:slot_a",
                        "title": "Slot A",
                        "agenda": "Agenda A",
                        "start_at": t1400.isoformat(),
                        "end_at": t1430.isoformat(),
                        "attendees": ["actor:maya"],
                        "room_id": "room:alpha",
                    },
                )
            if tok == "book:1430_1500_adjacent":
                return ActionProposal.tool_call(
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:slot_b",
                        "title": "Slot B Adjacent",
                        "agenda": "Agenda B",
                        "start_at": t1430.isoformat(),
                        "end_at": t1500.isoformat(),
                        "attendees": ["actor:maya"],
                        "room_id": "room:alpha",
                    },
                )
            if tok == "book:1400_1431_overlap":
                return ActionProposal.tool_call(
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:overlap_bad",
                        "title": "Overlapping 1 min",
                        "agenda": "Should be rejected by GiST",
                        "start_at": t1400.isoformat(),
                        "end_at": t1431.isoformat(),
                        "attendees": ["actor:priya"],
                        "room_id": "room:alpha",
                    },
                )
            if tok == "book:1500_1530_to_cancel":
                return ActionProposal.tool_call(
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:cancellable",
                        "title": "Cancellable Meeting",
                        "agenda": "Will cancel and rebook",
                        "start_at": t1500.isoformat(),
                        "end_at": t1530.isoformat(),
                        "attendees": ["actor:maya"],
                        "room_id": "room:alpha",
                    },
                )
            if tok == "book:1500_1530_rebook":
                return ActionProposal.tool_call(
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:rebooked",
                        "title": "Rebooked 15:00-15:30",
                        "agenda": "Succeeds after cancellation",
                        "start_at": t1500.isoformat(),
                        "end_at": t1530.isoformat(),
                        "attendees": ["actor:maya"],
                        "room_id": "room:alpha",
                    },
                )
            if tok == "wakeup:complete:mtg:slot_a":
                return ActionProposal.tool_call(
                    "complete_meeting",
                    {
                        "meeting_id": "mtg:slot_a",
                        "minutes_body": "Slot A completed cleanly at 14:30.",
                    },
                )
            return ActionProposal.wait("no_actionable_work")

        def _on_meeting_completed(cf: Any, ev: SimEvent, epoch: int) -> None:
            completed_phase0_tokens.append(ev.dedup_token)
            if ev.payload.get("meeting_id") == "mtg:slot_a":
                with cf() as conn, conn.transaction(), conn.cursor() as cur:
                    sim_queue_repo.enqueue_sim_event(
                        cur,
                        company_id=cid,
                        worker_epoch=epoch,
                        scheduled_time=ev.scheduled_time,
                        phase=PHASE_DECISION,
                        event_kind="meeting_minutes_due",
                        actor_id="actor:maya",
                        dedup_token="wakeup:complete:mtg:slot_a",
                        payload={"summary": "Publish minutes for mtg:slot_a."},
                    )

        sched = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_decider),
            phase0_handlers={"meeting_completed": _on_meeting_completed},
        )

        for tok, actor in (
            ("book:1400_1430", "actor:maya"),
            ("book:1430_1500_adjacent", "actor:maya"),
            ("book:1400_1431_overlap", "actor:priya"),
            ("book:1500_1530_to_cancel", "actor:maya"),
        ):
            sched.enqueue_event(
                scheduled_time=t1400,
                phase=PHASE_DECISION,
                event_kind="book_slot",
                actor_id=actor,
                dedup_token=tok,
            )

        step0 = asyncio.run(sched.step_next_timestamp())
        assert step0 is not None
        by_tok = {r.dedup_token: r for r in step0.decision_outcomes[0].committed_records}
        assert by_tok["book:1400_1430"].status == "scheduled"
        assert by_tok["book:1400_1430"].scheduled_completion_time == t1430
        assert by_tok["book:1430_1500_adjacent"].status == "scheduled"
        assert by_tok["book:1400_1431_overlap"].status == "rejected"
        assert by_tok["book:1400_1431_overlap"].error_code == ERR_RESERVATION_CONFLICT
        assert by_tok["book:1500_1530_to_cancel"].status == "scheduled"
        created_seq = by_tok["book:1500_1530_to_cancel"].commit_seq
        assert created_seq is not None

        # P1-1: cancel_future_reservations() commits a strictly newer commit_seq with full audit!
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                assert not is_resource_available(
                    cur, company_id=cid, resource_id="room:alpha", start_at=t1500, end_at=t1530
                )
                cur.execute(
                    "SELECT reservation_id FROM resource_reservations "
                    "WHERE company_id = %s AND owner_event_id = 'meeting_complete:mtg:cancellable'",
                    (cid,),
                )
                cancel_ids = [uuid.UUID(str(r[0])) for r in cur.fetchall()]
                assert len(cancel_ids) == 2

            cancelled_count = cancel_future_reservations(
                conn,
                company_id=cid,
                worker_epoch=1,
                reservation_ids=cancel_ids,
                as_of=t1400,
                command_id="cmd:cancel_1500_slot",
            )
            assert cancelled_count == 2

            # Idempotent retry with same command_id returns 2 without bumping commit_seq
            assert (
                cancel_future_reservations(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    reservation_ids=cancel_ids,
                    as_of=t1400,
                    command_id="cmd:cancel_1500_slot",
                )
                == 2
            )
            # Reusing command_id with mutated as_of raises CommandConflictError
            with pytest.raises(CommandConflictError):
                cancel_future_reservations(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    reservation_ids=cancel_ids,
                    as_of=t1400 + timedelta(minutes=1),
                    command_id="cmd:cancel_1500_slot",
                )

            with conn.transaction(), conn.cursor() as cur:
                assert is_resource_available(
                    cur, company_id=cid, resource_id="room:alpha", start_at=t1500, end_at=t1530
                )
                cur.execute(
                    "SELECT created_commit_seq, cancelled_commit_seq, is_active "
                    "FROM resource_reservations "
                    "WHERE company_id = %s AND owner_event_id = 'meeting_complete:mtg:cancellable'",
                    (cid,),
                )
                res_rows = cur.fetchall()
                assert len(res_rows) == 2
                for c_seq, x_seq, active in res_rows:
                    assert c_seq == created_seq
                    assert x_seq == created_seq + 1  # Strictly newer commit_seq!
                    assert active is False

                cur.execute(
                    "SELECT event_type, commit_seq FROM events "
                    "WHERE company_id = %s AND command_id = 'cmd:cancel_1500_slot'",
                    (cid,),
                )
                assert cur.fetchone() == ("reservations_cancelled", created_seq + 1)

            # Historical fork_company(fork_snapshot_seq=created_seq) MUST preserve active bookings!
            fork_res = fork_company(
                conn,
                parent_company_id=cid,
                fork_snapshot_seq=created_seq,
                sim_clock=t1400,
            )
            forked_cid = fork_res.child_company_id
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM resource_reservations "
                    "WHERE company_id = %s "
                    "AND owner_event_id = 'meeting_complete:mtg:cancellable' "
                    "AND is_active = TRUE AND cancelled_commit_seq IS NULL",
                    (forked_cid,),
                )
                assert cur.fetchone() == (2,), (
                    "Historical fork lost active reservations after later cancellation!"
                )

        # Rebooking freed [15:00, 15:30) at 14:05 succeeds; 14:30 triggers phase=0 -> phase=1!
        sched.enqueue_event(
            scheduled_time=t1400 + timedelta(minutes=5),
            phase=PHASE_DECISION,
            event_kind="rebook",
            actor_id="actor:maya",
            dedup_token="book:1500_1530_rebook",
        )
        step_rebook = asyncio.run(sched.step_next_timestamp())
        assert step_rebook is not None
        assert step_rebook.decision_outcomes[0].committed_records[0].status == "scheduled"

        step_1430 = asyncio.run(sched.step_next_timestamp())
        assert step_1430 is not None
        assert step_1430.new_sim_clock == t1430
        assert "meeting_complete:mtg:slot_a" in completed_phase0_tokens
        assert step_1430.decision_outcomes[0].committed_records[0].status == "committed"

        # Cancelling already-elapsed reservations returns 0 WITHOUT bumping current_commit_seq!
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                seq_row = cur.fetchone()
                assert seq_row is not None
                seq_before = int(seq_row[0])
                cur.execute(
                    "SELECT reservation_id FROM resource_reservations "
                    "WHERE company_id = %s AND owner_event_id = 'meeting_complete:mtg:slot_a'",
                    (cid,),
                )
                past_ids = [uuid.UUID(str(r[0])) for r in cur.fetchall()]
            assert (
                cancel_future_reservations(
                    conn, company_id=cid, worker_epoch=1, reservation_ids=past_ids, as_of=t1430
                )
                == 0
            )
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                assert cur.fetchone() == (seq_before,)
    finally:
        if forked_cid is not None:
            company_purger(forked_cid)
        company_purger(cid)


@pytest.mark.pg_integration
def test_acceptance_5_crash_restart_no_replay_preserves_reservations_and_fencing(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    dom_reg = build_default_registry()
    t1000 = datetime(2026, 9, 22, 10, 0, tzinfo=UTC)
    t1030 = t1000 + timedelta(minutes=30)
    t1100 = t1000 + timedelta(hours=1)
    t1200 = t1000 + timedelta(hours=2)
    cid = _seed_running_meridian(db_cfg, sim_clock=t1000, horizon_end=t1200 + timedelta(hours=1))

    try:
        invocations_boot1: list[str] = []

        def _boot1_decider(ctx: BarrierDecisionContext) -> ActionProposal:
            invocations_boot1.append(ctx.event.dedup_token)
            if ctx.event.dedup_token == "ev:boot1:book":
                return ActionProposal.tool_call(
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:survives_restart",
                        "title": "Survives Restart",
                        "agenda": "Check durability",
                        "start_at": t1100.isoformat(),
                        "end_at": t1200.isoformat(),
                        "attendees": ["actor:maya"],
                        "room_id": "room:beta",
                    },
                )
            return ActionProposal.tool_call(
                "send_message",
                {
                    "recipients": ["actor:priya"],
                    "subject": "Recoverable msg",
                    "body": "Idempotent across crash",
                },
            )

        sched_boot1 = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_boot1_decider),
        )
        sched_boot1.enqueue_event(
            scheduled_time=t1000,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:maya",
            dedup_token="ev:boot1:book",
        )
        sched_boot1.enqueue_event(
            scheduled_time=t1030,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:maya",
            dedup_token="ev:boot1:crashed_mid_barrier",
        )

        step1 = asyncio.run(sched_boot1.step_next_timestamp())
        assert step1 is not None and step1.new_sim_clock == t1000
        assert invocations_boot1 == ["ev:boot1:book"]

        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as cur,
        ):
            cur.execute(
                "UPDATE sim_event_queue SET status = 'in_flight' "
                "WHERE company_id = %s AND dedup_token = 'ev:boot1:crashed_mid_barrier'",
                (cid,),
            )
            cur.execute(
                "UPDATE companies SET sim_clock = %s, current_epoch = 2 WHERE company_id = %s",
                (t1030, cid),
            )

        with pytest.raises(StaleEpochError):
            sched_boot1.enqueue_event(
                scheduled_time=t1030,
                phase=PHASE_DELIVERY,
                event_kind="zombie_ev",
                dedup_token="zombie:1",
            )

        invocations_boot2: list[str] = []

        def _boot2_decider(ctx: BarrierDecisionContext) -> ActionProposal:
            invocations_boot2.append(ctx.event.dedup_token)
            if ctx.event.dedup_token == "ev:boot2:overlap_check":
                return ActionProposal.tool_call(
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:overlap_after_restart",
                        "title": "Blocked by surviving reservation",
                        "agenda": "Conflict",
                        "start_at": (t1100 + timedelta(minutes=15)).isoformat(),
                        "end_at": (t1100 + timedelta(minutes=45)).isoformat(),
                        "attendees": ["actor:priya"],
                        "room_id": "room:beta",
                    },
                )
            return ActionProposal.tool_call(
                "send_message",
                {
                    "recipients": ["actor:priya"],
                    "subject": "Recovered msg",
                    "body": "Executed once on Boot 2",
                },
            )

        sched_boot2 = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=2,
            registry=dom_reg,
            decider=StubBarrierDecider(_boot2_decider),
        )
        with pytest.raises(ClockRegressionError):
            sched_boot2.enqueue_event(
                scheduled_time=t1000,
                phase=PHASE_DELIVERY,
                event_kind="past_ev",
                dedup_token="past:1",
            )

        sched_boot2.enqueue_event(
            scheduled_time=t1030 + timedelta(minutes=5),
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:priya",
            dedup_token="ev:boot2:overlap_check",
        )

        res2 = asyncio.run(sched_boot2.run_until(recover_on_start=True))
        assert "ev:boot1:book" not in invocations_boot2
        assert invocations_boot2 == ["ev:boot1:crashed_mid_barrier", "ev:boot2:overlap_check"]

        overlap_step = res2.steps[1]
        assert overlap_step.decision_outcomes[0].committed_records[0].status == "rejected"
        assert (
            overlap_step.decision_outcomes[0].committed_records[0].error_code
            == ERR_RESERVATION_CONFLICT
        )
    finally:
        company_purger(cid)
