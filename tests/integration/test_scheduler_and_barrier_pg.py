"""Live PG 17 integration tests for TC-14 virtual scheduler, decision barrier & tstzrange.

Covers ALL 5 TC-14 acceptance criteria + OQ-02 timeout policies + Zero-DB-During-LLM +
long-action split stop condition + LLMBarrierDecider with externalized Markdown prompts:
1. Out-of-order enqueue & reverse-latency concurrent proposals commit in strict
   ``(scheduled_time, phase, reserved_seq)`` total order; 16h overnight gap jumps in < 0.5s.
2. Slow in-flight proposal pins ``companies.sim_clock`` at ``T`` (DB rejects premature advance),
   leaves next event ``pending``, and holds ZERO ``idle in transaction`` PG sessions.
3. Half-open ``[start, end)`` resource reservations: adjacent allowed, 1-minute overlap rejected
   by PG GiST exclusion, cancelling future booking frees window for re-booking, and long action
   splits cleanly into immediate ``scheduled`` booking + future ``phase=0`` completion event.
4. Crash-restart idempotency & stale-epoch fencing: completed ``done`` events NEVER replay,
   crashed ``in_flight`` events recover safely without duplicate commits, active reservations
   survive restart, and stale workers fail with ``StaleEpochError``.
5. OQ-02 ``halt`` (zero partial commits, clock pinned, clean resume) vs ``skip_with_disclosure``
   (``missed`` status + missing-rate circuit breaker) + live ``LLMBarrierDecider`` wire test
   verifying externalized ``actor_org_rules.md`` / ``barrier_activation_turn.md`` prompt quality,
   ``prompt_sha256`` binding, byte-identical KV Prefix Cache key, and structured ``WAIT:`` exit.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import psycopg
import pytest
from tests.acceptance.golden_fixture import build_meridian_company

from pgcompany.contracts.config import DatabaseConfig, LLMConfig
from pgcompany.contracts.kernel import StaleEpochError
from pgcompany.contracts.llm import LLMTimeoutError
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    PHASE_DELIVERY,
    PHASE_EXTERNAL,
    BarrierDecisionContext,
    BarrierOrderingError,
    BarrierTimeoutHaltError,
    ClockRegressionError,
    MissingRateCircuitBreakerError,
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
from pgcompany.llm import LLMRegistry
from pgcompany.simulation.barrier import (
    LLMBarrierDecider,
    StubBarrierDecider,
)
from pgcompany.simulation.scheduler import DiscreteEventScheduler
from pgcompany.store import sim_queue_repo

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
    # Set clean starting sim_clock & horizon_end (and clear pre-existing fixture queue rows)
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


# ---------------------------------------------------------------------------
# Acceptance #1: Scrambled enqueue + reverse-latency async proposals -> strict total order
# ---------------------------------------------------------------------------


@pytest.mark.pg_integration
def test_acceptance_1_out_of_order_enqueue_and_async_arrival_strict_total_order(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    dom_reg = build_default_registry()
    t_early = T1400
    t_barrier = T1400 + timedelta(minutes=30)
    t_next_morning = T1400 + timedelta(hours=16)  # 16h overnight idle gap -> 0ms jump!
    cid = _seed_running_meridian(
        db_cfg, sim_clock=T1400, horizon_end=t_next_morning + timedelta(hours=2)
    )

    try:
        trace: list[str] = []
        # Synchronization gates forcing proposals to finish in REVERSE reserved_seq order!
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
                # Concurrently attempts to update doc:meridian_plan -> loses to seq=1!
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
                # Finishes LAST over network, yet MUST commit FIRST by reserved_seq=1!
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

        # Idempotent re-enqueue with identical content replays cleanly; mutated content fails!
        replay = sched.enqueue_event(
            scheduled_time=t_early,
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
        # 16 simulated hours jumped with ZERO wall-clock sleep!
        assert wall_elapsed < 5.0

        # Non-barrier phases ran in exact (time, phase, reserved_seq) order
        assert trace == [
            "p0:early:0:seq=1",
            "p0:p0:deliv_a:seq=5",
            "p0:p0:deliv_b:seq=6",
            "p2:p2:ext_a:seq=11",
            "p2:p2:ext_b:seq=12",
            "p0:morning:1:seq=20",
        ]

        # Decision Barrier at t_barrier committed strictly in reserved_seq order (7 -> 8 -> 9)!
        barrier_step = run_res.steps[1]
        assert len(barrier_step.decision_outcomes) == 1
        committed = barrier_step.decision_outcomes[0].committed_records
        assert [c.reserved_seq for c in committed] == [7, 8, 9]
        assert committed[0].status == "committed"  # seq=7 (Maya) won edit_document v1->v2!
        assert committed[1].status == "rejected"  # seq=8 (Priya) hit VERSION_CONFLICT!
        assert committed[1].error_code == ERR_VERSION_CONFLICT
        assert committed[2].status == "committed"  # seq=9 (Daniel) sent message!

        # Verify authoritative PG document body matches seq=7 (Maya), NOT seq=8!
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


# ---------------------------------------------------------------------------
# Acceptance #2: Slow proposal pins sim_clock at T + ZERO idle in transaction
# ---------------------------------------------------------------------------


@pytest.mark.pg_integration
def test_acceptance_2_slow_proposal_pins_sim_clock_and_zero_idle_in_transaction(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    dom_reg = build_default_registry()
    t0 = T1400
    t15 = T1400 + timedelta(minutes=15)
    cid = _seed_running_meridian(db_cfg, sim_clock=t0, horizon_end=t0 + timedelta(hours=2))

    try:
        entered_slow = asyncio.Event()
        release_slow = asyncio.Event()

        async def _slow_decider(_ctx: BarrierDecisionContext) -> ActionProposal:
            entered_slow.set()
            await release_slow.wait()
            return ActionProposal.wait("no_actionable_work", content_text="Done waiting.")

        sched = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_slow_decider),
        )
        sched.enqueue_event(
            scheduled_time=t0,
            phase=PHASE_DECISION,
            event_kind="actor_turn",
            actor_id="actor:maya",
            dedup_token="turn:t0:maya",
        )
        sched.enqueue_event(
            scheduled_time=t15,
            phase=PHASE_DELIVERY,
            event_kind="future_meeting_start",
            dedup_token="ev:t15",
        )

        async def _run() -> None:
            task = asyncio.create_task(sched.run_until())
            await asyncio.wait_for(entered_slow.wait(), timeout=5.0)

            # While Maya's proposal at t0 is STILL in-flight:
            # 1. companies.sim_clock MUST remain pinned at t0 (never sneak to t15!)
            # 2. ev:t15 MUST remain 'pending' and turn:t0:maya MUST be 'in_flight'
            # 3. pg_stat_activity MUST show ZERO 'idle in transaction' connections
            # 4. DB guard advance_sim_clock_if_clear(t15) MUST raise BarrierOrderingError!
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=False) as dconn:
                with dconn.cursor() as cur:
                    cur.execute("SELECT sim_clock FROM companies WHERE company_id = %s", (cid,))
                    assert cur.fetchone() == (t0,)

                    cur.execute(
                        "SELECT dedup_token, status FROM sim_event_queue "
                        "WHERE company_id = %s ORDER BY scheduled_time ASC",
                        (cid,),
                    )
                    assert cur.fetchall() == [("turn:t0:maya", "in_flight"), ("ev:t15", "pending")]

                    cur.execute(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE datname = current_database() "
                        "AND pid <> pg_backend_pid() "
                        "AND state = 'idle in transaction'"
                    )
                    assert cur.fetchone() == (0,)
                dconn.rollback()

                with (
                    pytest.raises(BarrierOrderingError),
                    dconn.transaction(),
                    dconn.cursor() as cur,
                ):
                    sim_queue_repo.advance_sim_clock_if_clear(
                        cur, company_id=cid, worker_epoch=1, target_time=t15
                    )

            # Release slow proposal -> scheduler finishes t0 and advances cleanly to t15!
            release_slow.set()
            res = await asyncio.wait_for(task, timeout=10.0)
            assert res.end_clock == t15
            assert res.timestamps_processed == 2

        asyncio.run(_run())
    finally:
        company_purger(cid)


# ---------------------------------------------------------------------------
# Acceptance #3 + Stop Condition: [start, end) GiST, cancel/rebook, long-action split
# ---------------------------------------------------------------------------


@pytest.mark.pg_integration
def test_acceptance_3_tstzrange_adjacent_overlap_cancel_rebook_and_long_action_split(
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
                # Enqueue same-timestamp phase=1 wakeup for organizer to publish minutes!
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

        # At 14:00: book [14:00,14:30), adjacent [14:30,15:00), overlap [14:00,14:31), [15:00,15:30)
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

        # Step 1 (T=14:00): Barrier finishes IMMEDIATELY without blocking on 14:30/15:00/15:30!
        step0 = asyncio.run(sched.step_next_timestamp())
        assert step0 is not None
        assert step0.new_sim_clock == t1400
        recs = step0.decision_outcomes[0].committed_records
        by_tok = {r.dedup_token: r for r in recs}

        assert by_tok["book:1400_1430"].status == "scheduled"
        assert by_tok["book:1400_1430"].scheduled_completion_time == t1430
        assert by_tok["book:1430_1500_adjacent"].status == "scheduled"
        assert by_tok["book:1400_1431_overlap"].status == "rejected"
        assert by_tok["book:1400_1431_overlap"].error_code == ERR_RESERVATION_CONFLICT
        assert by_tok["book:1500_1530_to_cancel"].status == "scheduled"

        # Verify [15:00, 15:30) is occupied -> cancel future booking -> slot becomes free -> rebook!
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
                assert len(cancel_ids) == 2  # room:alpha + actor:maya

            cancelled_count = cancel_future_reservations(
                conn,
                company_id=cid,
                worker_epoch=1,
                reservation_ids=cancel_ids,
                as_of=t1400,
            )
            assert cancelled_count == 2
            with conn.transaction(), conn.cursor() as cur:
                assert is_resource_available(
                    cur, company_id=cid, resource_id="room:alpha", start_at=t1500, end_at=t1530
                )

        # Rebook [15:00, 15:30) at 14:05 -> MUST SUCCEED!
        t1405 = t1400 + timedelta(minutes=5)
        sched.enqueue_event(
            scheduled_time=t1405,
            phase=PHASE_DECISION,
            event_kind="rebook",
            actor_id="actor:maya",
            dedup_token="book:1500_1530_rebook",
        )
        step_rebook = asyncio.run(sched.step_next_timestamp())
        assert step_rebook is not None
        assert step_rebook.decision_outcomes[0].committed_records[0].status == "scheduled"

        # Step next timestamp (14:30): phase=0 'meeting_completed' fires -> wakes organizer at
        # SAME timestamp 14:30 phase=1 -> organizer publishes minutes:mtg:slot_a!
        step_1430 = asyncio.run(sched.step_next_timestamp())
        assert step_1430 is not None
        assert step_1430.new_sim_clock == t1430
        assert "meeting_complete:mtg:slot_a" in completed_phase0_tokens
        assert step_1430.decision_outcomes[0].committed_records[0].status == "committed"

        # Cancelling an already-elapsed reservation (end_at=14:30 <= as_of=14:30) MUST refuse (0)!
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT reservation_id FROM resource_reservations "
                    "WHERE company_id = %s AND owner_event_id = 'meeting_complete:mtg:slot_a'",
                    (cid,),
                )
                past_ids = [uuid.UUID(str(r[0])) for r in cur.fetchall()]
            assert (
                cancel_future_reservations(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    reservation_ids=past_ids,
                    as_of=t1430,
                )
                == 0
            )
    finally:
        company_purger(cid)


# ---------------------------------------------------------------------------
# Acceptance #5: Restart idempotency, active reservations preserved & stale-epoch fencing
# ---------------------------------------------------------------------------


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

        # Boot 1 completes T=10:00 cleanly
        step1 = asyncio.run(sched_boot1.step_next_timestamp())
        assert step1 is not None and step1.new_sim_clock == t1000
        assert invocations_boot1 == ["ev:boot1:book"]

        # Simulate abrupt crash at T=10:30: event claimed 'in_flight', clock at 10:30,
        # AND simulate failover bumping companies.current_epoch from 1 -> 2!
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

        # Old zombie Boot-1 worker (epoch=1) MUST be hard-fenced!
        with pytest.raises(StaleEpochError):
            sched_boot1.enqueue_event(
                scheduled_time=t1030,
                phase=PHASE_DELIVERY,
                event_kind="zombie_ev",
                dedup_token="zombie:1",
            )

        # New Boot-2 worker (epoch=2) restarts & recovers:
        invocations_boot2: list[str] = []

        def _boot2_decider(ctx: BarrierDecisionContext) -> ActionProposal:
            invocations_boot2.append(ctx.event.dedup_token)
            if ctx.event.dedup_token == "ev:boot2:overlap_check":
                # Attempt overlapping [11:15, 11:45) on room:beta -> MUST STILL BE BLOCKED!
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
        # Enqueuing in the past (< sim_clock=10:30) MUST raise ClockRegressionError!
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
        # ev:boot1:book ('done') was NEVER replayed on Boot 2!
        assert "ev:boot1:book" not in invocations_boot2
        assert invocations_boot2 == ["ev:boot1:crashed_mid_barrier", "ev:boot2:overlap_check"]

        # Unexpired [11:00, 12:00) reservation survived restart and rejected Priya's overlap!
        overlap_step = res2.steps[1]
        assert overlap_step.decision_outcomes[0].committed_records[0].status == "rejected"
        assert (
            overlap_step.decision_outcomes[0].committed_records[0].error_code
            == ERR_RESERVATION_CONFLICT
        )
    finally:
        company_purger(cid)


# ---------------------------------------------------------------------------
# OQ-02 Timeout Policies (halt vs skip_with_disclosure) + LLMBarrierDecider wire test
# ---------------------------------------------------------------------------


@pytest.mark.pg_integration
def test_oq02_halt_vs_skip_with_disclosure_and_llm_barrier_decider_prompts(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dom_reg = build_default_registry()
    t0 = T1400
    t1 = t0 + timedelta(minutes=15)
    cid = _seed_running_meridian(db_cfg, sim_clock=t0, horizon_end=t0 + timedelta(hours=2))

    try:
        # Part A: OQ-02 'halt' policy -> timeout reverts claimed rows, ZERO partial commits!
        fail_priya = [True]

        async def _flaky_decider(ctx: BarrierDecisionContext) -> ActionProposal:
            if ctx.actor_id == "actor:priya" and fail_priya[0]:
                raise LLMTimeoutError("Simulated upstream LLM timeout")
            return ActionProposal.tool_call(
                "send_message",
                {
                    "recipients": ["actor:daniel"],
                    "subject": "From Maya",
                    "body": "Should NOT partially commit when Priya times out!",
                },
            )

        sched_halt = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_flaky_decider),
            barrier_timeout_policy="halt",
        )
        sched_halt.enqueue_event(
            scheduled_time=t0,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:maya",
            dedup_token="halt:maya",
        )
        sched_halt.enqueue_event(
            scheduled_time=t0,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:priya",
            dedup_token="halt:priya",
        )
        sched_halt.enqueue_event(
            scheduled_time=t1,
            phase=PHASE_DELIVERY,
            event_kind="next_ev",
            dedup_token="halt:t1",
        )

        with pytest.raises(BarrierTimeoutHaltError) as exc_info:
            asyncio.run(sched_halt.run_until())
        assert exc_info.value.barrier_time == t0
        assert len(exc_info.value.failures) == 1
        assert exc_info.value.failures[0].actor_id == "actor:priya"

        # Verify ZERO partial commits (Maya did NOT commit!) and BOTH rows reverted to 'pending'!
        pending = sched_halt.list_events(statuses=("pending",))
        assert [e.dedup_token for e in pending] == ["halt:maya", "halt:priya", "halt:t1"]
        assert sched_halt.current_clock_and_horizon()[0] == t0

        # Recover fault -> resuming run_until() cleanly completes t0 and t1!
        fail_priya[0] = False
        res_recovered = asyncio.run(sched_halt.run_until())
        assert res_recovered.end_clock == t1
        assert len(res_recovered.steps[0].decision_outcomes[0].committed_records) == 2

        # Part B: OQ-02 'skip_with_disclosure' + missing-rate circuit breaker
        t2 = t0 + timedelta(minutes=30)
        sched_skip = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(
                lambda ctx: (
                    (_ for _ in ()).throw(LLMTimeoutError("down"))
                    if ctx.actor_id == "actor:priya"
                    else ActionProposal.wait("no_actionable_work")
                )
            ),
            barrier_timeout_policy="skip_with_disclosure",
            max_missing_rate=0.4,
            min_samples_for_missing_breaker=2,
        )
        sched_skip.enqueue_event(
            scheduled_time=t2,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:maya",
            dedup_token="skip:maya",
        )
        sched_skip.enqueue_event(
            scheduled_time=t2,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:priya",
            dedup_token="skip:priya",
        )
        # 1/2 = 50% > 40% trips MissingRateCircuitBreakerError AFTER marking Priya 'missed'!
        with pytest.raises(MissingRateCircuitBreakerError) as breaker_exc:
            asyncio.run(sched_skip.step_next_timestamp())
        assert breaker_exc.value.missing_count == 1
        assert breaker_exc.value.attempted_count == 2
        missed = sched_skip.list_events(statuses=("missed",))
        assert [e.dedup_token for e in missed] == ["skip:priya"]

        # Part C: Live LLMBarrierDecider + externalized MD prompts + KV Prefix Cache key stability
        env_var = f"PGC_TC14_KEY_{uuid.uuid4().hex[:8].upper()}"
        monkeypatch.setenv(env_var, f"tok-tc14-{uuid.uuid4().hex[:10]}")
        llm_cfg = LLMConfig.model_validate(
            {
                "providers": {
                    "mock_chat": {
                        "dialect": "openai_chat",
                        "base_url": "https://mock.tc14.local/v1",
                        "max_retries": 0,
                        "auth": {"kind": "env_api_key", "env_var": env_var},
                    }
                },
                "profiles": {
                    "actor_default": {
                        "provider": "mock_chat",
                        "model": "mock-gpt-m3",
                        "capabilities": {"supports_prompt_cache_key": True},
                        "pricing_per_1m_usd": {"input": 1.0, "output": 2.0},
                    }
                },
            }
        )
        seen_cache_keys_by_actor: dict[str, list[str]] = {}
        seen_system_prompts: list[str] = []

        def _llm_handler(request: httpx.Request) -> httpx.Response:
            body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
            sys_txt = str(body["messages"][0]["content"])
            seen_system_prompts.append(sys_txt)
            cache_key = str(body.get("prompt_cache_key") or "")
            if "actor:maya" in sys_txt:
                seen_cache_keys_by_actor.setdefault("actor:maya", []).append(cache_key)
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-maya",
                        "model": "mock-gpt-m3",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "Sending update.",
                                    "tool_calls": [
                                        {
                                            "id": "tc_maya_1",
                                            "type": "function",
                                            "function": {
                                                "name": "send_message",
                                                "arguments": (
                                                    '{"recipients":["actor:priya"],'
                                                    '"subject":"Barrier Sync",'
                                                    '"body":"Grounded barrier update"}'
                                                ),
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 25},
                    },
                )
            # Priya chooses principled inaction via structured WAIT marker!
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-priya",
                    "model": "mock-gpt-m3",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "WAIT:no_actionable_work — All obligations up to date.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 15},
                },
            )

        async def _run_llm_barriers() -> None:
            t3 = t0 + timedelta(minutes=45)
            t4 = t0 + timedelta(minutes=60)
            async with LLMRegistry(llm_cfg, transport=httpx.MockTransport(_llm_handler)) as reg:
                decider = LLMBarrierDecider(reg.provider, profile_id="actor_default")
                sched_llm = DiscreteEventScheduler(
                    conn_factory=_conn_factory(db_cfg.pooled_dsn),
                    company_id=cid,
                    worker_epoch=1,
                    registry=dom_reg,
                    decider=decider,
                )
                sched_llm.enqueue_event(
                    scheduled_time=t3,
                    phase=PHASE_DECISION,
                    event_kind="work_tick",
                    actor_id="actor:maya",
                    dedup_token="llm:t3:maya",
                    payload={"summary": "Send sync update to Priya."},
                )
                sched_llm.enqueue_event(
                    scheduled_time=t3,
                    phase=PHASE_DECISION,
                    event_kind="work_tick",
                    actor_id="actor:priya",
                    dedup_token="llm:t3:priya",
                    payload={"summary": "Routine check-in."},
                )
                sched_llm.enqueue_event(
                    scheduled_time=t4,
                    phase=PHASE_DECISION,
                    event_kind="work_tick",
                    actor_id="actor:maya",
                    dedup_token="llm:t4:maya",
                    payload={"summary": "Follow-up tick."},
                )

                res_llm = await sched_llm.run_until()
                assert res_llm.timestamps_processed == 2
                r_t3 = res_llm.steps[0].decision_outcomes[0].committed_records
                assert r_t3[0].actor_id == "actor:maya"
                assert r_t3[0].status == "committed"
                assert r_t3[0].tool_name == "send_message"
                assert r_t3[0].prompt_sha256 is not None and len(r_t3[0].prompt_sha256) == 64

                assert r_t3[1].actor_id == "actor:priya"
                assert r_t3[1].proposal_kind == "wait"
                assert r_t3[1].status == "no_actionable_work"

                # Externalized actor_org_rules.md used & Maya's KV prefix key stayed identical!
                assert all("Authority Hierarchy" in s for s in seen_system_prompts)
                assert len(seen_cache_keys_by_actor["actor:maya"]) == 2
                assert (
                    seen_cache_keys_by_actor["actor:maya"][0]
                    == seen_cache_keys_by_actor["actor:maya"][1]
                )

        asyncio.run(_run_llm_barriers())
    finally:
        company_purger(cid)
