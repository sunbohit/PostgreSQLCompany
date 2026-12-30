"""Live PG 17 integration tests for TC-14 DecisionBarrier, OQ-02 & LLMBarrierDecider (Part 2).

Covers:
- Acceptance #2: slow in-flight proposal pins ``sim_clock`` at ``T``, holds ZERO
  ``idle in transaction`` PG sessions, and rejects premature clock advance;
- P1-4 regression:
  - ``claim_due_phase_batch()`` refuses slip-past when same ``(T, phase)`` has ``in_flight``;
  - ``step_next_timestamp()`` surfaces explicit unrecovered ``in_flight`` error guidance;
  - Phase-1 exception (unknown ghost actor) atomically rolls back ALL claimed rows (zero orphan
    ``in_flight``);
- P1-5b regression: same-actor sequential multi-tool chaining
  ``[publish_document, update_document_acl]`` succeeds in one barrier without breaking
  cross-actor ``VERSION_CONFLICT`` isolation;
- P1-3 + OQ-02 regression:
  - ``halt`` rollback leaves ZERO partial DB commits AND ZERO phantom history in
    ``LLMBarrierDecider``;
  - ``skip_with_disclosure`` marks timed-out events ``missed`` and trips missing-rate breaker;
  - ``LLMBarrierDecider`` executes in-barrier read-before-write (``max_read_rounds=2``) AND
    propagates Phase-3 ``read_record`` / conflict receipts into subsequent turns while preserving
    byte-identical KV Prefix Cache keys and structured ``WAIT:`` exits.
"""

from __future__ import annotations

import asyncio
import json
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
from pgcompany.contracts.llm import LLMTimeoutError
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    PHASE_DELIVERY,
    BarrierDecisionContext,
    BarrierOrderingError,
    BarrierTimeoutHaltError,
    MissingRateCircuitBreakerError,
)
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.domains import build_default_registry
from pgcompany.llm import LLMRegistry
from pgcompany.simulation.barrier import LLMBarrierDecider, StubBarrierDecider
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


def _build_mock_chat_cfg(env_var: str) -> LLMConfig:
    return LLMConfig.model_validate(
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

            release_slow.set()
            res = await asyncio.wait_for(task, timeout=10.0)
            assert res.end_clock == t15
            assert res.timestamps_processed == 2

        asyncio.run(_run())
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_p1_4_and_p1_5b_anti_slip_atomic_phase1_rollback_and_same_actor_tool_chain(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verifies:
    1. P1-4a: same (T, phase) already having an 'in_flight' row blocks slip-past claiming &
       produces explicit recovery guidance in step_next_timestamp();
    2. P1-4b: ghost actor during Phase 1 atomically rolls back ALL claimed rows (zero orphan
       'in_flight' rows left behind);
    3. P1-5b: same actor's sequential multi-tool proposal [publish_document, update_document_acl]
       chains actor_observed_seq so the 2nd tool sees the newly created document!"""
    dom_reg = build_default_registry()
    t0 = T1400
    t1 = t0 + timedelta(minutes=10)
    cid = _seed_running_meridian(db_cfg, sim_clock=t0, horizon_end=t0 + timedelta(hours=2))

    try:
        # --- P1-4b: Ghost actor in Phase 1 atomically rolls back valid sibling event ---
        sched_ghost = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(lambda _ctx: ActionProposal.wait("no_actionable_work")),
        )
        sched_ghost.enqueue_event(
            scheduled_time=t0,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:maya",
            dedup_token="ok:maya",
        )
        sched_ghost.enqueue_event(
            scheduled_time=t0,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:nonexistent_ghost",
            dedup_token="bad:ghost",
        )
        with pytest.raises(ValueError, match="does not exist"):
            asyncio.run(sched_ghost.step_next_timestamp())

        # ZERO orphan 'in_flight' rows: both rows rolled back to 'pending'!
        rows_after_ghost = [(e.dedup_token, e.status) for e in sched_ghost.list_events()]
        assert rows_after_ghost == [("ok:maya", "pending"), ("bad:ghost", "pending")]

        # Remove ghost row and test P1-4a anti-slip guard on same (T, phase)
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as cur,
        ):
            cur.execute(
                "DELETE FROM sim_event_queue WHERE company_id = %s AND dedup_token = 'bad:ghost'",
                (cid,),
            )
            cur.execute(
                "UPDATE sim_event_queue SET status = 'in_flight' "
                "WHERE company_id = %s AND dedup_token = 'ok:maya'",
                (cid,),
            )

        sched_ghost.enqueue_event(
            scheduled_time=t0,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:priya",
            dedup_token="slip:priya",
        )
        # Direct claim_due_phase_batch MUST refuse slip-past on same (t0, phase=1)!
        with (
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn,
            pytest.raises(BarrierOrderingError, match="in_flight"),
            conn.transaction(),
            conn.cursor() as cur,
        ):
            sim_queue_repo.claim_due_phase_batch(
                cur, company_id=cid, worker_epoch=1, scheduled_time=t0, phase=PHASE_DECISION
            )

        # step_next_timestamp() MUST report unrecovered 'in_flight' clearly (not phase=2 noise)
        with pytest.raises(BarrierOrderingError, match="recover_in_flight"):
            asyncio.run(sched_ghost.step_next_timestamp())

        # Recover & drain t0 cleanly
        assert sched_ghost.recover_in_flight() == 1
        assert asyncio.run(sched_ghost.step_next_timestamp()) is not None

        # --- P1-5b: Same-actor sequential multi-tool chaining at t1 ---
        def _chain_decider(_ctx: BarrierDecisionContext) -> tuple[ActionProposal, ...]:
            return (
                ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:chain_x",
                        "title": "Chained Draft",
                        "body": "Initial private draft created in step 0.",
                        "visibility": "private",
                    },
                ),
                ActionProposal.tool_call(
                    "update_document_acl",
                    {
                        "entity_id": "doc:chain_x",
                        "visibility": "internal",
                    },
                ),
            )

        sched_chain = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_chain_decider),
        )
        sched_chain.enqueue_event(
            scheduled_time=t1,
            phase=PHASE_DECISION,
            event_kind="chain_turn",
            actor_id="actor:maya",
            dedup_token="chain:maya",
        )
        step_chain = asyncio.run(sched_chain.step_next_timestamp())
        assert step_chain is not None
        recs = step_chain.decision_outcomes[0].committed_records
        assert [(r.tool_name, r.status, r.error_code) for r in recs] == [
            ("publish_document", "committed", None),
            ("update_document_acl", "committed", None),
        ]
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_p1_3_and_oq02_halt_zero_phantom_history_read_then_write_and_receipt_feedback(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies P1-3 & OQ-02 end-to-end on real PG 17:
    1. OQ-02 'halt' with LLMBarrierDecider: when Priya times out at t0, Maya's DB writes do NOT
       partially commit AND Maya's LLMBarrierDecider history has ZERO phantom entries on retry!
    2. In-barrier read-before-write (max_read_rounds=2): Maya calls read_record("doc:long_spec"),
       receives TAIL_ONLY_MARKER_7711 via short READ ONLY runner (zero DB held during LLM), and
       immediately sends a grounded message quoting TAIL_ONLY_MARKER_7711 in the SAME barrier!
    3. Phase-3 receipt feedback (max_read_rounds=0): when read_record runs in Phase 3, the next
       activation faithfully receives TAIL_ONLY_MARKER_7711 in its dialog history!
    4. OQ-02 'skip_with_disclosure' marks failed event 'missed' & trips missing-rate breaker."""
    dom_reg = build_default_registry()
    t0 = T1400
    t1 = t0 + timedelta(minutes=15)
    t2 = t0 + timedelta(minutes=30)
    t3 = t0 + timedelta(minutes=45)
    t4 = t0 + timedelta(minutes=60)
    cid = _seed_running_meridian(db_cfg, sim_clock=t0, horizon_end=t0 + timedelta(hours=3))

    try:
        # Seed two long documents whose key facts sit strictly beyond summary_snippet (240 chars):
        # doc:long_spec for Part A (in-barrier read) & doc:long_spec_phase3 for Part B (Phase-3).
        long_body = (
            "Background context padding for Meridian spec. " * 12
        ) + "TAIL_ONLY_MARKER_7711"
        long_body_p3 = (
            "Secondary long appendix padding for Phase-3 check. " * 12
        ) + "PHASE3_ONLY_TAIL_MARKER_8892"
        sched_seed = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(
                lambda _ctx: (
                    ActionProposal.tool_call(
                        "publish_document",
                        {
                            "entity_id": "doc:long_spec",
                            "title": "Long Spec",
                            "body": long_body,
                            "visibility": "internal",
                        },
                    ),
                    ActionProposal.tool_call(
                        "publish_document",
                        {
                            "entity_id": "doc:long_spec_phase3",
                            "title": "Long Spec Appendix",
                            "body": long_body_p3,
                            "visibility": "internal",
                        },
                    ),
                )
            ),
        )
        sched_seed.enqueue_event(
            scheduled_time=t0,
            phase=PHASE_DECISION,
            event_kind="seed_long_doc",
            actor_id="actor:maya",
            dedup_token="seed:long_spec",
        )
        assert asyncio.run(sched_seed.step_next_timestamp()) is not None

        env_var = f"PGC_TC14_HARDEN_{uuid.uuid4().hex[:8].upper()}"
        monkeypatch.setenv(env_var, f"tok-tc14-{uuid.uuid4().hex[:10]}")
        llm_cfg = _build_mock_chat_cfg(env_var)

        # --- Part A: halt rollback leaves ZERO phantom history + in-barrier read-then-write ---
        priya_should_timeout = [True]
        maya_request_snapshots: list[list[dict[str, Any]]] = []
        maya_cache_keys: list[str] = []

        def _handler_a(request: httpx.Request) -> httpx.Response:
            body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
            msgs: list[dict[str, Any]] = body["messages"]
            sys_txt = str(msgs[0]["content"])
            if "actor:priya" in sys_txt:
                if priya_should_timeout[0]:
                    raise httpx.ReadTimeout("Simulated Priya timeout at t1")
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-priya-ok",
                        "model": "mock-gpt-m3",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "WAIT:no_actionable_work — Up to date.",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
                    },
                )

            # Maya: capture full messages sent to verify ZERO phantom history & read-then-write!
            maya_request_snapshots.append(msgs)
            maya_cache_keys.append(str(body.get("prompt_cache_key") or ""))
            full_prompt_blob = json.dumps(msgs, ensure_ascii=False)
            if "TAIL_ONLY_MARKER_7711" not in full_prompt_blob:
                # Round 1: read full doc:long_spec first (obeying barrier_activation_turn.md #1!)
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-maya-read",
                        "model": "mock-gpt-m3",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "Reading doc:long_spec first.",
                                    "tool_calls": [
                                        {
                                            "id": "tc_read_1",
                                            "type": "function",
                                            "function": {
                                                "name": "read_record",
                                                "arguments": '{"entity_id":"doc:long_spec"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 20},
                    },
                )
            # Round 2 (same barrier!): saw TAIL_ONLY_MARKER_7711 -> sends grounded message!
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-maya-send",
                    "model": "mock-gpt-m3",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Sending verified summary.",
                                "tool_calls": [
                                    {
                                        "id": "tc_send_1",
                                        "type": "function",
                                        "function": {
                                            "name": "send_message",
                                            "arguments": (
                                                '{"recipients":["actor:priya"],'
                                                '"subject":"Verified Spec",'
                                                '"body":"Confirmed TAIL_ONLY_MARKER_7711"}'
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 25},
                },
            )

        async def _run_part_a() -> None:
            async with LLMRegistry(llm_cfg, transport=httpx.MockTransport(_handler_a)) as reg:
                decider = LLMBarrierDecider(
                    reg.provider, profile_id="actor_default", max_read_rounds=2
                )
                sched = DiscreteEventScheduler(
                    conn_factory=_conn_factory(db_cfg.pooled_dsn),
                    company_id=cid,
                    worker_epoch=1,
                    registry=dom_reg,
                    decider=decider,
                    barrier_timeout_policy="halt",
                )
                sched.enqueue_event(
                    scheduled_time=t1,
                    phase=PHASE_DECISION,
                    event_kind="review_spec",
                    actor_id="actor:maya",
                    dedup_token="a:t1:maya",
                    payload={"summary": "Inspect doc:long_spec and brief Priya."},
                )
                sched.enqueue_event(
                    scheduled_time=t1,
                    phase=PHASE_DECISION,
                    event_kind="check_in",
                    actor_id="actor:priya",
                    dedup_token="a:t1:priya",
                )

                # Attempt 1: Priya times out -> halt reverts BOTH rows & discards Maya's turn!
                with pytest.raises(BarrierTimeoutHaltError):
                    await sched.step_next_timestamp()

                assert [
                    (e.dedup_token, e.status) for e in sched.list_events(statuses=("pending",))
                ] == [
                    ("a:t1:maya", "pending"),
                    ("a:t1:priya", "pending"),
                ]
                assert decider._histories.get((cid, "actor:maya"), []) == []
                assert decider._turn_counts.get((cid, "actor:maya"), 0) == 0

                # Attempt 2 (recovered): Maya's first request MUST have ZERO phantom history!
                maya_request_snapshots.clear()
                priya_should_timeout[0] = False
                step_ok = await sched.step_next_timestamp()
                assert step_ok is not None

                # Round 1 request on retry has ONLY [system, user] (msg_count == 2, zero phantoms!)
                assert len(maya_request_snapshots) == 2  # Round 1 read_record -> Round 2 send
                assert len(maya_request_snapshots[0]) == 2
                assert "Proposed tools:" not in json.dumps(maya_request_snapshots[0])
                # Round 2 received the full TAIL_ONLY_MARKER_7711 inside the tool receipt!
                assert "TAIL_ONLY_MARKER_7711" in json.dumps(maya_request_snapshots[1])
                # Both rounds shared the exact byte-identical KV Prefix Cache key!
                assert maya_cache_keys[0] == maya_cache_keys[1]

                recs = step_ok.decision_outcomes[0].committed_records
                assert recs[0].actor_id == "actor:maya"
                assert recs[0].tool_name == "send_message"
                assert recs[0].status == "committed"
                assert recs[1].actor_id == "actor:priya"
                assert recs[1].proposal_kind == "wait"
                assert recs[1].status == "no_actionable_work"

        asyncio.run(_run_part_a())

        # --- Part B: Phase-3 receipt feedback when max_read_rounds=0 ---
        turn2_saw_marker = [False]
        call_n = [0]

        def _handler_b(request: httpx.Request) -> httpx.Response:
            body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
            blob = json.dumps(body["messages"], ensure_ascii=False)
            call_n[0] += 1
            if call_n[0] == 1:
                assert "PHASE3_ONLY_TAIL_MARKER_8892" not in blob
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-b1",
                        "model": "mock-gpt-m3",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc_b_read",
                                            "type": "function",
                                            "function": {
                                                "name": "read_record",
                                                "arguments": '{"entity_id":"doc:long_spec_phase3"}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 15},
                    },
                )
            if "PHASE3_ONLY_TAIL_MARKER_8892" in blob:
                turn2_saw_marker[0] = True
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-b2",
                    "model": "mock-gpt-m3",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "WAIT:no_actionable_work — Saw full body from receipt.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 12},
                },
            )

        async def _run_part_b() -> None:
            async with LLMRegistry(llm_cfg, transport=httpx.MockTransport(_handler_b)) as reg:
                decider_b = LLMBarrierDecider(
                    reg.provider, profile_id="actor_default", max_read_rounds=0
                )
                sched_b = DiscreteEventScheduler(
                    conn_factory=_conn_factory(db_cfg.pooled_dsn),
                    company_id=cid,
                    worker_epoch=1,
                    registry=dom_reg,
                    decider=decider_b,
                )
                sched_b.enqueue_event(
                    scheduled_time=t2,
                    phase=PHASE_DECISION,
                    event_kind="read_turn",
                    actor_id="actor:maya",
                    dedup_token="b:t2:maya",
                )
                sched_b.enqueue_event(
                    scheduled_time=t3,
                    phase=PHASE_DECISION,
                    event_kind="followup_turn",
                    actor_id="actor:maya",
                    dedup_token="b:t3:maya",
                )
                await sched_b.run_until()
                assert turn2_saw_marker[0] is True, (
                    "Phase-3 read_record receipt body was NOT fed into next barrier turn!"
                )

        asyncio.run(_run_part_b())

        # --- Part C: OQ-02 skip_with_disclosure + missing-rate circuit breaker ---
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
            scheduled_time=t4,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:maya",
            dedup_token="skip:maya",
        )
        sched_skip.enqueue_event(
            scheduled_time=t4,
            phase=PHASE_DECISION,
            event_kind="turn",
            actor_id="actor:priya",
            dedup_token="skip:priya",
        )
        with pytest.raises(MissingRateCircuitBreakerError) as breaker_exc:
            asyncio.run(sched_skip.step_next_timestamp())
        assert breaker_exc.value.missing_count == 1
        assert breaker_exc.value.attempted_count == 2
        assert [e.dedup_token for e in sched_skip.list_events(statuses=("missed",))] == [
            "skip:priya"
        ]
    finally:
        company_purger(cid)
