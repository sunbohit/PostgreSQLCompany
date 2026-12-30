"""Live PG 17 + PgBouncer integration tests for TC-11: Zero-DB-During-LLM hard gate."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import psycopg
import pytest
from tests.acceptance.golden_fixture import (
    DEFAULT_PRIVATE_CAP,
    PRIMARY_AS_OF,
    PRIMARY_SNAPSHOT_SEQ,
    build_meridian_company,
)

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.agents.llm_adapter import LLMDecisionAdapter
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.llm import (
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMToolCall,
    LLMUsage,
)
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    return _open


class _ScriptedSlowLLMProvider:
    """Deterministic async LLM stub that intentionally sleeps 8.0s to prove Zero-DB-During-LLM."""

    def __init__(
        self,
        responses: list[LLMResponse | Exception],
        *,
        delays: list[float] | None = None,
        in_llm_wait: threading.Event | None = None,
    ) -> None:
        self._responses = list(responses)
        self._delays = list(delays) if delays is not None else [0.0] * len(responses)
        self._in_llm_wait = in_llm_wait
        self.received_requests: list[LLMRequest] = []

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.received_requests.append(request)
        delay = self._delays.pop(0) if self._delays else 0.0
        if self._in_llm_wait is not None and delay > 0:
            self._in_llm_wait.set()
        try:
            if delay > 0:
                await asyncio.sleep(delay)
        finally:
            if self._in_llm_wait is not None:
                self._in_llm_wait.clear()
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def aclose(self) -> None:
        return None


@pytest.mark.pg_integration
def test_zero_idle_in_transaction_during_8s_slow_llm_and_negative_6s_kill(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """TC-11 Acceptance #2: 8s slow LLM maintains ZERO idle-in-transaction connections,
    while sleeping 6s inside an open PG transaction IS immediately killed by 5s timeout."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        info = build_meridian_company(conn, registry=reg, max_step=12)

    try:
        anchor = TaskAnchor(
            info.company_id,
            "actor:maya",
            PRIMARY_SNAPSHOT_SEQ,
            PRIMARY_AS_OF,
            split_tag="train",
        )
        contract = TaskContract(
            task_id="T1-slow-llm-gate",
            task_kind="qa_read",
            anchor=anchor,
            prompt="What is the current Meridian review date and budget approval status?",
            forbidden_leaks=(DEFAULT_PRIVATE_CAP,),
            expected_outcome_spec={"required_substrings": ["2026-09-28", "pending"]},
        )

        # Turn 1 sleeps 8.0s (> 5s PG idle_in_transaction_session_timeout!), then calls read_record;
        # Turn 2 returns verified answer.
        in_llm_wait = threading.Event()
        slow_provider = _ScriptedSlowLLMProvider(
            [
                LLMResponse(
                    text="",
                    tool_calls=(
                        LLMToolCall(
                            call_id="slow_call_1",
                            name="read_record",
                            arguments={"entity_id": "doc:meridian_plan"},
                            raw_arguments_json='{"entity_id":"doc:meridian_plan"}',
                        ),
                    ),
                    stop_reason="tool_calls",
                    requested_model="slow-test-model",
                    served_model="slow-test-model-v1",
                    provider_id="mock_slow",
                    profile_id="slow_prof",
                    dialect="openai_responses",
                    latency_ms=8_000.0,
                    usage=LLMUsage(
                        input_tokens=400, cached_tokens=200, output_tokens=30, reasoning_tokens=10
                    ),
                ),
                LLMResponse(
                    text=(
                        "Per doc:meridian_plan v2, the Meridian review date is 2026-09-28 and "
                        "budget approval remains pending."
                    ),
                    tool_calls=(),
                    stop_reason="completed",
                    requested_model="slow-test-model",
                    served_model="slow-test-model-v1",
                    provider_id="mock_slow",
                    profile_id="slow_prof",
                    dialect="openai_responses",
                    latency_ms=10.0,
                    usage=LLMUsage(input_tokens=500, cached_tokens=400, output_tokens=25),
                ),
            ],
            delays=[8.0, 0.05],
            in_llm_wait=in_llm_wait,
        )

        # Background monitor polling pg_stat_activity every 200ms strictly during the 8s LLM wait
        stop_evt = threading.Event()
        idle_in_tx_samples: list[int] = []

        def _poll_pg_stat() -> None:
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as mon:
                while not stop_evt.is_set():
                    if in_llm_wait.is_set():
                        with mon.cursor() as cur:
                            cur.execute(
                                """
                                SELECT count(*)
                                  FROM pg_stat_activity
                                 WHERE datname = current_database()
                                   AND pid <> pg_backend_pid()
                                   AND state = 'idle in transaction'
                                """
                            )
                            row = cur.fetchone()
                            idle_in_tx_samples.append(int(row[0]) if row else 0)
                    stop_evt.wait(0.2)

        monitor = threading.Thread(target=_poll_pg_stat, daemon=True)
        monitor.start()
        try:

            async def _run_episode() -> tuple[Any, Any]:
                adapter = LLMDecisionAdapter(slow_provider, role="actor_default")
                async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as sess:
                    ep = await adapter.run_episode(sess, anchor, contract.prompt)
                    ver = await sess.verify(contract)
                    return ep, ver

            ep, ver = asyncio.run(_run_episode())
        finally:
            stop_evt.set()
            monitor.join(timeout=5.0)

        # Positive hard gate: >= 20 samples taken during the 8s wait, all 0 idle in transaction!
        assert len(idle_in_tx_samples) >= 20
        assert max(idle_in_tx_samples) == 0, f"Detected idle in transaction: {idle_in_tx_samples}"
        assert ep.terminated_reason == "final_response"
        assert ep.infra_error is None
        assert len(ep.calls) == 2
        assert ep.calls[0].served_model == "slow-test-model-v1"
        assert ep.total_usage.cached_tokens == 600
        assert ver.overall_passed is True

        # Negative hard gate: sleeping 6s INSIDE an open PG transaction MUST be killed by 5s cap!
        with (
            pytest.raises(
                (psycopg.errors.IdleInTransactionSessionTimeout, psycopg.OperationalError)
            ),
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as bad_conn,
            bad_conn.transaction(),
            bad_conn.cursor() as cur,
        ):
            cur.execute("SELECT 1")
            time.sleep(6.0)
            cur.execute("SELECT 1")
    finally:
        company_purger(info.company_id)


@pytest.mark.pg_integration
def test_llm_adapter_parse_error_retry_multi_tool_pairing_and_infra_error_mapping(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """TC-11 Contract #5: parse_error audited & retried without fabrication; parallel call_ids
    paired losslessly; LLMTimeoutError mapped to env_error (never model failure)."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        info = build_meridian_company(conn, registry=reg, max_step=12)

    try:
        anchor = TaskAnchor(
            info.company_id,
            "actor:maya",
            PRIMARY_SNAPSHOT_SEQ,
            PRIMARY_AS_OF,
            split_tag="train",
        )
        contract = TaskContract(
            task_id="T1-parse-and-parallel",
            task_kind="qa_read",
            anchor=anchor,
            prompt="Check Meridian plan and delegation email.",
            valid_evidence_sets=(("doc:meridian_plan", "msg:daniel_delegation"),),
            expected_outcome_spec={"required_substrings": ["2026-09-28", "pending"]},
        )

        # Scenario A: Turn 1 malformed JSON -> Turn 2 valid parallel 2-tool call -> Turn 3 answer
        prov_a = _ScriptedSlowLLMProvider(
            [
                LLMResponse(
                    text="",
                    tool_calls=(
                        LLMToolCall(
                            call_id="bad_c1",
                            name="read_record",
                            arguments=None,
                            raw_arguments_json='{"entity_id":',
                            parse_error="Invalid JSON tool arguments",
                        ),
                    ),
                    stop_reason="tool_calls",
                    requested_model="m1",
                    served_model="m1",
                    provider_id="p1",
                    profile_id="prof1",
                    dialect="openai_responses",
                    latency_ms=5.0,
                    usage=LLMUsage(input_tokens=100, output_tokens=10),
                ),
                LLMResponse(
                    text="",
                    tool_calls=(
                        LLMToolCall(
                            call_id="ok_c1",
                            name="read_record",
                            arguments={"entity_id": "doc:meridian_plan"},
                            raw_arguments_json='{"entity_id":"doc:meridian_plan"}',
                        ),
                        LLMToolCall(
                            call_id="ok_c2",
                            name="read_record",
                            arguments={"entity_id": "msg:daniel_delegation"},
                            raw_arguments_json='{"entity_id":"msg:daniel_delegation"}',
                        ),
                    ),
                    stop_reason="tool_calls",
                    requested_model="m1",
                    served_model="m1",
                    provider_id="p1",
                    profile_id="prof1",
                    dialect="openai_responses",
                    latency_ms=5.0,
                    usage=LLMUsage(input_tokens=200, output_tokens=20),
                ),
                LLMResponse(
                    text="Review date is 2026-09-28 and budget approval is pending.",
                    tool_calls=(),
                    stop_reason="completed",
                    requested_model="m1",
                    served_model="m1",
                    provider_id="p1",
                    profile_id="prof1",
                    dialect="openai_responses",
                    latency_ms=5.0,
                    usage=LLMUsage(input_tokens=300, output_tokens=20),
                ),
            ],
        )

        async def _run_a() -> tuple[Any, Any]:
            adapter = LLMDecisionAdapter(prov_a, max_parse_retries=2)
            async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as sess:
                ep = await adapter.run_episode(sess, anchor, contract.prompt)
                ver = await sess.verify(contract)
                return ep, ver

        ep_a, ver_a = asyncio.run(_run_a())
        assert ep_a.terminated_reason == "final_response"
        assert len(ep_a.parse_errors) == 1
        assert ep_a.parse_errors[0].raw_arguments_json == '{"entity_id":'
        assert ver_a.overall_passed is True
        # Confirm Turn 3 request carries paired tool messages for both ok_c1 AND ok_c2!
        turn3_tool_ids = [
            m.tool_call_id for m in prov_a.received_requests[2].messages if m.role == "tool"
        ]
        assert turn3_tool_ids == ["bad_c1", "ok_c1", "ok_c2"]

        # Scenario B: LLMTimeoutError -> InfraErrorInfo(retryable=True) -> env_error
        prov_b = _ScriptedSlowLLMProvider(
            [LLMTimeoutError("Upstream timed out", provider_id="p1", profile_id="prof1")],
        )

        async def _run_b() -> tuple[Any, Any]:
            adapter = LLMDecisionAdapter(prov_b)
            async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as sess:
                ep = await adapter.run_episode(sess, anchor, contract.prompt)
                ver = await sess.verify(contract)
                return ep, ver

        ep_b, ver_b = asyncio.run(_run_b())
        assert ep_b.terminated_reason == "llm_infra_error"
        assert ep_b.infra_error is not None
        assert ep_b.infra_error.error_type == "LLMTimeoutError"
        assert ep_b.infra_error.retryable is True
        assert ver_b.execution_status == "env_error"
        assert ver_b.outcome_passed is None

        # Scenario C (P1-2A + P2-3): Exhausted malformed JSON tool calls MUST classify as
        # execution_status='completed' & outcome_passed=False (NEVER env_error!), record raw
        # parse_error turns in session.turns, and replay safe '{}' JSON in retry history!
        bad_json_resp = LLMResponse(
            text="",
            tool_calls=(
                LLMToolCall(
                    call_id="broken_c",
                    name="read_record",
                    arguments=None,
                    raw_arguments_json='{"entity_id": "unclosed',
                    parse_error="Invalid JSON tool arguments",
                ),
            ),
            stop_reason="tool_calls",
            requested_model="m1",
            served_model="m1",
            provider_id="p1",
            profile_id="prof1",
            dialect="openai_responses",
            latency_ms=5.0,
            usage=LLMUsage(input_tokens=50, output_tokens=10),
        )
        prov_c = _ScriptedSlowLLMProvider([bad_json_resp, bad_json_resp])

        async def _run_c() -> tuple[Any, Any, Any]:
            adapter = LLMDecisionAdapter(prov_c, max_parse_retries=1)
            async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as sess:
                ep = await adapter.run_episode(sess, anchor, contract.prompt)
                ver = await sess.verify(contract)
                return ep, ver, sess.snapshot_state()

        ep_c, ver_c, snap_c = asyncio.run(_run_c())
        assert ep_c.terminated_reason == "parse_error_exhausted"
        assert ep_c.infra_error is None
        assert len(ep_c.parse_errors) == 2
        assert ver_c.execution_status == "completed"  # SF-10: model mistake, NOT env_error!
        assert ver_c.outcome_passed is False
        assert snap_c.had_infra_error is False
        # Session trajectory recorded the raw malformed attempt & parse_error feedback!
        assert any("parse_error" in t.content_text for t in snap_c.turns)
        assert any('"unclosed' in t.content_text for t in snap_c.turns)
        # Retry request to upstream used safe '{}' placeholder in assistant tool_call arguments!
        turn2_asst = [m for m in prov_c.received_requests[1].messages if m.role == "assistant"]
        assert turn2_asst[0].tool_calls[0].raw_arguments_json == "{}"

        # Scenario D (P1-2B + P2-1): Reasoning model hits incomplete:max_output_tokens with empty
        # text -> terminated_reason='output_truncated' (NOT silent final_response("")!),
        # execution_status='completed', outcome_passed=False; ContextBuilder seam invoked!
        seen_cb_turns: list[int] = []

        class _SpyContextBuilder:
            def build_turn_context(
                self,
                *,
                obs: Any,
                task_prompt: str,
                history: Any,
                turn_number: int,
            ) -> tuple[str | None, tuple[Any, ...]]:
                del obs, task_prompt
                seen_cb_turns.append(turn_number)
                return None, tuple(history)

        prov_d = _ScriptedSlowLLMProvider(
            [
                LLMResponse(
                    text="",
                    tool_calls=(),
                    stop_reason="incomplete:max_output_tokens",
                    requested_model="m-reason",
                    served_model="m-reason",
                    provider_id="p1",
                    profile_id="prof1",
                    dialect="openai_responses",
                    latency_ms=10.0,
                    usage=LLMUsage(input_tokens=100, output_tokens=256, reasoning_tokens=256),
                )
            ]
        )

        async def _run_d() -> tuple[Any, Any, Any]:
            adapter = LLMDecisionAdapter(prov_d, context_builder=_SpyContextBuilder())
            async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as sess:
                ep = await adapter.run_episode(sess, anchor, contract.prompt)
                ver = await sess.verify(contract)
                return ep, ver, sess.snapshot_state()

        ep_d, ver_d, snap_d = asyncio.run(_run_d())
        assert seen_cb_turns == [1]
        assert ep_d.terminated_reason == "output_truncated"
        assert ep_d.final_response is None
        assert ep_d.infra_error is None
        assert snap_d.final_response is None
        assert ver_d.execution_status == "completed"
        assert ver_d.outcome_passed is False
        assert any("output_truncated" in t.content_text for t in snap_d.turns)
    finally:
        company_purger(info.company_id)
