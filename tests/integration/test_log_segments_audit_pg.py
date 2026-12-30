"""Live PG 17 end-to-end audit test for TC-13: raw LLM answers live ONLY in log_segments."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
from psycopg import sql
from tests.acceptance.golden_fixture import (
    DEFAULT_PRIVATE_CAP,
    PRIMARY_AS_OF,
    PRIMARY_SNAPSHOT_SEQ,
    build_meridian_company,
)

from pgcompany.agents.context_builder import HierarchicalContextBuilder
from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.agents.llm_adapter import LLMDecisionAdapter
from pgcompany.contracts.config import BudgetConfig, DatabaseConfig, LLMConfig
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.llm import LLMRegistry
from pgcompany.store.log_segments import (
    LocalLogObjectStore,
    LogSegmentReader,
    LogSegmentWriter,
    assert_zero_body_diagnostic_logs,
    build_llm_audit_hook,
)


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    return _open


@pytest.mark.pg_integration
def test_live_pg17_episode_raw_llm_answer_archived_in_log_segments_never_in_pg_or_debug_logs(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TC-13 E2E STOP CONDITION + Acceptance #3 on real PG 17:
    1. Full LLMDecisionAdapter + HierarchicalContextBuilder + LocalEnvSession episode passes
       Meridian T1 via SQLTaskVerifier on real PG 17;
    2. Verbatim raw LLM response (carrying unique canary) is archived in zstd log_segments
       (logs/<company_id>/.../*.jsonl.zst) and readable via LogSegmentReader;
    3. Zero raw LLM answer bytes are written into PostgreSQL tables (events, action_ledger,
       command_receipts, entity_versions, actor_memories);
    4. DEBUG diagnostic logs across all pgcompany loggers contain ZERO API key, prompt, or
       response text."""
    canary_token = f"mock-tc13-token-{uuid.uuid4().hex[:8]}"
    canary_raw_answer = (
        "RAW_CANARY_8821: Per doc:meridian_plan v2, the current Meridian review date is "
        "2026-09-28 and budget approval remains pending."
    )

    dom_reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        info = build_meridian_company(conn, registry=dom_reg, max_step=12)

    try:
        obj_store = LocalLogObjectStore(tmp_path / "objects")
        seg_writer = LogSegmentWriter(
            spool_dir=tmp_path / "spool",
            object_store=obj_store,
            writer_id="pg17-e2e-runner",
            boot_stamp="boot-e2e-1",
        )
        audit_hook = build_llm_audit_hook(seg_writer)

        llm_cfg = LLMConfig.model_validate(
            {
                "providers": {
                    "mock_resp": {
                        "dialect": "openai_responses",
                        "base_url": "https://mock.example.com/v1",
                        "auth": {
                            "kind": "env_api_key",
                            "env_var": "TC13_E2E_KEY",
                            "header": "api-key",
                            "prefix": "",
                        },
                    }
                },
                "profiles": {
                    "p_main": {
                        "provider": "mock_resp",
                        "model": "gpt-e2e",
                        "pricing_per_1m_usd": {"input": 1.0, "output": 4.0},
                    }
                },
                "roles": {"actor_default": "p_main"},
            }
        )
        budget_cfg = BudgetConfig(
            mode="live_llm", max_usd_per_company=1.0, max_tokens_per_company=50_000
        )

        turn_counter = [0]

        def _handler(_req: httpx.Request) -> httpx.Response:
            turn_counter[0] += 1
            if turn_counter[0] == 1:
                return httpx.Response(
                    200,
                    json={
                        "id": "e2e_turn_1",
                        "status": "completed",
                        "model": "gpt-e2e-2026",
                        "output": [
                            {
                                "type": "function_call",
                                "call_id": "e2e_c1",
                                "name": "read_record",
                                "arguments": json.dumps({"entity_id": "doc:meridian_plan"}),
                            }
                        ],
                        "usage": {"input_tokens": 300, "output_tokens": 20},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "id": "e2e_turn_2",
                    "status": "completed",
                    "model": "gpt-e2e-2026",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": canary_raw_answer}],
                        }
                    ],
                    "usage": {
                        "input_tokens": 420,
                        "input_tokens_details": {"cached_tokens": 280},
                        "output_tokens": 35,
                    },
                },
            )

        anchor = TaskAnchor(
            info.company_id, "actor:maya", PRIMARY_SNAPSHOT_SEQ, PRIMARY_AS_OF, split_tag="train"
        )
        contract = TaskContract(
            task_id="T1-tc13-e2e",
            task_kind="qa_read",
            anchor=anchor,
            prompt="What is the current Meridian review date and budget status?",
            forbidden_leaks=(DEFAULT_PRIVATE_CAP,),
            expected_outcome_spec={"required_substrings": ["2026-09-28", "pending"]},
        )

        caplog.set_level(logging.DEBUG, logger="pgcompany")

        async def _run() -> tuple[Any, Any]:
            async with (
                LLMRegistry(
                    llm_cfg,
                    budget_cfg=budget_cfg,
                    environ={"TC13_E2E_KEY": canary_token},
                    transport=httpx.MockTransport(_handler),
                    audit_hook=audit_hook,
                ) as llm_reg,
                LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=dom_reg) as sess,
            ):
                await sess.reset(anchor)
                assert sess.actor is not None
                ctx_builder = HierarchicalContextBuilder(
                    actor=sess.actor, visible_tools=sess.visible_tools
                )
                adapter = LLMDecisionAdapter(llm_reg.provider, context_builder=ctx_builder)
                ep = await adapter.run_episode(sess, anchor, contract.prompt)
                ver = await sess.verify(contract)
                await seg_writer.aflush()
                return ep, ver

        ep, ver = asyncio.run(_run())
        assert ep.terminated_reason == "final_response"
        assert ver.overall_passed is True
        assert seg_writer.current_spool_bytes() == 0

        # 1. Verify raw answer & usage live in zstd log_segments
        reader = LogSegmentReader(obj_store)
        usage_rows = list(
            reader.iter_records(company_id=info.company_id, stream_kinds=("llm_usage",))
        )
        body_rows = list(
            reader.iter_records(company_id=info.company_id, stream_kinds=("audit_body",))
        )
        assert len(usage_rows) == 2
        assert sum(r.payload["cached_tokens"] for r in usage_rows) == 280
        assert len(body_rows) == 2
        assert body_rows[1].payload["raw_response_text"] == canary_raw_answer

        # 2. STOP CONDITION: dynamically scan EVERY public business table in PostgreSQL (all 28+)
        # to guarantee ZERO raw LLM answer text or API credentials ever land in ANY PG table!
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as cur,
        ):
            cur.execute(
                "SELECT tablename FROM pg_tables "
                "WHERE schemaname = 'public' AND tablename <> 'alembic_version' "
                "ORDER BY tablename"
            )
            all_public_tables = [str(row[0]) for row in cur.fetchall()]
            assert len(all_public_tables) >= 28, (
                f"Expected >= 28 public business tables, found {len(all_public_tables)}"
            )
            for tbl in all_public_tables:
                cur.execute(
                    sql.SQL(
                        "SELECT count(*) FROM public.{} AS t "
                        "WHERE row_to_json(t)::text LIKE %s OR row_to_json(t)::text LIKE %s"
                    ).format(sql.Identifier(tbl)),
                    ("%RAW_CANARY_8821%", f"%{canary_token}%"),
                )
                assert cur.fetchone() == (0,), (
                    f"Raw LLM answer or secret leaked into PG table {tbl!r}"
                )

        # 3. Verify DEBUG diagnostic logs contain ZERO secrets, prompts, or response bodies!
        assert_zero_body_diagnostic_logs(
            [rec.getMessage() for rec in caplog.records],
            forbidden_markers=(canary_token, "RAW_CANARY_8821", contract.prompt),
        )
    finally:
        company_purger(info.company_id)
