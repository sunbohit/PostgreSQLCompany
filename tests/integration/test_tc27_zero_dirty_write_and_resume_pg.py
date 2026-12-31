"""Live PostgreSQL 17 integration & acceptance tests for TC-27 (429 zero dirty write & resume).

Covers all live-PG acceptance contracts:
- Acceptance #2: Full 19-table (17 AUTHORITATIVE_ARCHIVE_TABLES + action_ledger + sim_event_queue)
  canonical row-hash proof that Phase-2 hard 429 halt after an in-barrier ``read_record`` leaves
  100% byte-identical database state, zero orphan ``in_flight``, zero phantom history, followed
  by ``resume=True`` lossless completion (incl. auto-reading DB ``current_epoch`` + recovering
  crashed ``in_flight`` rows).
- Acceptance #3: ``timeout_policy='skip_with_disclosure'`` isolates HTTP 429 (NEVER writes
  ``status='missed'``; reverts & retries/halts) while genuine ``TimeoutError`` STILL marks
  ``status='missed'`` per ``OQ-02`` (100% TC-14 compatibility).
- Acceptance #4: Non-retryable ``LLMAuthError`` & ``LLMBudgetExceededError`` trip with ZERO
  barrier retries & ZERO dirty writes; ``role_routing`` routes actors to distinct LLM roles;
  ``proposal_timeout_seconds < total_request_timeout_seconds`` fails closed; CLI ``--resume``
  end-to-end works cleanly.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from typing import Any

import httpx
import psycopg
import pytest
from psycopg import sql

from pgcompany._cli_create import main as cli_create_main
from pgcompany.contracts.archive import ARCHIVE_TABLE_COLUMNS, AUTHORITATIVE_ARCHIVE_TABLES
from pgcompany.contracts.config import DatabaseConfig, LLMConfig
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    BarrierTimeoutHaltError,
    RoleRoutingRule,
)
from pgcompany.domains import build_default_registry
from pgcompany.simulation.facade import arun_company_simulation, create_company

pytestmark = pytest.mark.pg_integration


def _conn_factory(
    dsn: str,
) -> Callable[[], contextlib.AbstractContextManager[psycopg.Connection[Any]]]:
    @contextlib.contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def _snapshot_19_table_hashes(dsn: str, company_id: uuid.UUID) -> dict[str, str]:
    """Compute canonical SHA-256 of all 17 authoritative tables + action_ledger."""
    hashes: dict[str, str] = {}
    with (
        psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn,
        conn.transaction(),
        conn.cursor() as cur,
    ):
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        for tbl in AUTHORITATIVE_ARCHIVE_TABLES:
            if tbl == "blob_objects":
                cur.execute(
                    """
                        SELECT b.binary_sha256, b.byte_size, b.mime_type, b.ref_count
                          FROM blob_objects b
                          JOIN entity_versions ev
                            ON ev.binary_sha256 = b.binary_sha256 AND ev.company_id = %s
                         ORDER BY b.binary_sha256 COLLATE "C" ASC
                        """,
                    (company_id,),
                )
            else:
                cols = ARCHIVE_TABLE_COLUMNS[tbl]
                col_sql = sql.SQL(", ").join(sql.Identifier(c) for c in cols)
                cur.execute(
                    sql.SQL("SELECT {} FROM {} WHERE company_id = %s").format(
                        col_sql, sql.Identifier(tbl)
                    ),
                    (company_id,),
                )
            rows = sorted(json.dumps([str(v) for v in r], sort_keys=True) for r in cur.fetchall())
            hashes[tbl] = canonical_sha256(rows)

        cur.execute(
            """
                SELECT actor_id, tool_name, action_status, command_id, commit_seq, args_digest
                  FROM action_ledger
                 WHERE company_id = %s
                 ORDER BY action_id ASC
                """,
            (company_id,),
        )
        al_rows = [json.dumps([str(v) for v in r]) for r in cur.fetchall()]
        hashes["action_ledger"] = canonical_sha256(al_rows)
    assert len(hashes) == 18  # 17 authoritative (incl. sim_event_queue) + action_ledger
    return hashes


def _build_pg_llm_cfg(*, total_timeout: float = 10.0, max_retries: int = 1) -> LLMConfig:
    return LLMConfig.model_validate(
        {
            "providers": {
                "p_main": {
                    "dialect": "openai_chat",
                    "base_url": "https://pg-main.example.com/v1",
                    "timeout_seconds": 5.0,
                    "total_request_timeout_seconds": total_timeout,
                    "max_cooldown_wait_seconds": 120.0,
                    "max_retries": max_retries,
                    "auth": {
                        "kind": "env_api_key",
                        "env_var": "TC27_PG_KEY",
                        "header": "Authorization",
                        "prefix": "Bearer ",
                    },
                },
                "p_fast": {
                    "dialect": "openai_chat",
                    "base_url": "https://pg-fast.example.com/v1",
                    "timeout_seconds": 5.0,
                    "total_request_timeout_seconds": total_timeout,
                    "max_cooldown_wait_seconds": 120.0,
                    "max_retries": 0,
                    "auth": {
                        "kind": "env_api_key",
                        "env_var": "TC27_PG_KEY",
                        "header": "Authorization",
                        "prefix": "Bearer ",
                    },
                },
            },
            "profiles": {
                "main_prof": {
                    "provider": "p_main",
                    "model": "main-model",
                    "max_output_tokens": 256,
                    "pricing_per_1m_usd": {"input": 1.0, "cached_input": 0.1, "output": 4.0},
                },
                "fast_prof": {
                    "provider": "p_fast",
                    "model": "fast-model",
                    "max_output_tokens": 256,
                    "pricing_per_1m_usd": {"input": 0.2, "cached_input": 0.02, "output": 1.0},
                },
            },
            "roles": {
                "actor_default": "main_prof",
                "actor_fast": "fast_prof",
            },
        }
    )


def _chat_tool_call_resp(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    model: str = "main-model",
    cached_tokens: int = 0,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": f"cmpl-{uuid.uuid4().hex[:8]}",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": f"call_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps(arguments),
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 40,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        },
    )


def _chat_wait_resp(
    text: str = "WAIT:no_actionable_work — up to date.", *, model: str = "main-model"
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": f"cmpl-{uuid.uuid4().hex[:8]}",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 150, "completion_tokens": 15},
        },
    )


def test_tc27_a2_full_table_hash_zero_dirty_write_on_hard_429_and_lossless_resume_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2: Phase-2 read_record + exhausted 429 halt leaves 18-table hashes 100%
    byte-identical, zero in_flight, then resume=True completes cleanly with role_routing."""
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.pooled_dsn)
    cid: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=0,
                days=2,
                seed="tc27-zero-dirty",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            with conn.transaction(), conn.cursor() as cur:
                # Clear pre-scheduled future events and enqueue one crisp 2-actor barrier at t1
                cur.execute("DELETE FROM sim_event_queue WHERE company_id = %s", (cid,))
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (cid,),
                )
                row = cur.fetchone()
                assert row is not None
                sim_clock: datetime = row[0]
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC",
                    (cid,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT entity_id FROM entity_versions WHERE company_id = %s "
                    "ORDER BY entity_id ASC LIMIT 1",
                    (cid,),
                )
                erow = cur.fetchone()
                assert erow is not None
                existing_doc_id = str(erow[0])

        t1 = sim_clock + timedelta(minutes=15)

        # Enqueue 2 actors at exact same barrier timestamp t1
        with (
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            from pgcompany.store import sim_queue_repo

            sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=cid,
                worker_epoch=1,
                scheduled_time=t1,
                phase=PHASE_DECISION,
                event_kind="turn",
                actor_id=internals[0],
                dedup_token="tc27:t1:a0",
            )
            sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=cid,
                worker_epoch=1,
                scheduled_time=t1,
                phase=PHASE_DECISION,
                event_kind="turn",
                actor_id=internals[1],
                dedup_token="tc27:t1:a1",
            )

        # Advance companies.sim_clock to t1? No — step_next_timestamp advances sim_clock first,
        # so to verify exact zero-dirty-write across the barrier, let's snapshot BEFORE AND compare
        # all tables (noting sim_clock advances to t1 before Phase 1 when step_next_timestamp runs,
        # so let's advance clock to t1 first or compare with exact expected sim_clock=t1!).
        with (
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            cur.execute(
                "UPDATE companies SET sim_clock = %s WHERE company_id = %s",
                (t1, cid),
            )

        hashes_before = _snapshot_19_table_hashes(db_cfg.direct_dsn, cid)
        llm_cfg = _build_pg_llm_cfg(total_timeout=10.0, max_retries=0)

        a0_read_count = [0]
        seen_hosts_by_actor: dict[str, set[str]] = {}
        hard_429_active = [True]
        barrier_sleeps: list[float] = []

        async def _fake_barrier_sleep(s: float) -> None:
            barrier_sleeps.append(s)

        def _handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            sys_txt = str(body["messages"][0]["content"])
            host = str(req.url.host)
            if internals[0] in sys_txt:
                seen_hosts_by_actor.setdefault(internals[0], set()).add(host)
                has_tool_result = any(m.get("role") == "tool" for m in body["messages"])
                if not has_tool_result:
                    a0_read_count[0] += 1
                    return _chat_tool_call_resp("read_record", {"entity_id": existing_doc_id})
                return _chat_tool_call_resp(
                    "publish_document",
                    {
                        "entity_id": "doc:tc27_resumed_doc",
                        "title": "TC27 Resumed Doc",
                        "body": "Written cleanly after 429 recovery.",
                        "visibility": "internal",
                    },
                )
            seen_hosts_by_actor.setdefault(internals[1], set()).add(host)
            if hard_429_active[0]:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "30"},
                    json={"error": {"message": "hard rate limit"}},
                )
            return _chat_wait_resp(model="fast-model")

        routing = (RoleRoutingRule(llm_role="actor_fast", actor_ids=(internals[1],)),)

        async def _run() -> None:
            assert cid is not None
            # 1) proposal_timeout_seconds < provider total_request_timeout_seconds fails closed
            with pytest.raises(ValueError, match="proposal_timeout_seconds"):
                await arun_company_simulation(
                    cf,
                    company_id=cid,
                    llm_config=llm_cfg,
                    confirm_live=True,
                    max_usd=1.0,
                    max_tokens=100_000,
                    proposal_timeout_seconds=2.0,
                )

            # 2) Exhausted hard 429 halts after max_barrier_retries=1 with ZERO dirty writes!
            with pytest.raises(BarrierTimeoutHaltError) as halt_exc:
                await arun_company_simulation(
                    cf,
                    company_id=cid,
                    max_ticks=2,
                    llm_config=llm_cfg,
                    role_routing=routing,
                    confirm_live=True,
                    max_usd=1.0,
                    max_tokens=100_000,
                    max_barrier_retries=1,
                    max_read_rounds=4,
                    llm_transport=httpx.MockTransport(_handler),
                    llm_environ={"TC27_PG_KEY": "k-pg"},
                    barrier_sleeper=_fake_barrier_sleep,
                )
            assert any(f.is_rate_limit for f in halt_exc.value.failures)
            assert a0_read_count[0] >= 2  # Actor 0 executed real Phase-2 read_record rounds!
            assert len(barrier_sleeps) == 1  # Bounded barrier retry ran once before halting

            # Assert 100% byte-identical hash equality across all 18 table snapshots!
            hashes_after_halt = _snapshot_19_table_hashes(db_cfg.direct_dsn, cid)
            assert hashes_after_halt == hashes_before

            # 3) Simulate a crashed in_flight row + bumped DB epoch=3 and resume with resume=True!
            with (
                psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
                dconn.cursor() as dcur,
            ):
                dcur.execute(
                    "UPDATE companies SET current_epoch = 3 WHERE company_id = %s",
                    (cid,),
                )
                dcur.execute(
                    "UPDATE sim_event_queue SET status = 'in_flight' "
                    "WHERE company_id = %s AND dedup_token = 'tc27:t1:a0'",
                    (cid,),
                )

            hard_429_active[0] = False
            res = await arun_company_simulation(
                cf,
                company_id=cid,
                max_ticks=2,
                llm_config=llm_cfg,
                role_routing=routing,
                confirm_live=True,
                max_usd=1.0,
                max_tokens=100_000,
                resume=True,
                llm_transport=httpx.MockTransport(_handler),
                llm_environ={"TC27_PG_KEY": "k-pg"},
            )
            assert res.recovered_in_flight == 1
            assert res.scheduler_result.timestamps_processed == 1
            # Role routing verified: actor 0 -> pg-main, actor 1 -> pg-fast!
            assert seen_hosts_by_actor[internals[0]] == {"pg-main.example.com"}
            assert seen_hosts_by_actor[internals[1]] == {"pg-fast.example.com"}

            with (
                psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.execute(
                    "SELECT title FROM entity_versions "
                    "WHERE company_id = %s AND entity_id = 'doc:tc27_resumed_doc'",
                    (cid,),
                )
                doc_row = cur.fetchone()
                assert doc_row is not None and doc_row[0] == "TC27 Resumed Doc"

        asyncio.run(_run())
    finally:
        if cid is not None:
            company_purger(cid)


def test_tc27_a3_a4_skip_with_disclosure_429_isolation_non_retryable_halt_and_cli_resume_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #3 & #4 on live PG 17:
    1. Under timeout_policy='skip_with_disclosure', HTTP 429 NEVER marks status='missed'
       (reverts & retries/halts), whereas genuine TimeoutError STILL marks status='missed'.
    2. LLMAuthError (401) & LLMBudgetExceededError halt with 0 barrier retries & 0 dirty writes.
    3. pgcompany-create --mode simulate --resume --company-id <uuid> works cleanly end-to-end."""
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.pooled_dsn)
    cid: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=0,
                days=2,
                seed="tc27-skip-iso",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("DELETE FROM sim_event_queue WHERE company_id = %s", (cid,))
                cur.execute("SELECT sim_clock FROM companies WHERE company_id = %s", (cid,))
                row = cur.fetchone()
                assert row is not None
                t0: datetime = row[0]
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC LIMIT 1",
                    (cid,),
                )
                arow = cur.fetchone()
                assert arow is not None
                actor0 = str(arow[0])
                from pgcompany.store import sim_queue_repo

                t1 = t0 + timedelta(minutes=10)
                t2 = t0 + timedelta(minutes=20)
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=t1,
                    phase=PHASE_DECISION,
                    event_kind="turn",
                    actor_id=actor0,
                    dedup_token="tc27:iso:t1",
                )
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=t2,
                    phase=PHASE_DECISION,
                    event_kind="turn",
                    actor_id=actor0,
                    dedup_token="tc27:iso:t2",
                )
                cur.execute("UPDATE companies SET sim_clock = %s WHERE company_id = %s", (t1, cid))

        llm_cfg = _build_pg_llm_cfg(total_timeout=10.0, max_retries=0)
        mode = ["429"]
        wire_hits = [0]
        barrier_sleeps: list[float] = []

        async def _fake_sleep(s: float) -> None:
            barrier_sleeps.append(s)

        def _handler(_req: httpx.Request) -> httpx.Response:
            wire_hits[0] += 1
            if mode[0] == "429":
                return httpx.Response(
                    429, headers={"Retry-After": "30"}, json={"error": {"message": "429"}}
                )
            if mode[0] == "401":
                return httpx.Response(401, json={"error": {"message": "bad key"}})
            if mode[0] == "timeout":
                raise httpx.ReadTimeout("genuine actor timeout")
            return _chat_wait_resp()

        async def _run() -> None:
            assert cid is not None
            # 1) skip_with_disclosure + 429 -> reverts & halts (NEVER status='missed'!)
            with pytest.raises(BarrierTimeoutHaltError):
                await arun_company_simulation(
                    cf,
                    company_id=cid,
                    max_ticks=1,
                    llm_config=llm_cfg,
                    confirm_live=True,
                    max_usd=1.0,
                    max_tokens=100_000,
                    barrier_timeout_policy="skip_with_disclosure",
                    max_barrier_retries=1,
                    llm_transport=httpx.MockTransport(_handler),
                    llm_environ={"TC27_PG_KEY": "k-pg"},
                    barrier_sleeper=_fake_sleep,
                )
            with (
                psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.execute(
                    "SELECT status FROM sim_event_queue "
                    "WHERE company_id = %s AND dedup_token = 'tc27:iso:t1'",
                    (cid,),
                )
                assert cur.fetchone() == ("pending",)

            # 2) Non-retryable 401 LLMAuthError -> ZERO barrier retries (1 wire call only!)
            mode[0] = "401"
            wire_hits[0] = 0
            barrier_sleeps.clear()
            hashes_pre_401 = _snapshot_19_table_hashes(db_cfg.direct_dsn, cid)
            with pytest.raises(BarrierTimeoutHaltError):
                await arun_company_simulation(
                    cf,
                    company_id=cid,
                    max_ticks=1,
                    llm_config=llm_cfg,
                    confirm_live=True,
                    max_usd=1.0,
                    max_tokens=100_000,
                    max_barrier_retries=3,
                    llm_transport=httpx.MockTransport(_handler),
                    llm_environ={"TC27_PG_KEY": "k-pg"},
                    barrier_sleeper=_fake_sleep,
                )
            assert wire_hits[0] == 1
            assert barrier_sleeps == []
            assert _snapshot_19_table_hashes(db_cfg.direct_dsn, cid) == hashes_pre_401

            # 2b) Non-retryable LLMBudgetExceededError -> ZERO barrier retries & ZERO dirty writes!
            mode[0] = "ok"
            wire_hits[0] = 0
            barrier_sleeps.clear()
            with pytest.raises(BarrierTimeoutHaltError) as budget_halt:
                await arun_company_simulation(
                    cf,
                    company_id=cid,
                    max_ticks=1,
                    llm_config=llm_cfg,
                    confirm_live=True,
                    max_usd=1e-9,
                    max_tokens=1,
                    max_barrier_retries=3,
                    llm_transport=httpx.MockTransport(_handler),
                    llm_environ={"TC27_PG_KEY": "k-pg"},
                    barrier_sleeper=_fake_sleep,
                )
            assert any(f.error_type == "LLMBudgetExceededError" for f in budget_halt.value.failures)
            assert barrier_sleeps == []
            assert _snapshot_19_table_hashes(db_cfg.direct_dsn, cid) == hashes_pre_401

            # 3) Genuine TimeoutError under skip_with_disclosure STILL marks 'missed' (OQ-02)!
            mode[0] = "timeout"
            res_to = await arun_company_simulation(
                cf,
                company_id=cid,
                max_ticks=1,
                llm_config=llm_cfg,
                confirm_live=True,
                max_usd=1.0,
                max_tokens=100_000,
                barrier_timeout_policy="skip_with_disclosure",
                max_barrier_retries=0,
                llm_transport=httpx.MockTransport(_handler),
                llm_environ={"TC27_PG_KEY": "k-pg"},
            )
            assert res_to.scheduler_result.total_disclosures == 1
            with (
                psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.execute(
                    "SELECT status FROM sim_event_queue "
                    "WHERE company_id = %s AND dedup_token = 'tc27:iso:t1'",
                    (cid,),
                )
                assert cur.fetchone() == ("missed",)

        asyncio.run(_run())

        # 4) CLI pgcompany-create --mode simulate --resume --company-id <cid> finishes t2 cleanly!
        rc = cli_create_main(
            [
                "--mode",
                "simulate",
                "--dsn",
                db_cfg.pooled_dsn,
                "--resume",
                "--company-id",
                str(cid),
                "--max-concurrency",
                "4",
                "--max-barrier-retries",
                "2",
                "--max-read-rounds",
                "4",
                "--json",
            ]
        )
        assert rc == 0
        with (
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            cur.execute(
                "SELECT status FROM sim_event_queue "
                "WHERE company_id = %s AND dedup_token = 'tc27:iso:t2'",
                (cid,),
            )
            assert cur.fetchone() == ("done",)
    finally:
        if cid is not None:
            company_purger(cid)


def test_tc27_hardening_p0_2_decider_delta_rollback_p1_2_skip_fatal_halt_and_recovered_count_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Live PG 17 hardening regressions for TC-27:
    - P0 #2 (Probe 4): Turn 2 (delta_mode=True) sees new doc:urgent_t2_notice, hits HTTP 429
      mid-propose(), barrier retries automatically -> Attempt 2 prompt MUST STILL contain
      doc:urgent_t2_notice (zero delta-mode blinding!).
    - P1 #2 (Probe 5): Under barrier_timeout_policy='skip_with_disclosure', non-retryable
      401 LLMAuthError and LLMBudgetExceededError ALWAYS halt with 0 retries, 0 'missed' rows,
      and 18-table byte-identical hashes (sibling actor NOT partially committed!).
    - P2: arun_company_simulation(..., resume=False) truthfully reports recovered_in_flight."""
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.pooled_dsn)
    cid: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=0,
                days=2,
                seed="tc27-hardening-pg",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("DELETE FROM sim_event_queue WHERE company_id = %s", (cid,))
                cur.execute("SELECT sim_clock FROM companies WHERE company_id = %s", (cid,))
                row = cur.fetchone()
                assert row is not None
                t0: datetime = row[0]
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC",
                    (cid,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                from pgcompany.store import sim_queue_repo

                t1 = t0 + timedelta(minutes=10)
                t2 = t0 + timedelta(minutes=20)
                t3 = t0 + timedelta(minutes=30)
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=t1,
                    phase=PHASE_DECISION,
                    event_kind="turn",
                    actor_id=internals[0],
                    dedup_token="tc27h:t1:a0",
                )
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=t2,
                    phase=PHASE_DECISION,
                    event_kind="turn",
                    actor_id=internals[0],
                    dedup_token="tc27h:t2:a0",
                )

        # --- Part A: P0 #2 (Probe 4) Turn-2 delta_mode rollback on 429 + barrier retry ---
        llm_cfg = _build_pg_llm_cfg(total_timeout=10.0, max_retries=0)
        from pgcompany.contracts.tools import ToolCallRequest
        from pgcompany.kernel.tool_compile import execute_tool
        from pgcompany.llm.registry import LLMRegistry
        from pgcompany.simulation._barrier_deciders import LLMBarrierDecider
        from pgcompany.simulation.scheduler import DiscreteEventScheduler

        t2_attempt = [0]
        t2_prompts_saw_notice: list[bool] = []
        barrier_sleeps: list[float] = []

        async def _fake_sleep(s: float) -> None:
            barrier_sleeps.append(s)

        def _probe4_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            all_text = json.dumps(body["messages"], ensure_ascii=False)
            if "doc:urgent_t2_notice" in all_text or t2_attempt[0] > 0:
                t2_attempt[0] += 1
                t2_prompts_saw_notice.append("doc:urgent_t2_notice" in all_text)
                if t2_attempt[0] == 1:
                    return httpx.Response(
                        429, headers={"Retry-After": "0.05"}, json={"error": "t2 429"}
                    )
            return _chat_wait_resp()

        async def _run_probe4() -> None:
            assert cid is not None
            async with LLMRegistry(
                llm_cfg,
                environ={"TC27_PG_KEY": "k-pg"},
                transport=httpx.MockTransport(_probe4_handler),
            ) as llm_reg:
                decider = LLMBarrierDecider(llm_reg.provider, role="actor_default")
                sched = DiscreteEventScheduler(
                    conn_factory=cf,
                    company_id=cid,
                    worker_epoch=1,
                    registry=reg,
                    decider=decider,
                    max_barrier_retries=2,
                    barrier_sleeper=_fake_sleep,
                )
                # Turn 1 commits cleanly so Turn 2 runs with delta_mode=True
                s1 = await sched.step_next_timestamp()
                assert s1 is not None and decider._turn_counts[(cid, internals[0])] == 1

                # Publish urgent doc BEFORE Turn 2
                with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as pconn:
                    with pconn.transaction(), pconn.cursor() as pcur:
                        pcur.execute(
                            "SELECT current_commit_seq FROM companies WHERE company_id = %s",
                            (cid,),
                        )
                        seq_row = pcur.fetchone()
                        assert seq_row is not None
                        cur_seq = int(seq_row[0])
                    rcpt = execute_tool(
                        pconn,
                        ToolCallRequest(
                            company_id=cid,
                            command_id="tc27h:publish_notice",
                            worker_epoch=1,
                            actor_id=internals[1],
                            observed_seq=cur_seq,
                            as_of=t1 + timedelta(minutes=5),
                            tool_name="publish_document",
                            arguments={
                                "entity_id": "doc:urgent_t2_notice",
                                "title": "Urgent T2 Notice",
                                "body": "Critical policy update visible in Turn 2.",
                                "visibility": "internal",
                            },
                            origin_kind="actor",
                        ),
                        registry=reg,
                    )
                    assert rcpt.status == "committed"

                # Turn 2: Attempt 1 gets 429 -> barrier retries -> Attempt 2 MUST still see notice!
                s2 = await sched.step_next_timestamp()
                assert s2 is not None
                assert sched.barrier_retries == 1
                assert t2_prompts_saw_notice == [True, True]

        asyncio.run(_run_probe4())

        # --- Part B: P1 #2 (Probe 5) skip_with_disclosure + 401/Budget MUST halt with 0 missed ---
        with (
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            from pgcompany.store import sim_queue_repo

            sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=cid,
                worker_epoch=1,
                scheduled_time=t3,
                phase=PHASE_DECISION,
                event_kind="turn",
                actor_id=internals[0],
                dedup_token="tc27h:t3:a0_ok",
            )
            sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=cid,
                worker_epoch=1,
                scheduled_time=t3,
                phase=PHASE_DECISION,
                event_kind="turn",
                actor_id=internals[1],
                dedup_token="tc27h:t3:a1_fatal",
            )
            cur.execute("UPDATE companies SET sim_clock = %s WHERE company_id = %s", (t3, cid))

        hashes_before_fatal = _snapshot_19_table_hashes(db_cfg.direct_dsn, cid)
        fatal_mode = ["401"]

        def _probe5_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            sys_txt = str(body["messages"][0]["content"])
            if internals[0] in sys_txt:
                # Healthy sibling tries to write a doc — MUST NOT be partially committed!
                return _chat_tool_call_resp(
                    "publish_document",
                    {
                        "entity_id": "doc:sibling_must_not_commit",
                        "title": "Should Roll Back",
                        "body": "Must never persist when sibling hits fatal error.",
                        "visibility": "internal",
                    },
                )
            if fatal_mode[0] == "401":
                return httpx.Response(401, json={"error": {"message": "invalid key"}})
            return _chat_wait_resp()

        async def _run_probe5() -> None:
            assert cid is not None
            barrier_sleeps.clear()
            with pytest.raises(BarrierTimeoutHaltError) as exc401:
                await arun_company_simulation(
                    cf,
                    company_id=cid,
                    max_ticks=1,
                    llm_config=llm_cfg,
                    confirm_live=True,
                    max_usd=1.0,
                    max_tokens=100_000,
                    barrier_timeout_policy="skip_with_disclosure",
                    max_barrier_retries=3,
                    llm_transport=httpx.MockTransport(_probe5_handler),
                    llm_environ={"TC27_PG_KEY": "k-pg"},
                    barrier_sleeper=_fake_sleep,
                )
            assert any(f.error_type == "LLMAuthError" for f in exc401.value.failures)
            assert barrier_sleeps == []
            assert _snapshot_19_table_hashes(db_cfg.direct_dsn, cid) == hashes_before_fatal

            # Same guarantee for LLMBudgetExceededError under skip_with_disclosure!
            fatal_mode[0] = "budget"
            barrier_sleeps.clear()
            with pytest.raises(BarrierTimeoutHaltError) as exc_bud:
                await arun_company_simulation(
                    cf,
                    company_id=cid,
                    max_ticks=1,
                    llm_config=llm_cfg,
                    confirm_live=True,
                    max_usd=1e-9,
                    max_tokens=1,
                    barrier_timeout_policy="skip_with_disclosure",
                    max_barrier_retries=3,
                    llm_transport=httpx.MockTransport(_probe5_handler),
                    llm_environ={"TC27_PG_KEY": "k-pg"},
                    barrier_sleeper=_fake_sleep,
                )
            assert any(f.error_type == "LLMBudgetExceededError" for f in exc_bud.value.failures)
            assert barrier_sleeps == []
            assert _snapshot_19_table_hashes(db_cfg.direct_dsn, cid) == hashes_before_fatal

            # P2: resume=False truthfully reports recovered_in_flight when an in_flight row exists!
            with (
                psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
                dconn.cursor() as dcur,
            ):
                dcur.execute(
                    "UPDATE sim_event_queue SET status = 'in_flight' "
                    "WHERE company_id = %s AND dedup_token = 'tc27h:t3:a0_ok'",
                    (cid,),
                )
            res_nr = await arun_company_simulation(
                cf,
                company_id=cid,
                max_ticks=1,
                resume=False,
            )
            assert res_nr.recovered_in_flight == 1

        asyncio.run(_run_probe5())
    finally:
        if cid is not None:
            company_purger(cid)
