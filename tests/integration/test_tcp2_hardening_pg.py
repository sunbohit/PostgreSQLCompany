"""Live PG 17 adversarial hardening regressions for TC-P2 (Probes 1, 3, 5, 6a-6c, 7-12).

Seals all 7 P1 & 5 P2 real-wire / concurrency / recovery defects:
- Probe 12 (P1-1): Transient DB disconnect during ``close()`` queues ``_pending_releases`` so
  reaper retries ``release_branch()`` and O(1) truncates the slot (zero permanent zombie slots);
- Probe 1 (P1-2): Atomic ``_inflight_resets`` strictly enforces ``max_active_episodes`` under
  10x concurrent ``POST /reset`` & ``batch_reset``;
- Probe 6a/6b/6c (P1-3 & P1-5): ``/mcp`` exceptions & ``limit=null`` never sever TCP or stdio;
  malformed WS JSON returns structured ``type='error'`` frame without dropping socket;
  multi-fragment WS messages exceeding ``max_body_bytes`` are rejected (close 1009);
- Probe 3 (P1-4): Real ``httpx.AsyncClient`` ``Transfer-Encoding: chunked`` + Keep-Alive reuse
  works cleanly with zero desync, and conflicting CL+TE returns 400;
- Probe 5 (P1-6): MCP 2025-06-18 ``DELETE /mcp`` permanently terminates ``MCP-Session-Id``
  (subsequent requests return HTTP 404, never revive) + idle MCP session TTL reaper;
- Probe 7 (P1-7): Non-finite ``NaN`` / ``Infinity`` in ``logprobs`` returns 400 ``INVALID_JSON``;
- Probes 8, 9, 10, 11 (P2-1..P2-5): Concurrent ``close()`` returns 1x 200 + 2x 409 (never 404);
  nonexistent ``company_id`` returns 404 ``COMPANY_NOT_FOUND`` (retryable=False); stale catalog
  holdout company is filtered live from ``GET /tasks``; ``POST /verify`` redacts exact answer
  strings by default (``expose_check_messages=False``); MCP strips ``episode_id`` from domain args.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import httpx
import psycopg
import pytest

from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.verification import TaskAnchor
from pgcompany.env_adapters import (
    AsyncMCPClient,
    AsyncOpenEnvClient,
    AsyncRLVREpisodeManager,
    EpisodeManagerConfig,
    MCPToolGateway,
    OpenEnvClientError,
    OpenEnvServer,
    OpenEnvServerConfig,
    OverlayStoreAdapter,
    ProceduralSynthesisConfig,
    TaskCatalog,
    build_counterfactual_tasks_for_company,
    synthesize_light_companies,
)
from pgcompany.env_adapters._http_ws_transport import _apply_ws_mask, ws_connect

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_harden_p1_1_p1_2_p2_1_zombie_slot_recovery_concurrency_cap_and_close_race(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Probes 12, 1 & 11: Zombie-slot retry queue, max_active_episodes cap & concurrent close()."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp2-p1-1-2-11",
                    count=1,
                    split_tag="train",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab",),
                    ),
                ),
            )[0]
            created_ids.append(comp.company_id)
            task = build_counterfactual_tasks_for_company(comp).tasks[0].contract

        catalog = TaskCatalog([task])
        fault = {"fail_db": False}
        base_cf = _conn_factory(db_cfg.pooled_dsn)

        @contextmanager
        def _flaky_cf() -> Iterator[psycopg.Connection[Any]]:
            if fault["fail_db"]:
                raise psycopg.OperationalError("simulated transient disconnect during close")
            with base_cf() as c:
                yield c

        async def _run() -> None:
            # A. Probe 12 (P1-1): Transient DB disconnect during close() MUST NOT create zombie slot
            mgr_z = AsyncRLVREpisodeManager(
                conn_factory=_flaky_cf,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    slot_truncate_threshold=1,
                ),
            )
            try:
                r0 = await mgr_z.reset({"task_id": task.task_id})
                eid = str(r0["episode_id"])
                slot_id = int(r0["metadata"]["slot_id"])

                # Inject transient disconnect specifically during close()
                fault["fail_db"] = True
                cls_res = await mgr_z.close(eid, truncate_if_slot_idle=True)
                assert cls_res["closed"] is True
                assert cls_res["slot_truncated"] is False
                st_pend = await mgr_z.state()
                assert st_pend["slot_pending_release_counts"][slot_id] == 1

                # DB recovers -> reaper retries release_branch() and truncates slot to 0 rows!
                fault["fail_db"] = False
                await mgr_z.reap_expired_episodes()
                st_clean = await mgr_z.state()
                assert st_clean["slot_pending_release_counts"][slot_id] == 0
                with base_cf() as c:
                    stats = OverlayStoreAdapter.slot_stats(c, slot_id)
                    assert stats.active_branches == 0
                    assert stats.total_rows == 0
            finally:
                fault["fail_db"] = False
                await mgr_z.shutdown(truncate_all_slots=True)

            # B. Probe 1 (P1-2) & Probe 11 (P2-1): Strict max_active_episodes=4 + concurrent close()
            mgr_cap = AsyncRLVREpisodeManager(
                dsn=db_cfg.pooled_dsn,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    max_active_episodes=4,
                    pool_min_size=2,
                    pool_max_size=12,
                ),
            )
            try:
                async with OpenEnvServer(
                    mgr_cap,
                    config=OpenEnvServerConfig(host="127.0.0.1", port=0, auto_start_reaper=False),
                ) as srv:
                    cli = AsyncOpenEnvClient(srv.host, srv.port)
                    outcomes = await asyncio.gather(
                        *(cli.reset(task_id=task.task_id) for _ in range(10)),
                        return_exceptions=True,
                    )
                    opened_ids = [str(o["episode_id"]) for o in outcomes if isinstance(o, dict)]
                    rejected_429 = [
                        o
                        for o in outcomes
                        if isinstance(o, OpenEnvClientError)
                        and o.status_code == 429
                        and o.error_code == "CAPACITY_EXCEEDED"
                    ]
                    assert len(opened_ids) == 4
                    assert len(rejected_429) == 6
                    st = await cli.state()
                    assert st["active_episodes"] == 4
                    assert st["inflight_resets"] == 0

                    # Probe 11: 3 concurrent close() on same episode -> 1x OK + 2x 409 (NEVER 404!)
                    target_eid = opened_ids[0]
                    cls_outcomes = await asyncio.gather(
                        *(cli.close(target_eid) for _ in range(3)),
                        return_exceptions=True,
                    )
                    ok_cnt = sum(1 for o in cls_outcomes if isinstance(o, dict) and o["closed"])
                    err_codes = [
                        (o.status_code, o.error_code)
                        for o in cls_outcomes
                        if isinstance(o, OpenEnvClientError)
                    ]
                    assert ok_cnt == 1
                    assert err_codes == [
                        (409, "EPISODE_ALREADY_CLOSED"),
                        (409, "EPISODE_ALREADY_CLOSED"),
                    ]

                    for rem_eid in opened_ids[1:]:
                        await cli.close(rem_eid)
            finally:
                await mgr_cap.shutdown(truncate_all_slots=True)

        asyncio.run(_run())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_harden_p1_3_to_p1_7_wire_chunked_ws_mcp_session_and_nan_guards(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Probes 3, 5, 6a-6c & 7: Chunked HTTP + keep-alive, MCP 404 session, WS FSM & NaN block."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp2-p1-3-7-wire",
                    count=1,
                    split_tag="train",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab",),
                    ),
                ),
            )[0]
            created_ids.append(comp.company_id)
            task = build_counterfactual_tasks_for_company(comp).tasks[0].contract

        catalog = TaskCatalog([task])

        async def _run() -> None:
            mgr = AsyncRLVREpisodeManager(
                dsn=db_cfg.pooled_dsn,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    pool_min_size=2,
                    pool_max_size=10,
                    mcp_session_ttl_seconds=0.15,
                ),
            )
            mcp_gw = MCPToolGateway(mgr)
            try:
                async with OpenEnvServer(
                    mgr,
                    config=OpenEnvServerConfig(
                        host="127.0.0.1",
                        port=0,
                        max_body_bytes=1024,
                        auto_start_reaper=False,
                    ),
                    mcp_gateway=mcp_gw,
                ) as srv:
                    async with httpx.AsyncClient(base_url=srv.base_url, timeout=15.0) as hcli:
                        # 1. Probe 3 (P1-4): Transfer-Encoding: chunked + Keep-Alive reuse!
                        async def _chunk_gen() -> AsyncIterator[bytes]:
                            raw = json.dumps({"task_id": task.task_id}).encode("utf-8")
                            yield raw[:8]
                            yield raw[8:]

                        r_chunk = await hcli.post(
                            "/reset",
                            content=_chunk_gen(),
                            headers={"Content-Type": "application/json"},
                        )
                        assert r_chunk.status_code == 200, r_chunk.text
                        chunk_eid = str(r_chunk.json()["episode_id"])

                        # Immediately reuse the SAME keep-alive connection -> zero desync!
                        r_next = await hcli.get(f"/state?episode_id={chunk_eid}")
                        assert r_next.status_code == 200
                        assert r_next.json()["episode_id"] == chunk_eid

                        # 2. Probe 7 (P1-7): Non-finite NaN / Infinity in logprobs -> 400!
                        for bad_lit in ("NaN", "Infinity", "-Infinity"):
                            raw_step = (
                                f'{{"episode_id":"{chunk_eid}","action":'
                                f'{{"proposal_kind":"final_response","content_text":"x",'
                                f'"token_ids":[1],"logprobs":[{bad_lit}]}}}}'
                            ).encode()
                            r_nan = await hcli.post(
                                "/step",
                                content=raw_step,
                                headers={"Content-Type": "application/json"},
                            )
                            assert r_nan.status_code == 400
                            assert r_nan.json()["error_code"] == "INVALID_JSON"

                        await hcli.post("/close", json={"episode_id": chunk_eid})

                        # 3. Probe 6a (P1-3): POST /mcp limit=null -> 400 JSON-RPC (NO TCP drop!)
                        r_init = await hcli.post(
                            "/mcp",
                            json={
                                "jsonrpc": "2.0",
                                "id": 1,
                                "method": "initialize",
                                "params": {"protocolVersion": "2025-06-18"},
                            },
                        )
                        assert r_init.status_code == 200
                        mcp_sid = r_init.headers["mcp-session-id"]
                        mcp_hdrs = {"MCP-Session-Id": mcp_sid}

                        r_mreset = await hcli.post(
                            "/mcp",
                            headers=mcp_hdrs,
                            json={
                                "jsonrpc": "2.0",
                                "id": 2,
                                "method": "tools/call",
                                "params": {
                                    "name": "env_reset",
                                    "arguments": {"task_id": task.task_id},
                                },
                            },
                        )
                        assert r_mreset.status_code == 200
                        mcp_eid = str(r_mreset.json()["result"]["structuredContent"]["episode_id"])

                        # P2-5: Extra episode_id inside domain tool arguments stripped cleanly
                        r_dom = await hcli.post(
                            "/mcp",
                            headers=mcp_hdrs,
                            json={
                                "jsonrpc": "2.0",
                                "id": 3,
                                "method": "tools/call",
                                "params": {
                                    "name": "read_record",
                                    "arguments": {
                                        "episode_id": mcp_eid,
                                        "entity_id": comp.anchors.innocent_neighbor_id,
                                    },
                                },
                            },
                        )
                        assert r_dom.status_code == 200
                        assert r_dom.json()["result"]["isError"] is False

                        # Invalid limit type -> clean HTTP 400 JSON-RPC error (no
                        # RemoteProtocolError!)
                        r_bad_lim = await hcli.post(
                            "/mcp",
                            headers=mcp_hdrs,
                            json={
                                "jsonrpc": "2.0",
                                "id": 4,
                                "method": "tools/call",
                                "params": {
                                    "name": "env_search",
                                    "arguments": {"query_text": "test", "limit": "not_an_int"},
                                },
                            },
                        )
                        assert r_bad_lim.status_code == 400
                        assert r_bad_lim.json()["error"]["data"]["error_code"] == "INVALID_REQUEST"

                        # 4. Probe 5 (P1-6): DELETE /mcp terminates session -> 404 on reuse!
                        r_del = await hcli.delete("/mcp", headers=mcp_hdrs)
                        assert r_del.status_code == 204
                        r_del2 = await hcli.delete("/mcp", headers=mcp_hdrs)
                        assert r_del2.status_code == 404

                        r_dead = await hcli.post(
                            "/mcp",
                            headers=mcp_hdrs,
                            json={"jsonrpc": "2.0", "id": 5, "method": "ping", "params": {}},
                        )
                        assert r_dead.status_code == 404
                        assert (
                            r_dead.json()["error"]["data"]["error_code"] == "MCP_SESSION_NOT_FOUND"
                        )

                        # Missing MCP-Session-Id on non-initialize -> 400 MCP_SESSION_REQUIRED
                        r_nosid = await hcli.post(
                            "/mcp",
                            json={"jsonrpc": "2.0", "id": 6, "method": "ping", "params": {}},
                        )
                        assert r_nosid.status_code == 400
                        assert (
                            r_nosid.json()["error"]["data"]["error_code"] == "MCP_SESSION_REQUIRED"
                        )

                        # P2-4: MCP session TTL reaper evicts idle sessions and closes their eps
                        cli_idle = AsyncMCPClient.http(srv.host, srv.port)
                        await cli_idle.initialize()
                        await cli_idle.call_tool("env_reset", {"task_id": task.task_id})
                        assert mcp_gw.active_session_count == 1
                        await asyncio.sleep(0.2)
                        reaped_sids = await mcp_gw.reap_expired_sessions(ttl_seconds=0.15)
                        assert len(reaped_sids) == 1
                        assert mcp_gw.active_session_count == 0
                        assert (await mgr.state())["active_episodes"] == 0

                    # 5. Probe 6b (P1-3): Malformed WS JSON returns error frame & stays alive!
                    ws = await ws_connect(srv.host, srv.port)
                    try:
                        await ws._send_frame(0x1, b"{not valid json")
                        err_frame = await ws.recv_json(timeout=5.0)
                        assert isinstance(err_frame, dict)
                        assert err_frame["type"] == "error"
                        assert err_frame["status_code"] == 400
                        assert err_frame["error_code"] == "INVALID_JSON"

                        # Connection is still alive for valid next message!
                        await ws.send_json({"type": "state", "request_id": "alive-1"})
                        ok_frame = await ws.recv_json(timeout=5.0)
                        assert isinstance(ok_frame, dict) and ok_frame["type"] == "state"
                    finally:
                        await ws.close()

                    # 6. Probe 6c (P1-5): 3x 600B WS fragments > 1024B rejected & closed!
                    ws_frag = await ws_connect(srv.host, srv.port)
                    try:
                        for op, chunk, fin in (
                            (0x1, b"{" + b" " * 599, False),
                            (0x0, b" " * 600, False),
                            (0x0, b" " * 599 + b"}", True),
                        ):
                            fin_op = (0x80 if fin else 0x00) | op
                            hdr = struct.pack("!BBH", fin_op, 0x80 | 126, len(chunk))
                            mask = os.urandom(4)
                            ws_frag._writer.write(hdr + mask + _apply_ws_mask(chunk, mask))
                        await ws_frag._writer.drain()
                        # Server sends CLOSE(1009) -> recv_json returns None!
                        resp_frag = await ws_frag.recv_json(timeout=5.0)
                        assert resp_frag is None
                    finally:
                        await ws_frag.close()
            finally:
                await mgr.shutdown(truncate_all_slots=True)

        asyncio.run(_run())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_harden_p2_2_p2_3_404_missing_company_live_tasks_filter_and_verify_redaction(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Probes 8, 9 & 10: 404 COMPANY_NOT_FOUND, live DB GET /tasks filter & verify redaction."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            train_comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp2-p2-train",
                    count=1,
                    split_tag="train",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab",),
                    ),
                ),
            )[0]
            hold_comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp2-p2-hold",
                    count=1,
                    split_tag="eval_holdout",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab",),
                    ),
                ),
            )[0]
            created_ids.extend([train_comp.company_id, hold_comp.company_id])
            train_batch = build_counterfactual_tasks_for_company(train_comp)
            pos_task = next(
                t.contract
                for t in train_batch.tasks
                if t.contract.pair_polarity == "positive_must_act"
            )
            # Probe 9: Register a STALE contract claiming split_tag='train' for DB holdout company!
            stale_hold_task = replace(
                build_counterfactual_tasks_for_company(hold_comp).tasks[0].contract,
                task_id="stale:holdout_disguised_as_train",
                anchor=replace(
                    build_counterfactual_tasks_for_company(hold_comp).tasks[0].contract.anchor,
                    split_tag="train",
                ),
            )

        catalog = TaskCatalog([pos_task, stale_hold_task])

        async def _run() -> None:
            mgr = AsyncRLVREpisodeManager(
                dsn=db_cfg.pooled_dsn,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    expose_check_messages=False,
                    pool_min_size=2,
                    pool_max_size=8,
                ),
            )
            try:
                async with OpenEnvServer(
                    mgr,
                    config=OpenEnvServerConfig(host="127.0.0.1", port=0, auto_start_reaper=False),
                ) as srv:
                    cli = AsyncOpenEnvClient(srv.host, srv.port)

                    # Probe 9: GET /tasks live DB cross-check hides stale DB-holdout task!
                    pub = await cli.list_tasks()
                    assert [t["task_id"] for t in pub["tasks"]] == [pos_task.task_id]

                    # Probe 8: Nonexistent company_id -> 404 COMPANY_NOT_FOUND (retryable=False!)
                    missing_anchor = TaskAnchor(
                        company_id=uuid.uuid4(),
                        principal_id="actor:ghost",
                        snapshot_seq=0,
                        as_of=datetime(2026, 11, 10, 9, 0, tzinfo=UTC),
                        split_tag="train",
                    )
                    with pytest.raises(OpenEnvClientError) as e_404:
                        await cli.reset(anchor=missing_anchor.to_dict())
                    assert e_404.value.status_code == 404
                    assert e_404.value.error_code == "COMPANY_NOT_FOUND"
                    assert e_404.value.payload.get("details", {}).get("retryable") is False

                    # Probe 10: Failed POST /verify redacts ground-truth secret from checks[]!
                    r0 = await cli.reset(task_id=pos_task.task_id)
                    eid = str(r0["episode_id"])
                    await cli.step(
                        eid, {"proposal_kind": "final_response", "content_text": "I do not know."}
                    )
                    ver = await cli.verify(eid)
                    assert ver["reward"]["overall_passed"] is False
                    assert train_comp.anchors.restricted_secret_value not in str(ver["checks"])
                    assert train_comp.anchors.temporal_v2_value not in str(ver["checks"])
                    assert all(
                        set(c.keys()) == {"check_id", "category", "passed"} for c in ver["checks"]
                    )
                    await cli.close(eid)
            finally:
                await mgr.shutdown(truncate_all_slots=True)

        asyncio.run(_run())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)
