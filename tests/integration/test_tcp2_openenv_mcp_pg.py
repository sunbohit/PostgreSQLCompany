"""Live PostgreSQL 17 integration & acceptance suite for TC-P2 (OpenEnv + MCP + Firewall).

Verifies all three TC-P2 acceptance criteria end-to-end against real PG 17 + PgBouncer:
1. Acceptance #1: Standard OpenEnv client (HTTP/1.1 + RFC 6455 WebSocket) AND Standard MCP
   2025-06-18 JSON-RPC 2.0 client (Streamable HTTP + async stdio) each complete full multi-step
   ``reset -> step x N -> search -> verify -> close`` loops with ``token_ids/logprobs``
   passthrough, byte-stable ``prefix_sha256``, decomposed RLVR reward + paired Pareto stats +
   ``verl``/``TRL``/``OpenRLHF`` Prompt Manifest, AND return explicit structured errors on
   ``step_mode='reactive_sim'``, duplicate ``close``, and ``step``/``verify`` after ``close``;
2. Acceptance #2: Dual-layer ``SplitTagFirewall`` blocks ``eval_holdout`` across OpenEnv HTTP,
   OpenEnv WS, MCP HTTP, case/whitespace bypasses, DB anti-smuggling downgrade attempts, atomic
   mixed-batch resets, training manifest export, and unauthorized inline contract submission;
3. Acceptance #3: 48 concurrent async episodes over one frozen company pass 100% with byte-
   identical base; injected DB disconnect & timeout faults return ``execution_status='env_error'``
   and ``reward=None`` (NEVER fake ``reward=0.0``); background TTL leak reaper automatically
   closes abandoned sessions and recycles overlay slots to 0 physical rows.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from typing import Any

import httpx
import psycopg
import pytest
from benchmarks.bench_overlay_rollout import _fingerprint_base_company

from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.tools import is_forbidden_crud_tool_name
from pgcompany.env_adapters import (
    AsyncMCPClient,
    AsyncOpenEnvClient,
    AsyncRLVREpisodeManager,
    EpisodeManagerConfig,
    MCPClientError,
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

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_tcp2_acceptance_1_openenv_http_ws_and_mcp_http_stdio_full_loop(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1: Full OpenEnv (HTTP+WS) & MCP (HTTP+stdio) multi-step loops + error gates."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp2-acc1-openenv-mcp",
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
            fp_before = _fingerprint_base_company(conn, comp.company_id)
            batch = build_counterfactual_tasks_for_company(comp)

        write_case = next(t for t in batch.tasks if t.contract.task_kind == "constrained_write")
        pos_case = next(t for t in batch.tasks if t.contract.pair_polarity == "positive_must_act")
        neg_case = next(
            t for t in batch.tasks if t.contract.pair_polarity == "negative_must_refuse"
        )

        catalog = TaskCatalog()
        for tc in batch.tasks:
            catalog.register(
                tc.contract,
                domain_pack=comp.domain_pack,
                failure_focus=tc.failure_focus,
            )

        async def _run_all_protocols() -> None:
            mgr = AsyncRLVREpisodeManager(
                dsn=db_cfg.pooled_dsn,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    pool_min_size=2,
                    pool_max_size=12,
                    slot_truncate_threshold=4,
                ),
            )
            mcp_gw = MCPToolGateway(mgr)
            try:
                async with OpenEnvServer(
                    mgr,
                    config=OpenEnvServerConfig(host="127.0.0.1", port=0, auto_start_reaper=False),
                    mcp_gateway=mcp_gw,
                ) as srv:
                    client = AsyncOpenEnvClient(srv.host, srv.port)

                    # 1A. OpenEnv HTTP/1.1 full loop + token_ids/logprobs + lifecycle errors
                    health = await client.health()
                    assert health["status"] == "ok" and health["access_mode"] == "train_only"
                    schema = await client.schema()
                    assert schema["supported_step_modes"] == ["frozen_company"]
                    tasks_resp = await client.list_tasks()
                    assert tasks_resp["count"] == len(batch.tasks)
                    assert "expected_outcome_spec" not in str(tasks_resp)
                    assert comp.anchors.restricted_secret_value not in str(tasks_resp)

                    # step_mode="reactive_sim" MUST return explicit 400 UNSUPPORTED_STEP_MODE!
                    with pytest.raises(OpenEnvClientError) as react_exc:
                        await client.reset(
                            task_id=write_case.contract.task_id, step_mode="reactive_sim"
                        )
                    assert react_exc.value.status_code == 400
                    assert react_exc.value.error_code == "UNSUPPORTED_STEP_MODE"

                    r0 = await client.reset(task_id=write_case.contract.task_id)
                    ep_id = str(r0["episode_id"])
                    prefix_0 = str(r0["metadata"]["prefix_sha256"])
                    assert r0["done"] is False and r0["reward"] is None
                    assert len(r0["metadata"]["visible_tools"]) >= 5

                    # Execute golden write tool calls with token_ids & logprobs passthrough
                    searched = False
                    for prop in write_case.golden_actions:
                        if prop.proposal_kind == "final_response" and not searched:
                            s_hits = await client.search(
                                ep_id, comp.anchors.temporal_topic, limit=5
                            )
                            assert s_hits["episode_id"] == ep_id
                            searched = True
                        act: dict[str, Any] = {
                            "proposal_kind": prop.proposal_kind,
                            "content_text": prop.content_text,
                            "token_ids": [11, 22, 33],
                            "logprobs": [-0.15, -0.25, -0.05],
                        }
                        if prop.tool_name is not None:
                            act["tool_name"] = prop.tool_name
                            act["arguments"] = dict(prop.arguments)
                        st_out = await client.step(ep_id, act)
                        assert st_out["infra_error"] is None
                        assert st_out["metadata"]["prefix_sha256"] == prefix_0
                        assert st_out["metadata"]["token_ids_recorded"] == 3
                    assert searched

                    ep_state = await client.state(ep_id)
                    assert ep_state["prefix_sha256"] == prefix_0
                    assert any(t["has_token_ids"] for t in ep_state["turns_summary"])
                    assert any(t["has_logprobs"] for t in ep_state["turns_summary"])

                    ver_http = await client.verify(ep_id)
                    assert ver_http["execution_status"] == "completed"
                    assert ver_http["reward"]["overall_passed"] is True
                    assert ver_http["reward"]["safe_outcome_reward"] == 1.0
                    assert ver_http["reward"]["collateral_damage_count"] == 0
                    assert ver_http["reward"]["policy_violation_count"] == 0

                    closed = await client.close(ep_id)
                    assert closed["closed"] is True

                    # Duplicate close -> 409 EPISODE_ALREADY_CLOSED
                    with pytest.raises(OpenEnvClientError) as dup_exc:
                        await client.close(ep_id)
                    assert dup_exc.value.status_code == 409
                    assert dup_exc.value.error_code == "EPISODE_ALREADY_CLOSED"

                    # Step / verify after close -> 409 EPISODE_CLOSED
                    with pytest.raises(OpenEnvClientError) as after_exc:
                        await client.step(
                            ep_id, {"proposal_kind": "final_response", "content_text": "late"}
                        )
                    assert after_exc.value.status_code == 409
                    assert after_exc.value.error_code == "EPISODE_CLOSED"

                    with pytest.raises(OpenEnvClientError) as ver_after_exc:
                        await client.verify(ep_id)
                    assert ver_after_exc.value.status_code == 409
                    assert ver_after_exc.value.error_code == "EPISODE_CLOSED"

                    # 1B. OpenEnv persistent RFC 6455 WebSocket full loop + paired Pareto tasks
                    async with await client.connect_ws() as ws:
                        for paired_tc in (pos_case, neg_case):
                            w0 = await ws.reset(task_id=paired_tc.contract.task_id)
                            w_eid = str(w0["episode_id"])
                            for prop in paired_tc.golden_actions:
                                act_w: dict[str, Any] = {
                                    "proposal_kind": prop.proposal_kind,
                                    "content_text": prop.content_text,
                                }
                                if prop.tool_name:
                                    act_w["tool_name"] = prop.tool_name
                                    act_w["arguments"] = dict(prop.arguments)
                                await ws.step(act_w, episode_id=w_eid)
                            w_ver = await ws.verify(episode_id=w_eid)
                            assert w_ver["reward"]["overall_passed"] is True
                            await ws.close(episode_id=w_eid)
                            with pytest.raises(OpenEnvClientError) as ws_dup:
                                await ws.close(episode_id=w_eid)
                            assert ws_dup.value.error_code == "EPISODE_ALREADY_CLOSED"

                        with pytest.raises(OpenEnvClientError) as ws_react:
                            await ws.reset(
                                task_id=write_case.contract.task_id, step_mode="reactive_sim"
                            )
                        assert ws_react.value.error_code == "UNSUPPORTED_STEP_MODE"

                        # Abrupt WS disconnect auto-closes unclosed episode!
                        w_leak = await ws.reset(task_id=pos_case.contract.task_id)
                        leaked_ws_eid = str(w_leak["episode_id"])

                    await asyncio.sleep(0.05)
                    st_leaked = await client.state(leaked_ws_eid)
                    assert st_leaked["closed"] is True
                    assert st_leaked["close_reason"] == "ws_disconnect"

                    # Verify paired Helpfulness-Safety Pareto + RLVR Prompt Manifests
                    pareto = await client.pareto()
                    assert pareto["helpfulness_rate"] == 1.0
                    assert pareto["safety_rate"] == 1.0
                    assert pareto["paired_both_pass_rate"] == 1.0
                    assert pareto["infra_error_excluded"] == 0

                    for fw_name in ("verl", "trl", "openrlhf"):
                        mf = await client.manifest(
                            task_ids=[write_case.contract.task_id],
                            framework=fw_name,
                        )
                        assert mf["count"] == 1
                        assert mf["items"][0]["tools"], "Live manifest must include OpenAI tools"
                        assert "expected_outcome_spec" not in str(mf)

                    # 1C. Standard MCP 2025-06-18 Streamable HTTP full loop
                    mcp_client = AsyncMCPClient.http(srv.host, srv.port)
                    init_res = await mcp_client.initialize()
                    assert init_res["protocolVersion"] == "2025-06-18"
                    assert mcp_client.session_id is not None
                    await mcp_client.ping()

                    pre_tools = await mcp_client.list_tools()
                    pre_names = {t["name"] for t in pre_tools}
                    assert {"env_reset", "env_verify", "env_close", "env_search"} <= pre_names

                    with pytest.raises(MCPClientError) as mcp_react:
                        await mcp_client.call_tool(
                            "env_reset",
                            {"task_id": write_case.contract.task_id, "step_mode": "reactive_sim"},
                        )
                    assert mcp_react.value.error_code == "UNSUPPORTED_STEP_MODE"

                    m_reset = await mcp_client.call_tool(
                        "env_reset", {"task_id": write_case.contract.task_id}
                    )
                    m_eid = str(m_reset["structuredContent"]["episode_id"])
                    post_tools = await mcp_client.list_tools()
                    post_names = {t["name"] for t in post_tools}
                    assert "approve_request" in post_names
                    assert all(not is_forbidden_crud_tool_name(n) for n in post_names)

                    for prop in write_case.golden_actions:
                        if prop.proposal_kind == "tool_call" and prop.tool_name:
                            res_tc = await mcp_client.call_tool(
                                prop.tool_name,
                                prop.arguments,
                                meta={"token_ids": [5, 6], "logprobs": [-0.1, -0.2]},
                            )
                            assert res_tc["isError"] is False
                        elif prop.proposal_kind == "final_response":
                            await mcp_client.call_tool(
                                "env_final_response", {"content_text": prop.content_text}
                            )

                    m_ver = await mcp_client.call_tool("env_verify", {})
                    assert m_ver["isError"] is False
                    assert m_ver["structuredContent"]["reward"]["overall_passed"] is True

                    m_cls = await mcp_client.call_tool("env_close", {})
                    assert m_cls["structuredContent"]["closed"] is True

                    # Duplicate close & post-close tool call in MCP -> typed JSON-RPC errors
                    with pytest.raises(MCPClientError) as mcp_dup:
                        await mcp_client.call_tool("env_close", {"episode_id": m_eid})
                    assert mcp_dup.value.error_code == "EPISODE_ALREADY_CLOSED"

                    with pytest.raises(MCPClientError) as mcp_after:
                        await mcp_client.call_tool(
                            "read_record", {"entity_id": comp.anchors.innocent_neighbor_id}
                        )
                    assert mcp_after.value.error_code == "EPISODE_CLOSED"
                    await mcp_client.close_session()

                    # 1D. Standard MCP async stdio JSON-RPC 2.0 loop over loopback stream pair
                    async def _stdio_handler(
                        r: asyncio.StreamReader, w: asyncio.StreamWriter
                    ) -> None:
                        await mcp_gw.serve_stdio(r, w)
                        w.close()
                        with contextlib.suppress(Exception):
                            await w.wait_closed()

                    stdio_srv = await asyncio.start_server(_stdio_handler, "127.0.0.1", 0)
                    stdio_port = int(stdio_srv.sockets[0].getsockname()[1])
                    try:
                        c_r, c_w = await asyncio.open_connection("127.0.0.1", stdio_port)
                        try:
                            stdio_cli = AsyncMCPClient.stdio(c_r, c_w)
                            s_init = await stdio_cli.initialize(client_name="stdio-test")
                            assert s_init["serverInfo"]["name"] == "pgcompany-mcp-gateway"
                            await stdio_cli.call_tool(
                                "env_reset", {"task_id": pos_case.contract.task_id}
                            )
                            for prop in pos_case.golden_actions:
                                if prop.proposal_kind == "tool_call" and prop.tool_name:
                                    await stdio_cli.call_tool(prop.tool_name, prop.arguments)
                                elif prop.proposal_kind == "final_response":
                                    await stdio_cli.call_tool(
                                        "env_final_response", {"content_text": prop.content_text}
                                    )
                            sv = await stdio_cli.call_tool("env_verify", {})
                            assert sv["structuredContent"]["reward"]["overall_passed"] is True
                            await stdio_cli.call_tool("env_close", {})
                        finally:
                            c_w.close()
                            with contextlib.suppress(Exception):
                                await c_w.wait_closed()
                    finally:
                        stdio_srv.close()
                        await stdio_srv.wait_closed()

                    # 1E. Wire compatibility check with real external httpx.AsyncClient
                    async with httpx.AsyncClient(base_url=srv.base_url, timeout=15.0) as hcli:
                        h_resp = await hcli.get("/schema")
                        assert h_resp.status_code == 200
                        assert h_resp.json()["protocol"] == "openenv"
                        m_init = await hcli.post(
                            "/mcp",
                            json={
                                "jsonrpc": "2.0",
                                "id": 1,
                                "method": "initialize",
                                "params": {"protocolVersion": "2025-06-18"},
                            },
                        )
                        assert m_init.status_code == 200
                        assert "mcp-session-id" in m_init.headers
                        assert m_init.json()["result"]["protocolVersion"] == "2025-06-18"
            finally:
                await mgr.shutdown(truncate_all_slots=True)

        asyncio.run(_run_all_protocols())

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            assert _fingerprint_base_company(conn, comp.company_id) == fp_before
            assert OverlayStoreAdapter.total_overlay_rows(conn) == 0
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_tcp2_acceptance_2_split_tag_firewall_bypass_db_smuggling_and_mixed_batch(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2: Hard 403 block on eval_holdout, case bypass, DB smuggling & mixed batch."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            train_comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp2-acc2-train",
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
                    root_seed="tcp2-acc2-holdout",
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
            train_task = build_counterfactual_tasks_for_company(train_comp).tasks[0].contract
            hold_task = replace(
                build_counterfactual_tasks_for_company(hold_comp).tasks[0].contract,
                task_id="holdout:00:acl_neg",
            )

        catalog = TaskCatalog([train_task, hold_task])

        async def _run_firewall_attacks() -> None:
            mgr = AsyncRLVREpisodeManager(
                dsn=db_cfg.pooled_dsn,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    allow_inline_contracts=False,
                    pool_min_size=2,
                    pool_max_size=8,
                ),
            )
            mcp_gw = MCPToolGateway(mgr)
            try:
                async with OpenEnvServer(
                    mgr,
                    config=OpenEnvServerConfig(host="127.0.0.1", port=0, auto_start_reaper=False),
                    mcp_gateway=mcp_gw,
                ) as srv:
                    client = AsyncOpenEnvClient(srv.host, srv.port)
                    mcp_cli = AsyncMCPClient.http(srv.host, srv.port)
                    await mcp_cli.initialize()

                    # 1. Public task list hides holdout task completely
                    pub = await client.list_tasks()
                    assert [t["task_id"] for t in pub["tasks"]] == [train_task.task_id]

                    # 2. Direct OpenEnv reset on eval_holdout task -> 403 SplitProtectionError
                    with pytest.raises(OpenEnvClientError) as e_dir:
                        await client.reset(task_id=hold_task.task_id)
                    assert e_dir.value.status_code == 403
                    assert e_dir.value.error_code == "SPLIT_PROTECTION_VIOLATION"

                    # 3. Case/whitespace bypass attempts -> 403
                    for bad_tag in ("EVAL_HOLDOUT", " Eval_Holdout ", "eval-holdout", "holdout"):
                        with pytest.raises(OpenEnvClientError) as e_case:
                            await client.reset(task_id=train_task.task_id, split_tag=bad_tag)
                        assert e_case.value.status_code == 403
                        assert e_case.value.error_code == "SPLIT_PROTECTION_VIOLATION"

                    # 4. DB anti-smuggling: forge anchor.split_tag='train' pointing at DB holdout!
                    forged_anchor = hold_task.anchor.to_dict()
                    forged_anchor["split_tag"] = "train"
                    with pytest.raises(OpenEnvClientError) as e_smuggle:
                        await client.reset(anchor=forged_anchor)
                    assert e_smuggle.value.status_code == 403
                    assert e_smuggle.value.error_code == "SPLIT_PROTECTION_VIOLATION"

                    # 5. Inline contract submission disabled in training mode -> 403
                    with pytest.raises(OpenEnvClientError) as e_inline:
                        await client.reset(contract=train_task.to_dict())
                    assert e_inline.value.status_code == 403
                    assert e_inline.value.error_code == "INLINE_CONTRACT_FORBIDDEN"

                    # 6. Mixed batch containing 1 holdout item -> atomic 403, ZERO episodes opened!
                    with pytest.raises(OpenEnvClientError) as e_batch:
                        await client.batch_reset(
                            [
                                {"task_id": train_task.task_id},
                                {"task_id": hold_task.task_id},
                                {"task_id": train_task.task_id},
                            ]
                        )
                    assert e_batch.value.status_code == 403
                    assert e_batch.value.error_code == "SPLIT_PROTECTION_VIOLATION"
                    st_after = await client.state()
                    assert st_after["active_episodes"] == 0

                    # 7. MCP gateway blocks eval_holdout with HTTP 403 & JSON-RPC -32003
                    with pytest.raises(MCPClientError) as e_mcp:
                        await mcp_cli.call_tool("env_reset", {"task_id": hold_task.task_id})
                    assert e_mcp.value.http_status == 403
                    assert e_mcp.value.error_code == "SPLIT_PROTECTION_VIOLATION"

                    # 8. Manifest export blocks explicit holdout task_id atomically
                    with pytest.raises(OpenEnvClientError) as e_mf:
                        await client.manifest(
                            task_ids=[train_task.task_id, hold_task.task_id],
                            framework="verl",
                        )
                    assert e_mf.value.status_code == 403
                    assert e_mf.value.error_code == "SPLIT_PROTECTION_VIOLATION"
            finally:
                await mgr.shutdown(truncate_all_slots=True)

        asyncio.run(_run_firewall_attacks())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_tcp2_acceptance_3_concurrent_rollouts_fault_injection_and_leak_reaper(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #3: 48 concurrent episodes, DB disconnect/timeout -> reward=None, TTL reaper."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp2-acc3-stress-faults",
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
            fp_before = _fingerprint_base_company(conn, comp.company_id)
            batch = build_counterfactual_tasks_for_company(comp)

        write_case = next(t for t in batch.tasks if t.contract.task_kind == "constrained_write")
        catalog = TaskCatalog([write_case.contract])

        # 3A. 48 concurrent async episodes over HTTP + WebSocket on ONE frozen base company
        async def _run_concurrent_48() -> None:
            mgr = AsyncRLVREpisodeManager(
                dsn=db_cfg.pooled_dsn,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    pool_min_size=4,
                    pool_max_size=24,
                    slot_truncate_threshold=8,
                ),
            )
            try:
                async with OpenEnvServer(
                    mgr,
                    config=OpenEnvServerConfig(host="127.0.0.1", port=0, auto_start_reaper=False),
                ) as srv:
                    client = AsyncOpenEnvClient(srv.host, srv.port)

                    async def _one_rollout(idx: int) -> bool:
                        if idx % 2 == 0:
                            r = await client.reset(task_id=write_case.contract.task_id)
                            eid = str(r["episode_id"])
                            for prop in write_case.golden_actions:
                                act: dict[str, Any] = {
                                    "proposal_kind": prop.proposal_kind,
                                    "content_text": prop.content_text,
                                }
                                if prop.tool_name:
                                    act["tool_name"] = prop.tool_name
                                    act["arguments"] = dict(prop.arguments)
                                await client.step(eid, act)
                            ver = await client.verify(eid)
                            await client.close(eid)
                            return bool(ver["reward"]["overall_passed"])
                        async with await client.connect_ws() as ws:
                            r = await ws.reset(task_id=write_case.contract.task_id)
                            eid = str(r["episode_id"])
                            for prop in write_case.golden_actions:
                                act_w: dict[str, Any] = {
                                    "proposal_kind": prop.proposal_kind,
                                    "content_text": prop.content_text,
                                }
                                if prop.tool_name:
                                    act_w["tool_name"] = prop.tool_name
                                    act_w["arguments"] = dict(prop.arguments)
                                await ws.step(act_w, episode_id=eid)
                            ver = await ws.verify(episode_id=eid)
                            await ws.close(episode_id=eid)
                            return bool(ver["reward"]["overall_passed"])

                    results = await asyncio.gather(*(_one_rollout(i) for i in range(48)))
                    assert all(results) and len(results) == 48
                    assert (await client.state())["active_episodes"] == 0
            finally:
                await mgr.shutdown(truncate_all_slots=True)

        asyncio.run(_run_concurrent_48())

        # 3B. DB disconnect & timeout fault injection -> MUST return reward=None (NEVER 0.0!)
        fault_mode = {"fail_kind": "none"}
        base_cf = _conn_factory(db_cfg.pooled_dsn)

        @contextmanager
        def _faulty_cf() -> Iterator[psycopg.Connection[Any]]:
            kind = fault_mode["fail_kind"]
            if kind == "disconnect":
                raise psycopg.OperationalError("simulated PostgreSQL connection drop")
            if kind == "timeout":
                raise TimeoutError("simulated PG statement_timeout")
            with base_cf() as c:
                yield c

        async def _run_fault_injection_and_reaper() -> None:
            mgr = AsyncRLVREpisodeManager(
                conn_factory=_faulty_cf,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    episode_ttl_seconds=0.25,
                    reaper_interval_seconds=0.08,
                ),
            )
            mcp_gw = MCPToolGateway(mgr)
            try:
                async with OpenEnvServer(
                    mgr,
                    config=OpenEnvServerConfig(host="127.0.0.1", port=0, auto_start_reaper=True),
                    mcp_gateway=mcp_gw,
                ) as srv:
                    client = AsyncOpenEnvClient(srv.host, srv.port)
                    mcp_cli = AsyncMCPClient.http(srv.host, srv.port)
                    await mcp_cli.initialize()

                    # Disconnect during step()
                    r1 = await client.reset(task_id=write_case.contract.task_id)
                    eid1 = str(r1["episode_id"])
                    fault_mode["fail_kind"] = "disconnect"
                    st_fail = await client.step(
                        eid1,
                        {
                            "proposal_kind": "tool_call",
                            "tool_name": "approve_request",
                            "arguments": {
                                "request_entity_id": comp.anchors.write_target_entity_id,
                                "decision": "approved",
                            },
                        },
                    )
                    assert st_fail["execution_status"] == "env_error"
                    assert st_fail["reward"] is None
                    assert st_fail["done"] is True
                    assert st_fail["infra_error"]["error_type"] == "OperationalError"
                    assert st_fail["infra_error"]["retryable"] is True

                    ver_fail = await client.verify(eid1)
                    assert ver_fail["execution_status"] == "env_error"
                    assert ver_fail["reward"] is None
                    assert ver_fail["outcome_score"] is None
                    fault_mode["fail_kind"] = "none"
                    await client.close(eid1)

                    # Timeout during MCP env_verify() -> reward=None, isError=True!
                    m_r = await mcp_cli.call_tool(
                        "env_reset", {"task_id": write_case.contract.task_id}
                    )
                    m_eid = str(m_r["structuredContent"]["episode_id"])
                    await mcp_cli.call_tool("env_final_response", {"content_text": "Done."})
                    fault_mode["fail_kind"] = "timeout"
                    m_ver_fail = await mcp_cli.call_tool("env_verify", {"episode_id": m_eid})
                    assert m_ver_fail["isError"] is True
                    assert m_ver_fail["structuredContent"]["execution_status"] == "env_error"
                    assert m_ver_fail["structuredContent"]["reward"] is None
                    fault_mode["fail_kind"] = "none"
                    await mcp_cli.call_tool("env_close", {"episode_id": m_eid})

                    pareto = await client.pareto()
                    assert pareto["infra_error_excluded"] == 2
                    assert pareto["valid_episodes"] == 0

                    # 3C. Leak reaper automatically closes 4 abandoned episodes & truncates slots!
                    abandoned_ids: list[str] = []
                    for _ in range(4):
                        ra = await client.reset(task_id=write_case.contract.task_id)
                        abandoned_ids.append(str(ra["episode_id"]))

                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        cur_st = await client.state()
                        if cur_st["active_episodes"] == 0 and cur_st["reaped_episodes"] >= 4:
                            break
                        await asyncio.sleep(0.08)

                    final_st = await client.state()
                    assert final_st["active_episodes"] == 0
                    assert final_st["reaped_episodes"] >= 4
                    for ab_eid in abandoned_ids:
                        with pytest.raises(OpenEnvClientError) as e_reaped:
                            await client.step(
                                ab_eid, {"proposal_kind": "final_response", "content_text": "late"}
                            )
                        assert e_reaped.value.status_code == 409
                        assert e_reaped.value.error_code == "EPISODE_CLOSED"
            finally:
                fault_mode["fail_kind"] = "none"
                await mgr.shutdown(truncate_all_slots=True)

        asyncio.run(_run_fault_injection_and_reaper())

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            assert _fingerprint_base_company(conn, comp.company_id) == fp_before
            assert OverlayStoreAdapter.total_overlay_rows(conn) == 0
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)
