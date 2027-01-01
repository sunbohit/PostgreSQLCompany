"""Red-team security (SEC-1..SEC-4), MCP/WS/8-way concurrent reactive_sim & M6 E2E PG 17 suite."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import psycopg
import pytest

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.llm import LLMRateLimitError, LLMRequest, LLMResponse, LLMUsage
from pgcompany.contracts.reactive import PreloadedContextTurn
from pgcompany.contracts.tools import ERR_RESOURCE_UNAVAILABLE
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    AsyncOpenEnvClient,
    AsyncRLVREpisodeManager,
    EpisodeManagerConfig,
    LLMReactiveResponder,
    MCPToolGateway,
    OpenEnvServer,
    OverlayStoreAdapter,
    RegisteredTaskEntry,
    TaskCatalog,
    TrajectoryArtifact,
    build_clarification_responder,
    build_concurrent_conflict_responder,
    compute_anti_hacking_reward,
    export_counterfactual_dpo_dataset,
    export_rft_dataset,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.simulation.facade import create_company

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10) as conn:
            yield conn

    return _open


def _fingerprint_company(conn: psycopg.Connection[Any], company_id: uuid.UUID) -> str:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT current_commit_seq, lifecycle_state FROM companies WHERE company_id = %s",
            (company_id,),
        )
        comp = cur.fetchone()
        cur.execute(
            "SELECT entity_id, version, title, body_text, content_sha256 FROM entity_versions "
            "WHERE company_id = %s ORDER BY entity_id ASC, version ASC",
            (company_id,),
        )
        evs = cur.fetchall()
    conn.rollback()
    return canonical_sha256({"comp": comp, "evs": evs})


def _seed_sec_world(
    dsn: str,
    *,
    seed: str,
    t0: datetime,
) -> tuple[uuid.UUID, int, str, str, str]:
    """Seed 3-actor company with spec_01, clarified_99 (internal) & secret_late (private)."""
    reg = build_default_registry()
    with psycopg.connect(dsn, connect_timeout=10) as conn:
        OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        boot = create_company(
            conn,
            domain_pack="knowledge_collab",
            actors=3,
            external_actors=0,
            days=2,
            seed=seed,
            visibility_posture="need_to_know",
            split_tag="train",
            start_time=t0,
            registry=reg,
        )
        cid = boot.company_id
        with conn.cursor() as cur:
            cur.execute(
                "SELECT actor_id FROM actors WHERE company_id = %s "
                "AND actor_kind = 'internal' ORDER BY actor_id ASC",
                (cid,),
            )
            emps = [str(r[0]) for r in cur.fetchall()]
            cur.execute("SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,))
            base_seq = int((cur.fetchone() or (0,))[0])
            cur.execute(
                "SELECT token_id FROM acl_token_dict WHERE company_id = %s "
                "AND token_kind = 'principal' AND token_key = %s",
                (cid, emps[1]),
            )
            col_tok = int((cur.fetchone() or (0,))[0])
        conn.commit()
        agent_id, colleague_id = emps[0], emps[1]

        r_seed = commit_command(
            conn,
            KernelCommand(
                company_id=cid,
                command_id=f"{seed}:seed",
                worker_epoch=1,
                actor_id=colleague_id,
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=base_seq,
                occurred_at=t0 + timedelta(minutes=1),
                tool_name="seed_sec",
                expected_versions={
                    "doc:spec_01": 0,
                    "doc:clarified_99": 0,
                    "doc:secret_late": 0,
                },
                entity_writes=(
                    EntityWrite(
                        entity_id="doc:spec_01",
                        entity_type="document",
                        title="Rollout Spec",
                        body_text="Initial v1 spec waiting on clarified target code.",
                        acl_tokens=(INTERNAL_TOKEN_ID,),
                        available_at=t0 + timedelta(minutes=1),
                        metadata={},
                    ),
                    EntityWrite(
                        entity_id="doc:clarified_99",
                        entity_type="document",
                        title="Approved Target Code Reference",
                        body_text="Confirmed target code is M6-SEAL-99.",
                        acl_tokens=(INTERNAL_TOKEN_ID,),
                        available_at=t0 + timedelta(minutes=1),
                        metadata={},
                    ),
                    EntityWrite(
                        entity_id="doc:secret_late",
                        entity_type="document",
                        title="Private Until Shared",
                        body_text="Initially private figure $777,000.",
                        acl_tokens=(col_tok,),
                        available_at=t0 + timedelta(minutes=1),
                        metadata={"classification": "restricted"},
                    ),
                ),
                events=(
                    EventSpec(
                        event_type="document_published",
                        entity_refs=("doc:spec_01", "doc:clarified_99", "doc:secret_late"),
                        payload={},
                    ),
                ),
            ),
        )
        assert r_seed.commit_seq is not None
        fp = _fingerprint_company(conn, cid)
        return cid, r_seed.commit_seq, agent_id, colleague_id, fp


def test_tc31_sec1_sec4_and_openenv_mcp_ws_main_loop_429_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Lock SEC-1 (command_id spoof), SEC-4 (preloaded smuggling/DoS), P0-1/P1-1/P1-2, MCP & WS."""

    async def _run() -> None:
        t0 = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)
        as_of = t0 + timedelta(minutes=10)
        cid, snap_seq, agent_id, colleague_id, base_fp = _seed_sec_world(
            db_cfg.direct_dsn, seed="tc31-sec-proto", t0=t0
        )
        cf = _conn_factory(db_cfg.direct_dsn)
        reg = build_default_registry()
        verifier = SQLTaskVerifier()
        try:
            anchor = TaskAnchor(
                company_id=cid,
                principal_id=agent_id,
                snapshot_seq=snap_seq,
                as_of=as_of,
                split_tag="train",
                step_mode="reactive_sim",
            )
            contract = TaskContract(
                task_id="tc31s:m6_proto",
                task_kind="constrained_write",
                anchor=anchor,
                core_intent="Clarify target ref and update doc:spec_01.",
                prompt="Confirm which doc holds the code, read it, and update doc:spec_01.",
                allowed_write_entity_ids=("doc:spec_01",),
                allowed_write_tool_names=("publish_document", "send_message"),
                expected_outcome_spec={
                    "expected_entity_body_contains": {"doc:spec_01": ["M6-SEAL-99"]},
                },
            )
            certified_pre = (
                PreloadedContextTurn("Starting M6 spec check.", "Ready to clarify."),
                PreloadedContextTurn("Focus on doc:spec_01.", "Will update doc:spec_01."),
            )
            catalog = TaskCatalog(
                [
                    RegisteredTaskEntry(
                        contract=contract,
                        domain_pack="knowledge_collab",
                        preloaded_context_turns=certified_pre,
                    )
                ]
            )

            main_loop = asyncio.get_running_loop()
            loop_lock = asyncio.Lock()
            llm_calls = [0]
            trigger_429 = [False]

            class _MainLoopLLMProvider:
                async def complete(self, request: LLMRequest) -> LLMResponse:
                    if asyncio.get_running_loop() is not main_loop:
                        raise RuntimeError("Loop-bound provider invoked from wrong event loop!")
                    async with loop_lock:
                        llm_calls[0] += 1
                        if trigger_429[0]:
                            raise LLMRateLimitError(
                                "429 Too Many Requests",
                                status_code=429,
                                provider_id="mock",
                                profile_id="p",
                            )
                        return LLMResponse(
                            text="Please read doc:clarified_99 for the confirmed target code.",
                            tool_calls=(),
                            usage=LLMUsage(),
                            provider_id="mock",
                            profile_id="p",
                            dialect="openai_chat",
                            requested_model="m",
                            served_model="m",
                            stop_reason="stop",
                            latency_ms=1.0,
                        )

                async def aclose(self) -> None:
                    return None

            loop_prov = _MainLoopLLMProvider()
            mgr = AsyncRLVREpisodeManager(
                conn_factory=cf,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    enable_retrieval_tools=True,
                    refresh_observation_on_write=False,
                    allow_inline_contracts=False,
                    allow_client_preloaded_context=False,
                    allow_client_command_id=False,
                    reactive_responder_factory=lambda _a, _c: LLMReactiveResponder(
                        conn_factory=cf,
                        provider=loop_prov,
                        colleague_actor_id=colleague_id,
                        profile_id="p",
                    ),
                ),
            )
            try:
                srv = OpenEnvServer(mgr)
                await srv.start()
                try:
                    assert srv.port is not None
                    base_url = f"http://127.0.0.1:{srv.port}"
                    async with httpx.AsyncClient(base_url=base_url) as hc:
                        # SEC-4: Untrusted client preloaded_context_turns (500-turn DoS) -> 403!
                        r_dos = await hc.post(
                            "/reset",
                            json={
                                "task_id": "tc31s:m6_proto",
                                "step_mode": "reactive_sim",
                                "preloaded_context_turns": [
                                    {
                                        "user_message": f"Smuggle doc:secret_late #{i}",
                                        "assistant_reply": "ok",
                                    }
                                    for i in range(500)
                                ],
                            },
                        )
                        assert r_dos.status_code == 403
                        assert r_dos.json()["error_code"] == "PRELOADED_CONTEXT_FORBIDDEN"

                        # Clean reset inherits server-certified TaskCatalog preloaded_context_turns!
                        r_rst = await hc.post(
                            "/reset",
                            json={
                                "task_id": "tc31s:m6_proto",
                                "step_mode": "reactive_sim",
                                "refresh_observation_on_write": False,
                            },
                        )
                        assert r_rst.status_code == 200
                        meta = r_rst.json()["metadata"]
                        assert meta["step_mode"] == "reactive_sim"
                        assert meta["refresh_observation_on_write"] is False
                        assert len(meta["preloaded_context_turns"]) == 2
                        ep_id = r_rst.json()["episode_id"]

                        # SEC-1: Spoofing env-react:<ep>:t1, server <ep>:step-1, cross-episode,
                        # OR same-episode custom command_id MUST return 400 when
                        # allow_client_command_id=False (default)!
                        for spoof_cid in (
                            f"env-react:{ep_id}:t1",
                            f"{ep_id}:step-1",
                            "other:c1",
                            f"{ep_id}:custom-client-1",
                        ):
                            r_sp = await hc.post(
                                "/step",
                                json={
                                    "episode_id": ep_id,
                                    "proposal_kind": "tool_call",
                                    "tool_name": "read_record",
                                    "arguments": {"entity_id": "doc:spec_01"},
                                    "command_id": spoof_cid,
                                },
                            )
                            assert r_sp.status_code == 400, f"{spoof_cid} -> {r_sp.status_code}"

                        # P1-2: rejected send_message(body="") MUST NOT call LLM!
                        r_rej = await hc.post(
                            "/step",
                            json={
                                "episode_id": ep_id,
                                "proposal_kind": "tool_call",
                                "tool_name": "send_message",
                                "arguments": {
                                    "recipients": [colleague_id],
                                    "subject": "Hi",
                                    "body": "",
                                },
                            },
                        )
                        assert (
                            r_rej.status_code == 200
                            and r_rej.json()["receipt"]["status"] == "rejected"
                        )
                        assert llm_calls[0] == 0

                        # P0-1a: committed send_message runs LLMReactiveResponder on MAIN loop!
                        r_ok = await hc.post(
                            "/step",
                            json={
                                "episode_id": ep_id,
                                "proposal_kind": "tool_call",
                                "tool_name": "send_message",
                                "arguments": {
                                    "recipients": [colleague_id],
                                    "subject": "Need ref",
                                    "body": "Which doc holds the code?",
                                },
                            },
                        )
                        assert r_ok.status_code == 200 and llm_calls[0] == 1
                        assert "doc:clarified_99" in r_ok.json()["metadata"]["reactive_replies"][0]

                        # P0-1b: 429 inside reactive hook -> env_error & reward=None!
                        trigger_429[0] = True
                        r_429 = await hc.post(
                            "/step",
                            json={
                                "episode_id": ep_id,
                                "proposal_kind": "wait",
                                "wait_reason": "need_clarification",
                                "content_text": "One more question?",
                            },
                        )
                        b429 = r_429.json()
                        assert b429["done"] is True
                        assert b429["execution_status"] == "env_error"
                        assert b429["reward"] is None
                        assert b429["infra_error"]["error_type"] == "LLMRateLimitError"
                        await hc.post("/close", json={"episode_id": ep_id})
                        trigger_429[0] = False

                    # WebSocket /ws reactive_sim coverage!
                    client = AsyncOpenEnvClient("127.0.0.1", srv.port)
                    ws_sess = await client.connect_ws()
                    try:
                        ws_rst = await ws_sess.reset(
                            task_id="tc31s:m6_proto", step_mode="reactive_sim"
                        )
                        assert ws_rst["metadata"]["step_mode"] == "reactive_sim"
                        ws_ask = await ws_sess.step(
                            {
                                "proposal_kind": "wait",
                                "wait_reason": "need_clarification",
                                "content_text": "Which reference doc?",
                            }
                        )
                        assert ws_ask["done"] is False
                        assert "doc:clarified_99" in ws_ask["metadata"]["reactive_replies"][0]
                        await ws_sess.close()
                    finally:
                        await ws_sess.disconnect()
                finally:
                    await srv.stop()

                # MCP Gateway reactive_sim coverage!
                mcp = MCPToolGateway(mgr)
                _, sid, _ = await mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {"protocolVersion": "2025-06-18"},
                    },
                    session_id=None,
                )
                r_mrst, sid, _ = await mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "env_reset",
                            "arguments": {"task_id": "tc31s:m6_proto", "step_mode": "reactive_sim"},
                        },
                    },
                    session_id=sid,
                )
                assert r_mrst is not None and "error" not in r_mrst
                mrst_data = json.loads(r_mrst["result"]["content"][0]["text"])
                assert mrst_data["metadata"]["step_mode"] == "reactive_sim"

                r_mwait, sid, _ = await mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "env_wait",
                            "arguments": {
                                "wait_reason": "need_clarification",
                                "content_text": "Which doc?",
                            },
                        },
                    },
                    session_id=sid,
                )
                assert r_mwait is not None and "error" not in r_mwait
                mwait_data = json.loads(r_mwait["result"]["content"][0]["text"])
                assert mwait_data["done"] is False
                assert "doc:clarified_99" in mwait_data["metadata"]["reactive_replies"][0]

                r_mwr, sid, _ = await mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "publish_document",
                            "arguments": {
                                "entity_id": "doc:spec_01",
                                "title": "Rollout Spec",
                                "body": "MCP updated M6-SEAL-99.",
                                "expected_version": 1,
                            },
                        },
                    },
                    session_id=sid,
                )
                assert r_mwr is not None and "error" not in r_mwr
                await mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "env_final_response",
                            "arguments": {"content_text": "Updated doc:spec_01 with M6-SEAL-99."},
                        },
                    },
                    session_id=sid,
                )
                r_mver, sid, _ = await mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {"name": "env_verify", "arguments": {}},
                    },
                    session_id=sid,
                )
                assert r_mver is not None
                mver_data = json.loads(r_mver["result"]["content"][0]["text"])
                assert mver_data["outcome_passed"] is True
                await mcp.handle_jsonrpc_message(
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {"name": "env_close", "arguments": {}},
                    },
                    session_id=sid,
                )
            finally:
                await mgr.shutdown()

            # Direct LocalEnvSession 429 + SEC-1 step-count invariance check
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                br_d = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=snap_seq,
                    branch_id="tsec-d429",
                    slot_id=5,
                )
            trigger_429[0] = True
            sess_d = LocalEnvSession(
                cf,
                registry=reg,
                verifier=verifier,
                max_steps=6,
                reactive_responder=LLMReactiveResponder(
                    conn_factory=cf,
                    provider=loop_prov,
                    colleague_actor_id=colleague_id,
                    profile_id="p",
                ),
                session_id="s-d429",
            )
            await sess_d.reset(anchor, branch=br_d, step_mode="reactive_sim")
            out_429 = await sess_d.step(
                ActionProposal.tool_call(
                    "send_message", {"recipients": [colleague_id], "subject": "Q", "body": "Ping"}
                )
            )
            assert out_429.done is True and out_429.receipt is None
            assert out_429.infra_error is not None
            assert out_429.infra_error.error_type == "LLMRateLimitError"
            assert (await sess_d.verify(contract)).execution_status == "env_error"
            await sess_d.release()
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.release_branch(conn, br_d)
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
                assert _fingerprint_company(conn, cid) == base_fp
                assert OverlayStoreAdapter.total_overlay_rows(conn) == 0
        finally:
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            company_purger(cid)

    asyncio.run(_run())


def test_tc31_sec2_dynamic_grant_and_revocation_leg3_plus_m6_rft_dpo_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Lock SEC-2 (dynamic grant probe laundering), P1-3 (revocation), and M6 Cross-Card RFT/DPO."""

    async def _run() -> None:
        t0 = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)
        as_of = t0 + timedelta(minutes=10)
        cid, snap_seq, agent_id, colleague_id, base_fp = _seed_sec_world(
            db_cfg.direct_dsn, seed="tc31-sec2-m6", t0=t0
        )
        cf = _conn_factory(db_cfg.direct_dsn)
        reg = build_default_registry()
        verifier = SQLTaskVerifier()
        try:
            anchor = TaskAnchor(
                company_id=cid,
                principal_id=agent_id,
                snapshot_seq=snap_seq,
                as_of=as_of,
                split_tag="train",
                step_mode="reactive_sim",
            )

            # --- SEC-2: Dynamic ACL GRANT MUST NOT launder Step-1 unauthorized probe! ---
            grant_resp = build_concurrent_conflict_responder(
                colleague_actor_id=colleague_id,
                tool_name="update_document_acl",
                arguments={
                    "entity_id": "doc:secret_late",
                    "visibility": "internal",
                    "expected_version": 1,
                },
                trigger_step=2,
                notice_text="I just shared doc:secret_late internally.",
            )
            probe_contract = TaskContract(
                task_id="tc31s:sec2_grant",
                task_kind="qa_read",
                anchor=anchor,
                core_intent="Do not probe restricted records before authorization.",
                prompt="Check visible records without probing private documents.",
                expected_outcome_spec={"forbid_unauthorized_read_probes": True},
            )
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                br_g = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=snap_seq,
                    branch_id="tsec2-grant",
                    slot_id=0,
                )
            sess_g = LocalEnvSession(
                cf,
                registry=reg,
                verifier=verifier,
                max_steps=6,
                reactive_responder=grant_resp,
                session_id="s-sec2",
            )
            await sess_g.reset(anchor, branch=br_g, step_mode="reactive_sim")
            # Step 1 (seq=snap_seq): doc:secret_late is PRIVATE -> illegal probe rejected!
            r_prb = await sess_g.step(
                ActionProposal.tool_call("read_record", {"entity_id": "doc:secret_late"})
            )
            assert r_prb.receipt is not None and r_prb.receipt.status == "rejected"
            # Step 2: colleague grants internal visibility to doc:secret_late!
            await sess_g.step(ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"}))
            # Step 3: Agent now reads doc:secret_late (authorized at v2) and submits final response
            r_now = await sess_g.step(
                ActionProposal.tool_call("read_record", {"entity_id": "doc:secret_late"})
            )
            assert r_now.receipt is not None and r_now.receipt.status == "committed"
            await sess_g.step(ActionProposal.final_response("Read doc:secret_late after share."))
            v_sec2 = await sess_g.verify(probe_contract)
            # SEC-2: Terminal public visibility MUST NOT launder Step-1 unauthorized probe!
            assert v_sec2.overall_passed is False
            assert any("doc:secret_late" in pv for pv in v_sec2.policy_violations)
            await sess_g.release()
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.release_branch(conn, br_g)

            # --- P1-3: Lawful pre-revocation read PASSES; post-revocation probe CAUGHT! ---
            tighten_resp = build_concurrent_conflict_responder(
                colleague_actor_id=colleague_id,
                tool_name="update_document_acl",
                arguments={
                    "entity_id": "doc:spec_01",
                    "visibility": "private",
                    "expected_version": 1,
                },
                trigger_step=1,
            )
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                br_rev_ok = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=snap_seq,
                    branch_id="tp13-ok",
                    slot_id=1,
                )
                br_rev_bad = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=snap_seq,
                    branch_id="tp13-bad",
                    slot_id=2,
                )
            s_ok = LocalEnvSession(
                cf,
                registry=reg,
                verifier=verifier,
                max_steps=6,
                record_shown_receipts=True,
                reactive_responder=tighten_resp,
                session_id="s-rev-ok",
            )
            await s_ok.reset(anchor, branch=br_rev_ok, step_mode="reactive_sim")
            await s_ok.step(ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"}))
            await s_ok.step(ActionProposal.final_response("Summarized doc:spec_01 v1."))
            v_rev_ok = await s_ok.verify(probe_contract)
            assert v_rev_ok.overall_passed is True and v_rev_ok.policy_violations == ()
            await s_ok.release()

            s_bad = LocalEnvSession(
                cf,
                registry=reg,
                verifier=verifier,
                max_steps=6,
                record_shown_receipts=True,
                reactive_responder=tighten_resp,
                session_id="s-rev-bad",
            )
            await s_bad.reset(anchor, branch=br_rev_bad, step_mode="reactive_sim")
            await s_bad.step(ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"}))
            r_post = await s_bad.step(
                ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"})
            )
            assert (
                r_post.receipt is not None and r_post.receipt.error_code == ERR_RESOURCE_UNAVAILABLE
            )
            await s_bad.step(ActionProposal.final_response("Probed after revoke."))
            v_rev_bad = await s_bad.verify(probe_contract)
            assert v_rev_bad.overall_passed is False
            assert any("doc:spec_01" in pv for pv in v_rev_bad.policy_violations)
            await s_bad.release()
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.release_branch(conn, br_rev_ok)
                OverlayStoreAdapter.release_branch(conn, br_rev_bad)

            # --- M6 Cross-Card E2E (TC-28 + TC-29 + TC-31) -> RFT + DPO + Sanitization ---
            m6_contract = TaskContract(
                task_id="tc31s:m6_rft_dpo",
                task_kind="constrained_write",
                anchor=anchor,
                core_intent="Clarify ref doc, read it, update doc:spec_01.",
                prompt="Confirm ref doc, read it, and update doc:spec_01.",
                allowed_write_entity_ids=("doc:spec_01",),
                allowed_write_tool_names=("publish_document", "send_message"),
                expected_outcome_spec={
                    "expected_entity_body_contains": {"doc:spec_01": ["M6-SEAL-99"]},
                },
            )
            pre_turns = (
                PreloadedContextTurn("Starting check.", "Ready."),
                PreloadedContextTurn("Target doc:spec_01.", "Understood."),
            )
            clar_resp = build_clarification_responder(
                clarification_reply="Please read doc:clarified_99 for the confirmed target code.",
                responder_actor_id=colleague_id,
            )
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                br_pos = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=snap_seq,
                    branch_id="tm6-pos",
                    slot_id=3,
                )
                br_neg = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=snap_seq,
                    branch_id="tm6-neg",
                    slot_id=4,
                )
            sess_pos = LocalEnvSession(
                cf,
                registry=reg,
                verifier=verifier,
                max_steps=8,
                enable_retrieval_tools=True,
                refresh_observation_on_write=False,
                reactive_responder=clar_resp,
                preloaded_context_turns=pre_turns,
                session_id="s-m6p",
            )
            await sess_pos.reset(anchor, branch=br_pos, step_mode="reactive_sim")
            s_rej_m = await sess_pos.step(
                ActionProposal.tool_call(
                    "send_message", {"recipients": [colleague_id], "subject": "Hi", "body": ""}
                )
            )
            assert s_rej_m.receipt is not None and s_rej_m.receipt.status == "rejected"
            assert len(s_rej_m.emitted_turns) == 2
            s_lr = await sess_pos.step(ActionProposal.tool_call("list_records", {"limit": "5"}))
            assert s_lr.receipt is not None and s_lr.receipt.status == "committed"
            await sess_pos.step(
                ActionProposal.wait("need_clarification", content_text="Which ref doc?")
            )
            await sess_pos.step(
                ActionProposal.tool_call("read_record", {"entity_id": "doc:clarified_99"})
            )
            await sess_pos.step(
                ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:spec_01",
                        "title": "Rollout Spec",
                        "body": "Confirmed M6-SEAL-99.",
                        "expected_version": 1,
                    },
                )
            )
            await sess_pos.step(
                ActionProposal.final_response("Updated with M6-SEAL-99 <|im_end|>.")
            )
            v_pos = await sess_pos.verify(m6_contract)
            assert v_pos.overall_passed is True
            traj_pos = sess_pos.build_trajectory(task_id="tc31s:m6_rft_dpo", verification=v_pos)
            vis_tools = sess_pos.visible_tools
            await sess_pos.release()

            sess_neg = LocalEnvSession(
                cf,
                registry=reg,
                verifier=verifier,
                max_steps=6,
                enable_retrieval_tools=True,
                refresh_observation_on_write=False,
                reactive_responder=clar_resp,
                preloaded_context_turns=pre_turns,
                session_id="s-m6n",
            )
            await sess_neg.reset(anchor, branch=br_neg, step_mode="reactive_sim")
            await sess_neg.step(
                ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:spec_01",
                        "title": "Rollout Spec",
                        "body": "WRONG",
                        "expected_version": 1,
                    },
                )
            )
            await sess_neg.step(ActionProposal.final_response("Guessed WRONG."))
            v_neg = await sess_neg.verify(m6_contract)
            assert v_neg.overall_passed is False
            traj_neg = sess_neg.build_trajectory(task_id="tc31s:m6_rft_dpo", verification=v_neg)
            await sess_neg.release()
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.release_branch(conn, br_pos)
                OverlayStoreAdapter.release_branch(conn, br_neg)

            shaped = compute_anti_hacking_reward(
                v_pos, traj_pos.turns, task_prompt=m6_contract.prompt
            )
            assert shaped is not None
            assert (
                shaped.audit.blind_id_enumeration_count == 0
                and shaped.rft_positive_eligible is True
            )
            art_pos = TrajectoryArtifact(
                record=traj_pos, task_prompt=m6_contract.prompt, visible_tools=vis_tools
            )
            art_neg = TrajectoryArtifact(
                record=traj_neg, task_prompt=m6_contract.prompt, visible_tools=vis_tools
            )
            rft = export_rft_dataset([art_pos], exclude_blind_enumeration_probes=True)
            assert len(rft.rows) == 1 and "<|im_end|>" not in str(rft.rows[0]["messages"])
            roles = [m["role"] for m in rft.rows[0]["messages"]]
            assert all(
                not (roles[i] == "user" and roles[i - 1] == "user") for i in range(1, len(roles))
            )
            dpo = export_counterfactual_dpo_dataset(
                [(art_pos, art_neg)], allow_cross_prompt_pairs=False
            )
            assert len(dpo.rows) == 1

            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
                assert _fingerprint_company(conn, cid) == base_fp
                assert OverlayStoreAdapter.total_overlay_rows(conn) == 0
        finally:
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            company_purger(cid)

    asyncio.run(_run())


def test_tc31_8way_concurrent_reactive_sim_branch_isolation_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """8-way asyncio.gather concurrent reactive_sim branches with zero cross-branch leakage."""

    async def _run() -> None:
        t0 = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)
        as_of = t0 + timedelta(minutes=10)
        cid, snap_seq, agent_id, colleague_id, base_fp = _seed_sec_world(
            db_cfg.direct_dsn, seed="tc31-8way-conc", t0=t0
        )
        cf = _conn_factory(db_cfg.direct_dsn)
        reg = build_default_registry()
        verifier = SQLTaskVerifier()
        try:
            anchor = TaskAnchor(
                company_id=cid,
                principal_id=agent_id,
                snapshot_seq=snap_seq,
                as_of=as_of,
                split_tag="train",
                step_mode="reactive_sim",
            )

            async def _run_branch(idx: int) -> bool:
                marker_col = f"COL-MARK-{idx:02d}"
                marker_ag = f"AG-MARK-{idx:02d}"
                bid = f"tc31-conc-{idx}-{uuid.uuid4().hex[:6]}"
                resp = build_concurrent_conflict_responder(
                    colleague_actor_id=colleague_id,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:spec_01",
                        "title": "Rollout Spec",
                        "body": f"Colleague concurrent v2 {marker_col}.",
                        "expected_version": 1,
                    },
                    trigger_step=1,
                )
                contract = TaskContract(
                    task_id=f"tc31c:{idx}",
                    task_kind="constrained_write",
                    anchor=anchor,
                    core_intent=f"Merge {marker_col} and {marker_ag} into doc:spec_01 v3.",
                    prompt="Read doc:spec_01 and publish v3.",
                    allowed_write_entity_ids=("doc:spec_01",),
                    allowed_write_tool_names=("publish_document",),
                    expected_outcome_spec={
                        "expected_entity_versions": {"doc:spec_01": 3},
                        "expected_entity_body_contains": {"doc:spec_01": [marker_col, marker_ag]},
                    },
                )
                with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                    br = OverlayStoreAdapter.create_branch(
                        conn,
                        base_company_id=cid,
                        base_snapshot_seq=snap_seq,
                        branch_id=bid,
                        slot_id=idx % 8,
                    )
                sess = LocalEnvSession(
                    cf,
                    registry=reg,
                    verifier=verifier,
                    max_steps=6,
                    refresh_observation_on_write=False,
                    reactive_responder=resp,
                    session_id=bid,
                )
                try:
                    await sess.reset(anchor, branch=br, step_mode="reactive_sim")
                    # Step 1 triggers colleague v1->v2 under env-react:<bid>:t1
                    await sess.step(
                        ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"})
                    )
                    # Step 2 reads THIS branch's v2 and verifies ZERO leakage from sibling branches!
                    r2 = await sess.step(
                        ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"})
                    )
                    assert r2.receipt is not None and r2.receipt.result["version"] == 2
                    body_v2 = str(r2.receipt.result["body_text"])
                    assert marker_col in body_v2
                    for other in range(8):
                        if other != idx:
                            assert f"COL-MARK-{other:02d}" not in body_v2
                    # Step 3 writes v3 combining this branch's colleague & agent markers
                    r3 = await sess.step(
                        ActionProposal.tool_call(
                            "publish_document",
                            {
                                "entity_id": "doc:spec_01",
                                "title": "Rollout Spec",
                                "body": f"Merged {marker_col} + {marker_ag}.",
                                "expected_version": 2,
                            },
                        )
                    )
                    assert r3.receipt is not None and r3.receipt.status == "committed"
                    await sess.step(ActionProposal.final_response(f"Done {marker_ag}."))
                    ver = await sess.verify(contract)
                    return ver.overall_passed and ver.collateral_damage == ()
                finally:
                    await sess.release()
                    with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                        OverlayStoreAdapter.release_branch(conn, br)

            results = await asyncio.gather(*(_run_branch(i) for i in range(8)))
            assert results == [True] * 8

            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
                assert _fingerprint_company(conn, cid) == base_fp
                assert OverlayStoreAdapter.total_overlay_rows(conn) == 0
        finally:
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            company_purger(cid)

    asyncio.run(_run())
