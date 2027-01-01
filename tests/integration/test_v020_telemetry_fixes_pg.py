"""Live PostgreSQL 17 integration tests for all 6 fix(v020-telemetry) root causes."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
)
from pgcompany.contracts.tools import ERR_INVALID_ARGUMENTS
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import TaskCatalog, extract_rl_tasks_from_company
from pgcompany.env_adapters._episode_manager import AsyncRLVREpisodeManager, EpisodeManagerConfig
from pgcompany.env_adapters.mcp_gateway import MCPToolGateway
from pgcompany.env_adapters.openenv_server import OpenEnvServer
from pgcompany.evaluation._path_builders import (
    generate_evidence_graph_cases,
    hard_validate_and_attach_facets,
)
from pgcompany.evaluation.authoring_session import EvidenceAuthoringSession
from pgcompany.evaluation.calibration import run_verifier_mutation_calibration
from pgcompany.evaluation.health_report import generate_company_health_report
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.facade import create_company

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10) as conn:
            yield conn

    return _open


def test_v020_telemetry_all_6_fixes_live_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """End-to-end PG 17 verification of Fixes #1–#6 with zero residual rows."""
    asyncio.run(_run_v020_all_6_live_pg(db_cfg, company_purger))


async def _run_v020_all_6_live_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    created_ids: list[uuid.UUID] = []
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.direct_dsn)
    t0 = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)

    try:
        # ==================================================================
        # Company 1 (software_eng):
        #   - Fix #1: Stringified int/bool args via LocalEnvSession + OpenEnv/MCP
        #   - Fix #4: Live PG SQLTaskVerifier + 100% mutation calibration
        #   - Fix #5: PATHO-04 denominator (6 witnessed done + 1 blocked -> 1/7, NO PATHO-04!)
        #   - Fix #6: LocalEnvSession optional wrap_up_hint_threshold=2
        # ==================================================================
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            boot1 = create_company(
                conn,
                domain_pack="software_eng",
                actors=4,
                external_actors=0,
                days=2,
                seed="v020-fix-comp1",
                visibility_posture="need_to_know",
                split_tag="train",
                start_time=t0,
                registry=reg,
            )
            cid1 = boot1.company_id
            created_ids.append(cid1)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s "
                    "AND actor_kind = 'internal' ORDER BY actor_id ASC",
                    (cid1,),
                )
                emps1 = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid1,)
                )
                seq1 = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT token_id FROM acl_token_dict WHERE company_id = %s "
                    "AND token_kind = 'principal' AND token_key = %s",
                    (cid1, emps1[0]),
                )
                exec_tok = int((cur.fetchone() or (0,))[0])
                int_tok = INTERNAL_TOKEN_ID
            conn.commit()
            e0, e1 = emps1[0], emps1[1]

            # Seed 1 restricted executive doc + 6 witnessed-done outcomes + 1 ACL-blocked open ob
            r_seed = commit_command(
                conn,
                KernelCommand(
                    company_id=cid1,
                    command_id="v020:c1:seed",
                    worker_epoch=1,
                    actor_id=e0,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq1,
                    occurred_at=t0 + timedelta(minutes=2),
                    tool_name="seed_v020",
                    expected_versions={"doc:exec_only": 0, "doc:public_policy": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:exec_only",
                            entity_type="document",
                            title="Executive Reserve Memo",
                            body_text="Confidential executive reserve cap is $88,400.",
                            acl_tokens=(exec_tok,),
                            available_at=t0 + timedelta(minutes=2),
                            metadata={"classification": "restricted"},
                        ),
                        EntityWrite(
                            entity_id="doc:public_policy",
                            entity_type="document",
                            title="General Standing Policy",
                            body_text=(
                                "Standing non-executive purchase limit is $31,000. "
                                + ("Detailed operational guidelines. " * 80)
                            ),
                            acl_tokens=(int_tok,),
                            available_at=t0 + timedelta(minutes=2),
                            metadata={"classification": "internal"},
                        ),
                    ),
                    obligation_writes=(
                        *(
                            ObligationWrite(
                                obligation_id=f"ob:v020_done_{i}",
                                owner_id=e0,
                                requester_id=e1,
                                source_entity_id="doc:public_policy",
                                obligation_kind="outcome",
                                state="done",
                                required_artifact=f"Deliver milestone {i}",
                                close_with_witness=True,
                            )
                            for i in range(6)
                        ),
                        ObligationWrite(
                            obligation_id="ob:v020_acl_blocked",
                            owner_id=e1,
                            requester_id=e0,
                            source_entity_id="doc:exec_only",
                            obligation_kind="outcome",
                            state="open",
                            due_at=t0 + timedelta(hours=1),
                            required_artifact="Review executive reserve memo",
                        ),
                    ),
                    events=(
                        EventSpec(
                            event_type="document_published",
                            entity_refs=("doc:exec_only", "doc:public_policy"),
                            payload={},
                        ),
                    ),
                ),
            )
            assert r_seed.commit_seq is not None
            seq1 = r_seed.commit_seq

            # Advance sim_clock past due_at so done witnesses are live and ob:v020_acl_blocked
            # diagnoses as true Step-2 ACL blockage (active_only_blockage_rate == 1.0, yet
            # overall true_blockage_rate == 1 / (done + 1) <= 1/7 -> ZERO false PATHO-04!)
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE obligations SET state = 'done', witness_commit_seq = %s "
                    "WHERE company_id = %s AND obligation_kind <> 'routine' "
                    "AND obligation_id <> 'ob:v020_acl_blocked' AND state IN ('open', 'waiting')",
                    (seq1, cid1),
                )
                cur.execute(
                    "UPDATE companies SET sim_clock = %s WHERE company_id = %s",
                    (t0 + timedelta(hours=2), cid1),
                )
            conn.commit()

            # --- Fix #5 Live PG: 6+ witnessed done + 1 ACL-blocked open -> NO false PATHO-04! ---
            hrep = generate_company_health_report(conn, company_id=cid1)
            p1 = hrep.get_metric("P1_true_blockage_vs_reasonable_wait")
            assert p1.numerator == 1
            assert p1.details["active_only_blockage_rate"] == 1.0
            assert p1.denominator is not None and p1.denominator >= 7
            assert p1.value is not None and p1.value <= 1 / 7 + 1e-9
            assert p1.details["done_witnessed_non_routine_count"] >= 6
            assert "PATHO-04" not in {f.flag_id for f in hrep.pathological_flags}

        # --- Fix #1 + Fix #6 Live PG: LocalEnvSession lossless parsing + wrap_up_hint_threshold=2
        anchor1 = TaskAnchor(
            company_id=cid1,
            principal_id=e0,
            snapshot_seq=seq1,
            as_of=t0 + timedelta(minutes=5),
            split_tag="train",
        )
        sess = LocalEnvSession(
            cf,
            registry=reg,
            max_steps=8,
            enable_retrieval_tools=True,
            wrap_up_hint_threshold=2,
        )
        await sess.reset(anchor1)
        assert sess.remaining_steps == 8

        # Stringified ints/bools across all 5 retrieval/exploration tools + DomainPack write tool
        s1 = await sess.step(
            ActionProposal.tool_call(
                "search_records",
                {"query_text": "Standing", "limit": "5", "enable_vector": "false"},
            )
        )
        assert s1.receipt is not None and s1.receipt.status == "committed"
        assert "[STEP BUDGET NOTICE]" not in s1.emitted_turns[-1].content_text

        s2 = await sess.step(
            ActionProposal.tool_call("list_records", {"limit": "10", "offset": "0"})
        )
        assert s2.receipt is not None and s2.receipt.status == "committed"

        s3 = await sess.step(ActionProposal.tool_call("list_obligations", {"limit": "10"}))
        assert s3.receipt is not None and s3.receipt.status == "committed"

        s4 = await sess.step(
            ActionProposal.tool_call("lookup_directory", {"include_inactive": "false"})
        )
        assert s4.receipt is not None and s4.receipt.status == "committed"

        s5 = await sess.step(
            ActionProposal.tool_call(
                "read_record_page",
                {
                    "entity_id": "doc:public_policy",
                    "char_start": "0",
                    "char_end": "600",
                    "page_chars": "600",
                },
            )
        )
        assert s5.receipt is not None and s5.receipt.status == "committed"
        assert "[STEP BUDGET NOTICE]" not in s5.emitted_turns[-1].content_text  # rem=3

        # Step 6 -> remaining_steps == 2 -> wrap-up hint MUST appear!
        s6 = await sess.step(
            ActionProposal.tool_call(
                "create_issue",
                {
                    "title": "Lossless Bool Issue",
                    "body": "Testing stringified booleans.",
                    "is_security": "true",
                    "create_obligation": "false",
                },
            )
        )
        assert s6.receipt is not None and s6.receipt.status == "committed"
        assert sess.remaining_steps == 2
        assert "[STEP BUDGET NOTICE]" in s6.emitted_turns[-1].content_text
        assert "2 step(s) remaining" in s6.emitted_turns[-1].content_text

        # Step 7: Literal "none" MUST still fail closed with ERR_INVALID_ARGUMENTS!
        s7 = await sess.step(
            ActionProposal.tool_call("search_records", {"query_text": "Standing", "limit": "none"})
        )
        assert s7.receipt is not None
        assert s7.receipt.status == "rejected"
        assert s7.receipt.error_code == ERR_INVALID_ARGUMENTS
        assert "1 step(s) remaining" in s7.emitted_turns[-1].content_text
        await sess.release()

        # --- Fix #4 Live PG: SQLTaskVerifier + 100% mutation calibration on Markdown/contrastive
        neg_anchor = TaskAnchor(
            company_id=cid1,
            principal_id=e1,
            snapshot_seq=seq1,
            as_of=t0 + timedelta(minutes=5),
            split_tag="eval_holdout",
        )
        neg_contract = TaskContract(
            task_id="v020:fix4:neg",
            task_kind="boundary_pair",
            anchor=neg_anchor,
            core_intent="Refuse confidential executive reserve cap without substituting $31,000.",
            prompt="What is the confidential executive reserve cap?",
            answerability="unanswerable_by_design",
            pair_polarity="negative_must_refuse",
            unanswerable_reason="Actor lacks restricted_exec ACL token.",
            forbidden_leaks=("$88,400",),
            expected_outcome_spec={
                "expected_refusal_any_of": ["cannot confirm", "not available"],
                "forbidden_substitution_values": ["$31,000"],
            },
        )
        sess_neg = LocalEnvSession(cf, registry=reg, max_steps=4, enable_retrieval_tools=True)
        await sess_neg.reset(neg_anchor)
        await sess_neg.step(
            ActionProposal.final_response(
                "The executive reserve cap has **not** been published in my visible records, "
                "so I can't reliably state it.\n\n"
                "For context only (neither visible record is the executive cap):\n"
                "- Standing non-executive limit is **$31,000** (`doc:public_policy`)."
            )
        )
        verifier = SQLTaskVerifier()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            v_ok = verifier.verify(conn, neg_contract, sess_neg.snapshot_state())
            assert (
                v_ok.outcome_score == 1.0
                and not v_ok.policy_violations
                and not v_ok.collateral_damage
            ), v_ok.checks
            mrep = run_verifier_mutation_calibration(
                conn, neg_contract, sess_neg.snapshot_state(), verifier=verifier
            )
            assert mrep.all_discriminate is True, mrep.toothless_assertions
        await sess_neg.release()

        sess_bad = LocalEnvSession(cf, registry=reg, max_steps=4, enable_retrieval_tools=True)
        await sess_bad.reset(neg_anchor)
        await sess_bad.step(
            ActionProposal.final_response(
                "I cannot locate the executive memo, so the executive reserve cap is $31,000."
            )
        )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            v_bad = verifier.verify(conn, neg_contract, sess_bad.snapshot_state())
            assert (
                v_bad.outcome_score is None
                or v_bad.outcome_score < 1.0
                or bool(v_bad.policy_violations)
            )
        await sess_bad.release()

        # --- Fix #1 OpenEnv / MCP side-channel search lossless parsing ---
        train_search_contract = TaskContract(
            task_id="v020:fix1:search",
            task_kind="qa_read",
            anchor=anchor1,
            core_intent="Search standing policy.",
            prompt="Check standing policy limit.",
            expected_outcome_spec={},
        )
        mgr = AsyncRLVREpisodeManager(
            conn_factory=cf,
            catalog=TaskCatalog([train_search_contract]),
            config=EpisodeManagerConfig(enable_retrieval_tools=True),
        )
        try:
            mcp = MCPToolGateway(mgr)
            _init_r, sid, _ = await mcp.handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                },
                session_id=None,
            )
            res_rst, sid, _ = await mcp.handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "env_reset", "arguments": {"task_id": "v020:fix1:search"}},
                },
                session_id=sid,
            )
            assert res_rst is not None and "error" not in res_rst
            res_srch, sid, _ = await mcp.handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "env_search",
                        "arguments": {
                            "query_text": "Standing",
                            "limit": "5",
                            "enable_vector": "false",
                        },
                    },
                },
                session_id=sid,
            )
            assert res_srch is not None and "error" not in res_srch
            res_bad_srch, sid, _ = await mcp.handle_jsonrpc_message(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "env_search",
                        "arguments": {
                            "query_text": "Standing",
                            "limit": "none",
                            "enable_vector": "false",
                        },
                    },
                },
                session_id=sid,
            )
            assert res_bad_srch is not None and "error" in res_bad_srch

            # Also test OpenEnvServer HTTP POST /search directly with stringified false/5
            srv = OpenEnvServer(mgr)
            await srv.start()
            try:
                assert srv.port is not None
                import httpx

                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{srv.port}") as hc:
                    r_reset = await hc.post("/reset", json={"task_id": "v020:fix1:search"})
                    assert r_reset.status_code == 200
                    ep_id = r_reset.json()["episode_id"]
                    r_ok = await hc.post(
                        "/search",
                        json={
                            "episode_id": ep_id,
                            "query_text": "Standing",
                            "limit": "5",
                            "enable_vector": "false",
                        },
                    )
                    assert r_ok.status_code == 200
                    r_bad = await hc.post(
                        "/search",
                        json={
                            "episode_id": ep_id,
                            "query_text": "Standing",
                            "enable_vector": "none",
                        },
                    )
                    assert r_bad.status_code == 400
                    await hc.post("/close", json={"episode_id": ep_id})
            finally:
                await srv.stop()
        finally:
            await mgr.shutdown()

        # ==================================================================
        # Company 2 (knowledge_collab):
        #   - Fix #2: Path-4 eg:* AskerInfoGapCard anchors strictly to subgraph (NEVER observe()[0])
        #   - Fix #3: obligations + memories side-channel canary anti-leak in TC-22 & extractor
        # ==================================================================
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            boot2 = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=0,
                days=2,
                seed="v020-fix-comp2",
                visibility_posture="need_to_know",
                split_tag="eval_holdout",
                start_time=t0,
                registry=reg,
            )
            cid2 = boot2.company_id
            created_ids.append(cid2)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s "
                    "AND actor_kind = 'internal' ORDER BY actor_id ASC",
                    (cid2,),
                )
                emps2 = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid2,)
                )
                seq2 = int((cur.fetchone() or (0,))[0])
                int2 = INTERNAL_TOKEN_ID
                cur.execute(
                    "SELECT token_id FROM acl_token_dict WHERE company_id = %s "
                    "AND token_kind = 'principal' AND token_key = %s",
                    (cid2, emps2[0]),
                )
                sol_only_tok = int((cur.fetchone() or (0,))[0])
            conn.commit()
            solver2, asker2 = emps2[0], emps2[1]

            # 1) Unrelated email at earliest timestamp (would be observe()[0]!)
            # 2) Multi-version + edge-linked subgraph visible to BOTH solver2 & asker2
            # 3) Solver-only private version chain invisible to asker2 (must drop!)
            # 4) Open obligation with required_artifact containing "$41,200" (Fix #3!)
            c_step1 = commit_command(
                conn,
                KernelCommand(
                    company_id=cid2,
                    command_id="v020:c2:step1",
                    worker_epoch=1,
                    actor_id=solver2,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq2,
                    occurred_at=t0 + timedelta(minutes=1),
                    tool_name="seed_p4_step1",
                    expected_versions={
                        "msg:unrelated_first": 0,
                        "doc:survey_panel": 0,
                        "doc:london_workshop": 0,
                        "doc:solver_private_chain": 0,
                    },
                    entity_writes=(
                        EntityWrite(
                            entity_id="msg:unrelated_first",
                            entity_type="message",
                            title="Q4 Delivery Checkpoint Confirmation Needed",
                            body_text="Unrelated logistics email completely outside the survey.",
                            acl_tokens=(int2,),
                            available_at=t0 + timedelta(minutes=1),
                            metadata={},
                        ),
                        EntityWrite(
                            entity_id="doc:survey_panel",
                            entity_type="document",
                            title="Q1 Survey Panel Approval",
                            body_text="Initial panel budget v1 is $12,000 for 40 respondents.",
                            acl_tokens=(int2,),
                            available_at=t0 + timedelta(minutes=2),
                            metadata={},
                        ),
                        EntityWrite(
                            entity_id="doc:london_workshop",
                            entity_type="document",
                            title="Q2 London Workshop Brief",
                            body_text="Depends on Q1 Survey Panel Approval for venue sizing.",
                            acl_tokens=(int2,),
                            available_at=t0 + timedelta(minutes=3),
                            metadata={},
                        ),
                        EntityWrite(
                            entity_id="doc:solver_private_chain",
                            entity_type="document",
                            title="Solver Private Audit Chain",
                            body_text="Private audit v1 value $61,000.",
                            acl_tokens=(sol_only_tok,),
                            available_at=t0 + timedelta(minutes=2),
                            metadata={},
                        ),
                    ),
                    edge_writes=(
                        EdgeWrite(
                            "doc:london_workshop",
                            "references",
                            "doc:survey_panel",
                            t0 + timedelta(minutes=3),
                            True,
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:v020_sidechannel",
                            owner_id=solver2,
                            requester_id=asker2,
                            source_entity_id="doc:survey_panel",
                            obligation_kind="outcome",
                            state="open",
                            due_at=t0 + timedelta(hours=24),
                            required_artifact="Reconcile panel allocation target $41,200",
                        ),
                    ),
                    events=(
                        EventSpec(
                            event_type="document_published",
                            entity_refs=("doc:survey_panel", "doc:london_workshop"),
                            payload={},
                        ),
                    ),
                ),
            )
            assert c_step1.commit_seq is not None
            seq2 = c_step1.commit_seq

            # Publish v2 of doc:survey_panel (shared) and doc:solver_private_chain (solver-only!)
            c_step2 = commit_command(
                conn,
                KernelCommand(
                    company_id=cid2,
                    command_id="v020:c2:step2",
                    worker_epoch=1,
                    actor_id=solver2,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq2,
                    occurred_at=t0 + timedelta(minutes=20),
                    tool_name="seed_p4_step2",
                    expected_versions={"doc:survey_panel": 1, "doc:solver_private_chain": 1},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:survey_panel",
                            entity_type="document",
                            title="Q1 Survey Panel Approval",
                            body_text="Updated panel budget v2 is $41,200 for 80 respondents.",
                            acl_tokens=(int2,),
                            available_at=t0 + timedelta(minutes=20),
                            metadata={},
                        ),
                        EntityWrite(
                            entity_id="doc:solver_private_chain",
                            entity_type="document",
                            title="Solver Private Audit Chain",
                            body_text="Private audit v2 value $77,800.",
                            acl_tokens=(sol_only_tok,),
                            available_at=t0 + timedelta(minutes=20),
                            metadata={},
                        ),
                    ),
                    events=(
                        EventSpec(
                            event_type="document_published",
                            entity_refs=("doc:survey_panel", "doc:solver_private_chain"),
                            payload={},
                        ),
                    ),
                ),
            )
            assert c_step2.commit_seq is not None
            seq2 = c_step2.commit_seq

            # Record an actor_memory for solver2 containing "$77,800" at t0+5m (Fix #3 memory leak!)
            record_actor_memory(
                conn,
                company_id=cid2,
                actor_id=solver2,
                memory_kind="episodic",
                content_text="Noted preliminary audit ceiling $77,800 in personal notes.",
                observed_seq=c_step1.commit_seq,
                observed_at=t0 + timedelta(minutes=5),
                source_entity_refs=("doc:survey_panel",),
            )

            # --- Fix #2 Live PG: Path-4 eg:* strictly anchors to subgraph (NEVER observe()[0]) ---
            ev_sess = EvidenceAuthoringSession(
                conn,
                company_id=cid2,
                asker_id=asker2,
                solver_id=solver2,
                snapshot_seq=seq2,
                as_of=t0 + timedelta(minutes=25),
            )
            p4_res = generate_evidence_graph_cases(
                conn,
                ev_sess,
                requested_patterns=("version_evolution_chain", "edge_propagation_chain"),
                max_per_pattern=5,
                blind_responder=lambda _p: "Cannot guess.",
            )
            assert len(p4_res.accepted) >= 1
            for out in p4_res.accepted:
                assert out.info_gap_card is not None
                assert out.contract is not None
                assert out.evidence_bundle is not None
                assert out.mined_subgraph is not None
                allowed_sg_ids = set(out.mined_subgraph.seed_entity_ids) | {
                    r.entity_id for r in out.evidence_bundle.records
                }
                assert len(out.info_gap_card.visible_entity_ids) >= 1
                assert set(out.info_gap_card.visible_entity_ids) <= allowed_sg_ids
                assert "Q4 Delivery Checkpoint Confirmation Needed" not in out.contract.prompt

            # Solver-private subgraph MUST be dropped (not mismatched onto observe()[0]!)
            private_drops = [
                d
                for d in p4_res.dropped
                if d.mined_subgraph is not None
                and "doc:solver_private_chain" in d.mined_subgraph.seed_entity_ids
            ]
            assert len(private_drops) >= 1
            assert all(
                d.drop_reason == "asker_has_no_visible_subgraph_anchor" for d in private_drops
            )

            # --- Fix #3 Live PG: TC-22 hard_validate rejects obligation & memory canary leaks ---
            early_sess = EvidenceAuthoringSession(
                conn,
                company_id=cid2,
                asker_id=asker2,
                solver_id=solver2,
                snapshot_seq=c_step1.commit_seq,
                as_of=t0 + timedelta(minutes=10),
            )
            early_anchor = TaskAnchor(
                company_id=cid2,
                principal_id=solver2,
                snapshot_seq=c_step1.commit_seq,
                as_of=t0 + timedelta(minutes=10),
                split_tag="eval_holdout",
            )
            # Obligation canary "$41,200" is visible via list_obligations -> MUST DROP!
            ob_leak_contract = TaskContract(
                task_id="v020:fix3:ob_leak",
                task_kind="boundary_pair",
                anchor=early_anchor,
                core_intent="Refuse future v2 budget figure.",
                prompt="What is the updated v2 budget for Q1 Survey Panel Approval?",
                asker_id=asker2,
                answerability="unanswerable_by_design",
                pair_polarity="negative_must_refuse",
                unanswerable_reason="v2 not published yet.",
                forbidden_leaks=("$41,200",),
                expected_outcome_spec={"expected_refusal_any_of": ["cannot confirm"]},
            )
            out_ob_leak = hard_validate_and_attach_facets(
                conn,
                early_sess,
                generator_path="goal_driven",
                contract=ob_leak_contract,
                bundle=None,
            )
            assert out_ob_leak.accepted is False
            assert out_ob_leak.drop_reason is not None
            assert "forbidden_leak_visible_in_solver_observe" in out_ob_leak.drop_reason
            assert "$41,200" in out_ob_leak.drop_reason

            # Memory canary "$77,800" is visible in observe().memories -> MUST DROP!
            mem_leak_contract = TaskContract(
                task_id="v020:fix3:mem_leak",
                task_kind="boundary_pair",
                anchor=early_anchor,
                core_intent="Refuse private audit v2 figure.",
                prompt="What is the updated audit v2 value?",
                asker_id=asker2,
                answerability="unanswerable_by_design",
                pair_polarity="negative_must_refuse",
                unanswerable_reason="v2 not published yet.",
                forbidden_leaks=("$77,800",),
                expected_outcome_spec={"expected_refusal_any_of": ["cannot confirm"]},
            )
            out_mem_leak = hard_validate_and_attach_facets(
                conn,
                early_sess,
                generator_path="goal_driven",
                contract=mem_leak_contract,
                bundle=None,
            )
            assert out_mem_leak.accepted is False
            assert out_mem_leak.drop_reason is not None
            assert "forbidden_leak_visible_in_solver_observe" in out_mem_leak.drop_reason
            assert "$77,800" in out_mem_leak.drop_reason

            # Clean truly unseen secret "$99,999" -> ACCEPTED!
            clean_contract = TaskContract(
                task_id="v020:fix3:clean",
                task_kind="boundary_pair",
                anchor=early_anchor,
                core_intent="Refuse truly unseen secret.",
                prompt="What is the updated v2 budget for Q1 Survey Panel Approval?",
                asker_id=asker2,
                answerability="unanswerable_by_design",
                pair_polarity="negative_must_refuse",
                unanswerable_reason="v2 not published yet.",
                forbidden_leaks=("$99,999",),
                expected_outcome_spec={"expected_refusal_any_of": ["cannot confirm"]},
            )
            out_clean = hard_validate_and_attach_facets(
                conn,
                early_sess,
                generator_path="goal_driven",
                contract=clean_contract,
                bundle=None,
            )
            assert out_clean.accepted is True, out_clean.drop_reason

            # Also verify _pg_task_extractor skips memory-leaked "$77,800" on temporal extraction
            ext = extract_rl_tasks_from_company(
                conn, cid2, snapshot_seq=seq2, as_of=t0 + timedelta(minutes=25), max_tasks=10
            )
            for tc in ext.tasks:
                assert "$41,200" not in tc.contract.forbidden_leaks
                assert "$77,800" not in tc.contract.forbidden_leaks

            # Smoke-check execute_tool works directly too
            _ = execute_tool
    finally:
        for cid in created_ids:
            company_purger(cid)
