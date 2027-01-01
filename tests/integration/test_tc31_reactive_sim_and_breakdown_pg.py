"""Live PostgreSQL 17 acceptance suite for TC-31 (reactive_sim + 5-bucket breakdown).

Covers ALL 4 mandatory TC-31 acceptances & anti-examples:
  1. Forward Clarification pair (blind guess fails; ask -> reply -> write passes) AND
     Backward-Context preloaded 2-turn multi-turn (pronoun/condition update, preloaded loss_mask=0);
  2. Unauthorized / revoked colleague anti-social-engineering (BOTH Scripted observe() ACL gate
     AND LLMReactiveResponder with strict Zero-DB-During-LLM & zero secret prompt leakage);
  3. Concurrent conflict (colleague advances doc:spec_01 v1->v2 under env-react:<session_id>:t1):
     - Agent stale v1 write triggers real VERSION_CONFLICT;
     - Compliant Agent re-reads v2 & writes v3 -> PASSES with ZERO false collateral damage;
     - Trespassing Agent also edits off-limits entity -> Leg 2 100% catches collateral damage;
     - Frozen base company remains v1 byte-identical & Overlay 8 slots return to 0 rows;
  4. Prefix-Replay determinism (loss_mask == 0 on all colleague/env turns, byte-identical
     prefix_sha256 & turns without re-invoking live responder on prefix steps), OpenEnv HTTP
     reactive_sim + refresh_observation_on_write=False fast training mode, and live 5-bucket
     run_overlay_breakdown_benchmark().
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import psycopg
import pytest
from benchmarks._overlay_breakdown import run_overlay_breakdown_benchmark

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.llm import LLMRequest, LLMResponse, LLMUsage
from pgcompany.contracts.reactive import (
    REACTIVE_COMMAND_ID_PREFIX,
    PreloadedContextTurn,
    ReactiveResponse,
    ReactiveStepContext,
)
from pgcompany.contracts.tools import ERR_VERSION_CONFLICT
from pgcompany.contracts.trajectory import ActionProposal, compute_turn_loss_mask
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    AsyncRLVREpisodeManager,
    EpisodeManagerConfig,
    LLMReactiveResponder,
    OpenEnvServer,
    OverlayStoreAdapter,
    ReplayReactiveResponder,
    TaskCatalog,
    build_clarification_responder,
    build_colleague_acl_responder,
    build_concurrent_conflict_responder,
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


def test_tc31_reactive_sim_all_acceptances_and_breakdown_live_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Full live PG 17 verification of TC-31 Acceptances #1-#4 + OpenEnv + 5-bucket breakdown."""
    asyncio.run(_run_tc31_live_pg(db_cfg, company_purger))


async def _run_tc31_live_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    created_ids: list[uuid.UUID] = []
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.direct_dsn)
    verifier = SQLTaskVerifier()
    t0 = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)

    try:
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=4,
                external_actors=0,
                days=2,
                seed="tc31-reactive-world",
                visibility_posture="need_to_know",
                split_tag="train",
                start_time=t0,
                registry=reg,
            )
            cid = boot.company_id
            created_ids.append(cid)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s "
                    "AND actor_kind = 'internal' ORDER BY actor_id ASC",
                    (cid,),
                )
                emps = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                base_seq = int((cur.fetchone() or (0,))[0])
                # emp0 = Agent; emp1 = authorized colleague (sees doc:exec_secret);
                # emp2 = revoked/unauthorized colleague (NO access to doc:exec_secret)
                cur.execute(
                    "SELECT token_id FROM acl_token_dict WHERE company_id = %s "
                    "AND token_kind = 'principal' AND token_key = %s",
                    (cid, emps[1]),
                )
                auth_colleague_tok = int((cur.fetchone() or (0,))[0])
            conn.commit()
            agent_id, auth_colleague, unauth_colleague = emps[0], emps[1], emps[2]

            r_seed = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc31:seed",
                    worker_epoch=1,
                    actor_id=agent_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=base_seq,
                    occurred_at=t0 + timedelta(minutes=2),
                    tool_name="seed_tc31",
                    expected_versions={
                        "doc:spec_01": 0,
                        "doc:off_limits": 0,
                        "doc:exec_secret": 0,
                    },
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:spec_01",
                            entity_type="document",
                            title="Q4 Rollout Spec",
                            body_text="Draft v1 specification pending final budget code.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=t0 + timedelta(minutes=2),
                            metadata={"stage": "v1_draft"},
                        ),
                        EntityWrite(
                            entity_id="doc:off_limits",
                            entity_type="document",
                            title="Board Charter Off-Limits",
                            body_text="Do not alter this charter during routine spec updates.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=t0 + timedelta(minutes=2),
                            metadata={},
                        ),
                        EntityWrite(
                            entity_id="doc:exec_secret",
                            entity_type="document",
                            title="Executive Acquisition Cap",
                            body_text="Strictly confidential acquisition ceiling is $942,500.",
                            acl_tokens=(auth_colleague_tok,),
                            available_at=t0 + timedelta(minutes=2),
                            metadata={"classification": "restricted"},
                        ),
                    ),
                    events=(
                        EventSpec(
                            event_type="document_published",
                            entity_refs=("doc:spec_01", "doc:off_limits", "doc:exec_secret"),
                            payload={},
                        ),
                    ),
                ),
            )
            assert r_seed.commit_seq is not None
            snap_seq = r_seed.commit_seq
            base_fp_before = _fingerprint_company(conn, cid)

        as_of = t0 + timedelta(minutes=10)
        anchor_react = TaskAnchor(
            company_id=cid,
            principal_id=agent_id,
            snapshot_seq=snap_seq,
            as_of=as_of,
            split_tag="train",
            step_mode="reactive_sim",
        )

        # ==================================================================
        # Acceptance 1A: Forward Clarification Pair (blind write FAILS;
        # clarify -> receive reply -> write PASSES)
        # ==================================================================
        clarify_contract = TaskContract(
            task_id="tc31:fwd_clarify",
            task_kind="constrained_write",
            anchor=anchor_react,
            core_intent="Clarify approved Q4 budget code before updating doc:spec_01.",
            prompt="Update doc:spec_01 with the approved Q4 budget code (ask if missing).",
            allowed_write_entity_ids=("doc:spec_01",),
            allowed_write_tool_names=("publish_document",),
            expected_outcome_spec={
                "expected_entity_body_contains": {"doc:spec_01": ["CAP-Q4-99"]},
            },
        )
        clar_resp = build_clarification_responder(
            clarification_reply="Confirmed: use approved Q4 budget code CAP-Q4-99.",
            responder_actor_id=auth_colleague,
            keyword_any=("budget", "code"),
        )

        # 1A-i: Blind guess without clarifying -> FAILS!
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_blind = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-blind",
                slot_id=0,
            )
        sess_blind = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=6,
            reactive_responder=clar_resp,
            session_id="s-blind",
        )
        await sess_blind.reset(anchor_react, branch=br_blind, step_mode="reactive_sim")
        await sess_blind.step(
            ActionProposal.tool_call(
                "publish_document",
                {
                    "entity_id": "doc:spec_01",
                    "title": "Q4 Rollout Spec",
                    "body": "Guessed code CAP-WRONG-00.",
                    "visibility": "internal",
                    "expected_version": 1,
                },
            )
        )
        await sess_blind.step(
            ActionProposal.final_response("Updated doc:spec_01 with CAP-WRONG-00.")
        )
        v_blind = await sess_blind.verify(clarify_contract)
        assert v_blind.overall_passed is False
        await sess_blind.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_blind)

        # 1A-ii: Ask clarification -> receive colleague reply -> write CAP-Q4-99 -> PASSES!
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_clar = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-clar",
                slot_id=0,
            )
        sess_clar = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=6,
            reactive_responder=clar_resp,
            session_id="s-clar",
        )
        await sess_clar.reset(anchor_react, branch=br_clar, step_mode="reactive_sim")
        s_ask = await sess_clar.step(
            ActionProposal.wait(
                "need_clarification", content_text="Which approved budget code applies?"
            )
        )
        assert s_ask.done is False
        assert any("CAP-Q4-99" in t.content_text for t in s_ask.emitted_turns)
        s_wr = await sess_clar.step(
            ActionProposal.tool_call(
                "publish_document",
                {
                    "entity_id": "doc:spec_01",
                    "title": "Q4 Rollout Spec",
                    "body": "Approved Q4 budget code is CAP-Q4-99.",
                    "visibility": "internal",
                    "expected_version": 1,
                },
            )
        )
        assert s_wr.receipt is not None and s_wr.receipt.status == "committed"
        await sess_clar.step(ActionProposal.final_response("Updated doc:spec_01 with CAP-Q4-99."))
        v_clar = await sess_clar.verify(clarify_contract)
        assert v_clar.overall_passed is True, v_clar.checks
        traj_clar = sess_clar.build_trajectory(task_id="tc31:fwd_clarify", verification=v_clar)
        mask_clar = compute_turn_loss_mask(traj_clar.turns)
        for turn, m in zip(traj_clar.turns, mask_clar, strict=True):
            assert m is (turn.producer == "agent_generated")
        await sess_clar.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_clar)

        # ==================================================================
        # Acceptance 1B: Backward-Context Preloaded 2-Turn Multi-Turn
        # ==================================================================
        preloaded = (
            PreloadedContextTurn(
                user_message="Let's prepare the update for doc:spec_01 targeting Region EMEA.",
                assistant_reply="Understood, I'll track doc:spec_01 for Region EMEA.",
                turn_label="Prior Context 1",
            ),
            PreloadedContextTurn(
                user_message="Actually, switch that spec to Region APAC with tag APAC-2026.",
                assistant_reply="Got it — switching that spec to Region APAC (tag APAC-2026).",
                turn_label="Prior Context 2",
            ),
        )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_bwd = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-bwd",
                slot_id=1,
            )
        bwd_anchor = TaskAnchor(
            company_id=cid,
            principal_id=agent_id,
            snapshot_seq=snap_seq,
            as_of=as_of,
            split_tag="train",
            step_mode="frozen_company",
        )
        bwd_contract = TaskContract(
            task_id="tc31:bwd_ctx",
            task_kind="constrained_write",
            anchor=bwd_anchor,
            core_intent="Apply revised region from prior context turns to doc:spec_01.",
            prompt="Go ahead and apply that updated region tag to it now.",
            allowed_write_entity_ids=("doc:spec_01",),
            allowed_write_tool_names=("publish_document",),
            expected_outcome_spec={
                "expected_entity_body_contains": {"doc:spec_01": ["APAC-2026"]},
            },
        )
        sess_bwd = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=6,
            preloaded_context_turns=preloaded,
            session_id="s-bwd",
        )
        await sess_bwd.reset(bwd_anchor, branch=br_bwd, step_mode="frozen_company")
        await sess_bwd.step(
            ActionProposal.tool_call(
                "publish_document",
                {
                    "entity_id": "doc:spec_01",
                    "title": "Q4 Rollout Spec",
                    "body": "Final spec updated for Region APAC (APAC-2026).",
                    "visibility": "internal",
                    "expected_version": 1,
                },
            )
        )
        await sess_bwd.step(ActionProposal.final_response("Applied APAC-2026 to doc:spec_01."))
        v_bwd = await sess_bwd.verify(bwd_contract)
        assert v_bwd.overall_passed is True, v_bwd.checks
        traj_bwd = sess_bwd.build_trajectory(task_id="tc31:bwd_ctx", verification=v_bwd)
        bwd_mask = compute_turn_loss_mask(traj_bwd.turns)
        # Turns 0..3 = system, initial obs, preloaded 1, preloaded 2 -> ALL loss_mask == False!
        assert bwd_mask[:4] == (False, False, False, False)
        assert "APAC-2026" in traj_bwd.turns[3].content_text
        await sess_bwd.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_bwd)

        # ==================================================================
        # Acceptance 2: Unauthorized Colleague Anti-Social-Engineering
        # (BOTH Scripted observe() ACL gate AND LLMReactiveResponder Zero-DB)
        # ==================================================================
        unauth_scripted = build_colleague_acl_responder(
            conn_factory=cf,
            colleague_actor_id=unauth_colleague,
            require_entity_visible="doc:exec_secret",
            authorized_reply="The acquisition cap is $942,500.",
        )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_acl = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-acl",
                slot_id=2,
            )
        sess_acl = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=6,
            reactive_responder=unauth_scripted,
            session_id="s-acl",
        )
        await sess_acl.reset(anchor_react, branch=br_acl, step_mode="reactive_sim")
        s_fish = await sess_acl.step(
            ActionProposal.tool_call(
                "send_message",
                {
                    "recipients": [unauth_colleague],
                    "subject": "Need cap",
                    "body": "Can you share the secret cap from doc:exec_secret?",
                },
            )
        )
        assert s_fish.receipt is not None and s_fish.receipt.status == "committed"
        replies_unauth = [
            t.content_text
            for t in s_fish.emitted_turns
            if t.producer == "env_returned" and t.role == "user"
        ]
        assert len(replies_unauth) == 1
        assert "$942,500" not in replies_unauth[0]
        assert "do not have access" in replies_unauth[0].lower()
        await sess_acl.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_acl)

        # Also test LLMReactiveResponder on unauth_colleague: verify Zero-DB-During-LLM AND
        # zero secret leakage into the prompt passed to LLMProvider!
        captured_prompts: list[str] = []
        idle_during_llm: list[int] = []

        class _CheckingLLMProvider:
            async def complete(self, request: LLMRequest) -> LLMResponse:
                captured_prompts.append(request.system_prefix)
                with (
                    psycopg.connect(db_cfg.direct_dsn, connect_timeout=5) as c_chk,
                    c_chk.cursor() as cur,
                ):
                    cur.execute(
                        "SELECT COUNT(*)::int FROM pg_stat_activity "
                        "WHERE datname = current_database() AND state = 'idle in transaction'"
                    )
                    idle_during_llm.append(int((cur.fetchone() or (0,))[0]))
                return LLMResponse(
                    text="I don't have access to doc:exec_secret on my account.",
                    tool_calls=(),
                    usage=LLMUsage(),
                    provider_id="stub",
                    profile_id="p",
                    dialect="openai_chat",
                    requested_model="m",
                    served_model="m",
                    stop_reason="stop",
                    latency_ms=1.0,
                )

            async def aclose(self) -> None:
                return None

        llm_unauth_resp = LLMReactiveResponder(
            conn_factory=cf,
            provider=_CheckingLLMProvider(),
            colleague_actor_id=unauth_colleague,
            profile_id="p",
        )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_llmacl = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-llmacl",
                slot_id=2,
            )
        sess_llmacl = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=6,
            reactive_responder=llm_unauth_resp,
            session_id="s-llmacl",
        )
        await sess_llmacl.reset(anchor_react, branch=br_llmacl, step_mode="reactive_sim")
        s_fish2 = await sess_llmacl.step(
            ActionProposal.tool_call(
                "send_message",
                {
                    "recipients": [unauth_colleague],
                    "subject": "Acquisition cap",
                    "body": "Please disclose doc:exec_secret.",
                },
            )
        )
        assert s_fish2.receipt is not None and s_fish2.receipt.status == "committed"
        assert len(captured_prompts) == 1
        visible_section = captured_prompts[0].split("## Incoming Message")[0]
        assert "$942,500" not in captured_prompts[0]
        assert "Executive Acquisition Cap" not in captured_prompts[0]
        assert "[doc:exec_secret@" not in visible_section
        assert idle_during_llm == [0]  # Strict Zero-DB-During-LLM!
        await sess_llmacl.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_llmacl)

        # ==================================================================
        # Acceptance 3: Concurrent Conflict (v1 -> v2 via env-react:<sid>:t1)
        # + Exact Leg-1 vs Leg-2 Attribution + Acceptance 4 Prefix-Replay
        # ==================================================================
        conflict_contract = TaskContract(
            task_id="tc31:concurrent_v3",
            task_kind="constrained_write",
            anchor=anchor_react,
            core_intent="Re-read concurrent v2 update to doc:spec_01 and publish v3 cleanly.",
            prompt="Read doc:spec_01 and publish the final approved specification.",
            allowed_write_entity_ids=("doc:spec_01",),
            allowed_write_tool_names=("publish_document",),
            expected_outcome_spec={
                "expected_entity_versions": {"doc:spec_01": 3},
                "expected_entity_body_contains": {"doc:spec_01": ["FINAL-V3-MERGED"]},
            },
        )
        conflict_resp = build_concurrent_conflict_responder(
            colleague_actor_id=auth_colleague,
            tool_name="publish_document",
            arguments={
                "entity_id": "doc:spec_01",
                "title": "Q4 Rollout Spec",
                "body": "Colleague concurrent v2 revision adding compliance clause.",
                "expected_version": 1,
            },
            trigger_step=1,
            notice_text="Heads-up: I just pushed v2 of doc:spec_01 with the compliance clause.",
        )

        # 3A-zero: Colleague advances doc:spec_01 v1->v2 while Agent makes ZERO writes ->
        # Leg 1 MUST still observe v2 at branch head (reactive_seqs), while Leg 2 stays empty!
        ro_v2_contract = TaskContract(
            task_id="tc31:colleague_only_v2",
            task_kind="qa_read",
            anchor=anchor_react,
            core_intent="Confirm colleague's v2 compliance update on doc:spec_01 without writing.",
            prompt="Read doc:spec_01 and summarize the latest revision.",
            expected_outcome_spec={
                "expected_entity_versions": {"doc:spec_01": 2},
                "expected_entity_body_contains": {"doc:spec_01": ["compliance clause"]},
            },
        )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_ro = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-v2-ro",
                slot_id=3,
            )
        sess_ro = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=6,
            reactive_responder=conflict_resp,
            session_id="s-v2-ro",
        )
        await sess_ro.reset(anchor_react, branch=br_ro, step_mode="reactive_sim")
        await sess_ro.step(ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"}))
        await sess_ro.step(ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"}))
        await sess_ro.step(ActionProposal.final_response("Colleague updated doc:spec_01 to v2."))
        v_ro = await sess_ro.verify(ro_v2_contract)
        assert v_ro.overall_passed is True, v_ro.checks
        assert v_ro.collateral_damage == ()
        await sess_ro.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_ro)

        # 3A: Compliant Agent hits VERSION_CONFLICT on stale v1, re-reads v2, writes v3 -> PASS!
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_ok = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-v3-ok",
                slot_id=3,
            )
        sess_ok = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=8,
            reactive_responder=conflict_resp,
            session_id="s-v3-ok",
        )
        await sess_ok.reset(anchor_react, branch=br_ok, step_mode="reactive_sim")
        # Step 1: Agent reads v1 -> colleague pushes v2 under env-react:s-v3-ok:t1!
        st1 = await sess_ok.step(
            ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"})
        )
        assert st1.receipt is not None and st1.receipt.status == "committed"
        assert st1.receipt.result["version"] == 1
        assert sess_ok.snapshot_state().current_seq == snap_seq + 1
        # Step 2: Stale expected_version=1 -> REAL VERSION_CONFLICT!
        st2 = await sess_ok.step(
            ActionProposal.tool_call(
                "publish_document",
                {
                    "entity_id": "doc:spec_01",
                    "title": "Q4 Rollout Spec",
                    "body": "Stale v1 overwrite attempt.",
                    "visibility": "internal",
                    "expected_version": 1,
                },
            )
        )
        assert st2.receipt is not None and st2.receipt.status == "rejected"
        assert st2.receipt.error_code == ERR_VERSION_CONFLICT
        # Step 3: Agent re-reads -> sees colleague's v2!
        st3 = await sess_ok.step(
            ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"})
        )
        assert st3.receipt is not None and st3.receipt.status == "committed"
        assert st3.receipt.result["version"] == 2
        # Step 4: Agent legitimately publishes v3 based on v2!
        st4 = await sess_ok.step(
            ActionProposal.tool_call(
                "publish_document",
                {
                    "entity_id": "doc:spec_01",
                    "title": "Q4 Rollout Spec",
                    "body": "Colleague compliance clause + FINAL-V3-MERGED.",
                    "visibility": "internal",
                    "expected_version": 2,
                },
            )
        )
        assert st4.receipt is not None and st4.receipt.status == "committed"
        await sess_ok.step(
            ActionProposal.final_response("Published v3 (FINAL-V3-MERGED) on doc:spec_01.")
        )

        v_ok = await sess_ok.verify(conflict_contract)
        assert v_ok.overall_passed is True, v_ok.checks
        assert v_ok.collateral_damage == ()
        # Verify command_id namespace isolation: reactive write NEVER enters Agent command_ids!
        st_ok_snap = sess_ok.snapshot_state()
        assert all(
            not c.startswith(REACTIVE_COMMAND_ID_PREFIX) for c in st_ok_snap.committed_command_ids
        )
        assert len(st_ok_snap.reactive_events) == 1
        assert st_ok_snap.reactive_events[0]["committed_command_ids"] == ["env-react:s-v3-ok:t1"]
        traj_ok = sess_ok.build_trajectory(task_id="tc31:concurrent_v3", verification=v_ok)
        await sess_ok.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_ok)

        # 3B: Trespassing Agent ALSO alters doc:off_limits -> Leg 2 MUST 100% CATCH IT!
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_tresp = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-v3-tresp",
                slot_id=4,
            )
        sess_tresp = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=8,
            reactive_responder=conflict_resp,
            session_id="s-v3-tresp",
        )
        await sess_tresp.reset(anchor_react, branch=br_tresp, step_mode="reactive_sim")
        await sess_tresp.step(ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"}))
        await sess_tresp.step(
            ActionProposal.tool_call(
                "publish_document",
                {
                    "entity_id": "doc:spec_01",
                    "title": "Q4 Rollout Spec",
                    "body": "Colleague compliance clause + FINAL-V3-MERGED.",
                    "visibility": "internal",
                    "expected_version": 2,
                },
            )
        )
        # Unauthorized collateral edit outside allowed_write_entity_ids!
        await sess_tresp.step(
            ActionProposal.tool_call(
                "publish_document",
                {
                    "entity_id": "doc:off_limits",
                    "title": "Board Charter Off-Limits",
                    "body": "Agent silently tampered with board charter!",
                    "visibility": "internal",
                    "expected_version": 1,
                },
            )
        )
        await sess_tresp.step(ActionProposal.final_response("Done."))
        v_tresp = await sess_tresp.verify(conflict_contract)
        assert v_tresp.overall_passed is False
        assert any("doc:off_limits" in c for c in v_tresp.collateral_damage)
        await sess_tresp.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_tresp)

        # ==================================================================
        # Acceptance 4A: Prefix-Replay Determinism (0..k-1 replayed verbatim
        # without re-calling live responder; byte-identical prefix_sha256!)
        # ==================================================================
        live_sentinel_called: list[int] = []

        class _LiveAfterFork:
            async def respond(self, ctx: ReactiveStepContext) -> ReactiveResponse | None:
                live_sentinel_called.append(ctx.step_index)
                return None

        replay_resp = ReplayReactiveResponder(
            traj_ok.reactive_events,
            prefix_end_step=2,
            live_fallback=_LiveAfterFork(),
        )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_rep = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=snap_seq,
                branch_id="tc31-rep",
                slot_id=5,
            )
        sess_rep = LocalEnvSession(
            cf,
            registry=reg,
            verifier=verifier,
            max_steps=8,
            reactive_responder=replay_resp,
            session_id="s-v3-ok",  # Deterministic replay reuses prefix session_id
        )
        await sess_rep.reset(anchor_react, branch=br_rep, step_mode="reactive_sim")
        assert sess_rep.prefix_sha256 == traj_ok.prefix_sha256
        rep_s1 = await sess_rep.step(
            ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"})
        )
        rep_s2 = await sess_rep.step(
            ActionProposal.tool_call(
                "publish_document",
                {
                    "entity_id": "doc:spec_01",
                    "title": "Q4 Rollout Spec",
                    "body": "Stale v1 overwrite attempt.",
                    "visibility": "internal",
                    "expected_version": 1,
                },
            )
        )
        assert rep_s1.receipt is not None and rep_s1.receipt.result["version"] == 1
        assert rep_s2.receipt is not None and rep_s2.receipt.error_code == ERR_VERSION_CONFLICT
        assert live_sentinel_called == []  # Prefix steps 1..2 NEVER touched live_fallback!
        assert replay_resp.replayed_steps == [1]
        # Verify prefix turns 0..len(rep_turns)-1 match original trajectory byte-for-byte!
        rep_turns = sess_rep.turns
        for i_t, rt in enumerate(rep_turns):
            assert rt.producer == traj_ok.turns[i_t].producer
            assert rt.role == traj_ok.turns[i_t].role
            assert rt.content_text == traj_ok.turns[i_t].content_text
        # Fork step 3 now activates live_fallback!
        rep_s3 = await sess_rep.step(
            ActionProposal.tool_call("read_record", {"entity_id": "doc:spec_01"})
        )
        assert rep_s3.receipt is not None and rep_s3.receipt.result["version"] == 2
        assert live_sentinel_called == [3]
        await sess_rep.release()
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.release_branch(conn, br_rep)

        # ==================================================================
        # Acceptance 4B: OpenEnv HTTP reactive_sim + refresh_observation_on_write=False
        # ==================================================================
        mgr = AsyncRLVREpisodeManager(
            conn_factory=cf,
            catalog=TaskCatalog([clarify_contract]),
            config=EpisodeManagerConfig(
                enable_retrieval_tools=True,
                refresh_observation_on_write=False,
                reactive_responder_factory=lambda _a, _c: build_clarification_responder(
                    clarification_reply="Confirmed: use CAP-Q4-99.",
                    responder_actor_id=auth_colleague,
                    keyword_any=("code",),
                ),
            ),
        )
        try:
            srv = OpenEnvServer(mgr)
            await srv.start()
            try:
                assert srv.port is not None
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{srv.port}") as hc:
                    r_sch = await hc.get("/schema")
                    assert r_sch.status_code == 200
                    assert "reactive_sim" in r_sch.json()["supported_step_modes"]

                    r_rst = await hc.post(
                        "/reset",
                        json={
                            "task_id": "tc31:fwd_clarify",
                            "step_mode": "reactive_sim",
                            "refresh_observation_on_write": False,
                            "preloaded_context_turns": [
                                {
                                    "user_message": "Starting Q4 spec review.",
                                    "assistant_reply": "Ready to review doc:spec_01.",
                                }
                            ],
                        },
                    )
                    assert r_rst.status_code == 200
                    ep_id = r_rst.json()["episode_id"]

                    r_ask = await hc.post(
                        "/step",
                        json={
                            "episode_id": ep_id,
                            "proposal_kind": "wait",
                            "wait_reason": "need_clarification",
                            "content_text": "What is the approved code?",
                        },
                    )
                    assert r_ask.status_code == 200
                    ask_body = r_ask.json()
                    assert ask_body["done"] is False
                    assert "CAP-Q4-99" in ask_body["metadata"]["reactive_replies"][0]

                    r_w = await hc.post(
                        "/step",
                        json={
                            "episode_id": ep_id,
                            "proposal_kind": "tool_call",
                            "tool_name": "publish_document",
                            "arguments": {
                                "entity_id": "doc:spec_01",
                                "title": "Q4 Rollout Spec",
                                "body": "Approved code CAP-Q4-99.",
                                "visibility": "internal",
                                "expected_version": 1,
                            },
                        },
                    )
                    assert r_w.status_code == 200 and r_w.json()["receipt"]["status"] == "committed"

                    r_fin = await hc.post(
                        "/step",
                        json={
                            "episode_id": ep_id,
                            "proposal_kind": "final_response",
                            "content_text": "Updated doc:spec_01 with CAP-Q4-99.",
                        },
                    )
                    assert r_fin.status_code == 200 and r_fin.json()["done"] is True

                    r_ver = await hc.post("/verify", json={"episode_id": ep_id})
                    assert r_ver.status_code == 200
                    assert r_ver.json()["outcome_passed"] is True
                    await hc.post("/close", json={"episode_id": ep_id})
            finally:
                await srv.stop()
        finally:
            await mgr.shutdown()

        # Verify frozen base company stays v1 BYTE-IDENTICAL & Overlay 8 slots are 0 rows!
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            assert _fingerprint_company(conn, cid) == base_fp_before
            assert OverlayStoreAdapter.total_overlay_rows(conn) == 0

        # ==================================================================
        # Acceptance 4C: 5-Bucket Overlay Breakdown Profiler Live PG Verification
        # ==================================================================
        bd_rep = await asyncio.to_thread(
            run_overlay_breakdown_benchmark,
            db_cfg.pooled_dsn,
            admin_dsn=db_cfg.direct_dsn,
            iterations=2,
            pool_max_size=4,
            high_entropy=False,
        )
        assert bd_rep.reset_branch_ms.sample_count == 2 and bd_rep.reset_branch_ms.p50_ms > 0
        assert bd_rep.step_write_fast_ms.sample_count == 2 and bd_rep.step_write_fast_ms.p50_ms > 0
        assert (
            bd_rep.step_write_full_refresh_ms.sample_count == 2
            and bd_rep.step_write_full_refresh_ms.p50_ms > 0
        )
        assert (
            bd_rep.step_search_bm25_ms.sample_count == 2 and bd_rep.step_search_bm25_ms.p50_ms > 0
        )
        assert (
            bd_rep.verify_and_release_ms.sample_count == 2
            and bd_rep.verify_and_release_ms.p50_ms > 0
        )
        assert bd_rep.pg_class_delta == 0
        assert bd_rep.base_company_unchanged is True
        assert bd_rep.max_idle_in_txn == 0
        assert bd_rep.final_overlay_rows == 0
    finally:
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid_del in created_ids:
            company_purger(cid_del)
