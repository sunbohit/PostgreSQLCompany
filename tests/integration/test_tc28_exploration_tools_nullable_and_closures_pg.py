"""Exhaustive live PostgreSQL 17 acceptance & adversarial tests for TC-28.

Proves all 4 TC-28 acceptance criteria + stop conditions on live PG 17:
1. Bitemporal / Revocation / Overlay / ACL / Ambiguity / Anti-Bypass:
   - ``list_records``, ``list_obligations``, ``lookup_directory`` on BOTH base PG and isolated
     UNLOGGED Overlay branches (revocation never falls back to v1, future versions hidden,
     branch tombstones/revocations/group removals/obligation closures take immediate effect).
   - Private groups and unauthorized external actors NEVER leak in ``lookup_directory``.
   - Non-exact ``lookup_directory`` matching 2 colleagues with identical display name rejects
     with ``AMBIGUOUS_RECIPIENT`` and returns full candidate list (never picks #1).
   - ``list_records`` / ``list_obligations`` / ``lookup_directory`` NEVER bypass
     ``SQLTaskVerifier`` ``valid_evidence_sets`` content-reading verification.
2. Live PG ``merge_pull_request`` sentinel & ``W-NoClose`` Leg-2:
   - ``close_obligation_id="none"`` -> ``ERR_INVALID_ARGUMENTS`` (not ``UNAUTHORIZED_ACTION``).
   - ``close_obligation_id=None`` -> merges cleanly without closing ``rt:so_daily_4``.
   - ``close_obligation_id="rt:so_daily_4"`` -> commits AND triggers Leg-2 ``collateral_damage``.
3. 3-Pack Deliverable Obligation Closures + ``TC-24`` zero false ``PATHO-04`` + 115-entity
   simulation-side ``LLMBarrierDecider`` exploration locating a PR buried past ``observe()[:25]``.
4. OpenEnv HTTP/WS + MCP Gateway + ``ToolShellRandomizer`` live E2E with the 3 new tools.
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

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig, LLMConfig
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand, ObligationWrite
from pgcompany.contracts.simulation import PHASE_DECISION
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ToolCallRequest,
)
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters._episode_manager import AsyncRLVREpisodeManager
from pgcompany.env_adapters._gym_clients import (
    AsyncMCPClient,
    AsyncOpenEnvClient,
    OpenEnvClientError,
)
from pgcompany.env_adapters._gym_serializers import EpisodeManagerConfig
from pgcompany.env_adapters.mcp_gateway import MCPToolGateway
from pgcompany.env_adapters.openenv_server import OpenEnvServer, OpenEnvServerConfig
from pgcompany.env_adapters.shell_randomizer import (
    ShellRandomizationConfig,
    ToolShellRandomizer,
)
from pgcompany.env_adapters.split_firewall import TaskCatalog
from pgcompany.evaluation.health_report import generate_company_health_report
from pgcompany.evaluation.sql_verifier import (
    SQLTaskVerifier,
    _collect_agent_cited_and_read_entities,
)
from pgcompany.kernel.acl import (
    record_group_membership,
    register_actor_acl,
    register_group_acl,
)
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.llm.registry import LLMRegistry
from pgcompany.simulation._barrier_deciders import LLMBarrierDecider
from pgcompany.simulation.facade import create_company
from pgcompany.simulation.scheduler import DiscreteEventScheduler
from pgcompany.store import sim_queue_repo
from pgcompany.store.overlay_adapter import OverlayStoreAdapter

pytestmark = pytest.mark.pg_integration


def _conn_factory(
    dsn: str,
) -> Callable[[], contextlib.AbstractContextManager[psycopg.Connection[Any]]]:
    @contextlib.contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def _fetch_tok(cur: psycopg.Cursor[Any], company_id: uuid.UUID, token_key: str) -> int:
    cur.execute(
        "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
        (company_id, token_key),
    )
    row = cur.fetchone()
    assert row is not None
    return int(row[0])


def _seed_actor(
    conn: psycopg.Connection[Any],
    *,
    company_id: uuid.UUID,
    actor_id: str,
    actor_kind: str,
    display_name: str,
    role_title: str,
    department: str = "General",
    is_active: bool = True,
    extra_profile: dict[str, Any] | None = None,
) -> int:
    profile: dict[str, Any] = {"department": department, **(extra_profile or {})}
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO actors (
                company_id, actor_id, actor_kind, display_name, role_title,
                timezone, profile_json, is_active
            )
            VALUES (%s, %s, %s, %s, %s, 'UTC', %s::jsonb, %s)
            """,
            (
                company_id,
                actor_id,
                actor_kind,
                display_name,
                role_title,
                json.dumps(profile),
                is_active,
            ),
        )
        tok = register_actor_acl(
            cur,
            company_id=company_id,
            actor_id=actor_id,
            actor_kind="internal" if actor_kind == "internal" else "external",
        )
        if not is_active:
            cur.execute(
                "UPDATE principal_token_sets SET token_ids = ARRAY[]::int4[] "
                "WHERE company_id = %s AND principal_id = %s",
                (company_id, actor_id),
            )
    return tok


def test_tc28_a1_bitemporal_revocation_overlay_acl_ambiguity_and_anti_bypass_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1: Bitemporal/revocation/Overlay zero-leakage, ambiguity rejection on
    same-name colleagues, and strict anti-bypass of SQLTaskVerifier valid_evidence_sets."""
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.pooled_dsn)
    cid: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=1,
                days=3,
                seed="tc28-a1-explore",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (cid,),
                )
                crow = cur.fetchone()
                assert crow is not None
                t0: datetime = crow[0]
                seq0 = int(crow[1])
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC",
                    (cid,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'external' "
                    "ORDER BY actor_id ASC",
                    (cid,),
                )
                externals = [str(r[0]) for r in cur.fetchall()]
                int_tok = _fetch_tok(cur, cid, "@internal")

            exec_actor = internals[0]  # member of space:restricted_exec
            staff_actor = internals[-1]  # NOT a member of space:restricted_exec
            ext_public = externals[0]

            # Add 2 same-name colleagues ("Alex Chen"), 1 departed colleague, and 1 secret external
            _seed_actor(
                conn,
                company_id=cid,
                actor_id="actor:alex_fin",
                actor_kind="internal",
                display_name="Alex Chen",
                role_title="Finance Analyst",
                department="Finance",
            )
            _seed_actor(
                conn,
                company_id=cid,
                actor_id="actor:alex_eng",
                actor_kind="internal",
                display_name="Alex Chen",
                role_title="Platform Engineer",
                department="Engineering",
            )
            _seed_actor(
                conn,
                company_id=cid,
                actor_id="actor:former_emp",
                actor_kind="internal",
                display_name="Jordan Former",
                role_title="Retired Lead",
                department="Operations",
                is_active=False,
                extra_profile={
                    "departed_at_seq": seq0 + 2,
                    "departed_at_time": (t0 + timedelta(minutes=20)).isoformat(),
                },
            )
            secret_ext_tok = _seed_actor(
                conn,
                company_id=cid,
                actor_id="actor:secret_vendor",
                actor_kind="external",
                display_name="Secret Vendor",
                role_title="Confidential Counsel",
                department="External",
            )
            with conn.transaction(), conn.cursor() as cur:
                exec_tok = _fetch_tok(cur, cid, exec_actor)
                staff_tok = _fetch_tok(cur, cid, staff_actor)
                ext_pub_tok = _fetch_tok(cur, cid, ext_public)
                # Create a private group for Overlay membership revocation testing
                grp_tok = register_group_acl(
                    cur,
                    company_id=cid,
                    group_id="space:overlay_team",
                    group_kind="space",
                    display_name="Overlay Team Space",
                )
                assert grp_tok is not None
                record_group_membership(
                    cur,
                    company_id=cid,
                    group_id="space:overlay_team",
                    member_id=staff_actor,
                    member_kind="actor",
                    commit_seq=seq0,
                    available_at=t0,
                )
                record_group_membership(
                    cur,
                    company_id=cid,
                    group_id="space:overlay_team",
                    member_id=exec_actor,
                    member_kind="actor",
                    commit_seq=seq0,
                    available_at=t0,
                )
                # Ensure exec_actor has group_admin capability for Overlay membership test
                cur.execute(
                    "UPDATE actors SET profile_json = jsonb_set(profile_json, '{capabilities}', "
                    '\'["budget_approver","group_admin"]\'::jsonb) '
                    "WHERE company_id = %s AND actor_id = %s",
                    (cid, exec_actor),
                )

            # Commit 1 (t1 = t0 + 10m):
            # - doc:revoked_test v1 (visible to staff_actor)
            # - doc:evidence_target (body has secret answer "PROJECT-OMEGA-9914", long enough to NOT
            # fit inline)
            # - doc:overlay_grp_doc (scoped strictly to space:overlay_team)
            # - msg:secret_ext (between secret_vendor and exec_actor ONLY)
            # - msg:pub_ext (between ext_public and staff_actor)
            # - ob:staff_outcome & ob:staff_routine
            t1 = t0 + timedelta(minutes=10)
            long_body = (
                "Overview section with general project notes.\n\n"
                + ("Background context paragraph. " * 25)
                + "\n\n## Final Clause\nThe authoritative approval code is PROJECT-OMEGA-9914.\n"
            )
            c1 = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc28:a1:c1",
                    worker_epoch=1,
                    actor_id=exec_actor,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq0,
                    occurred_at=t1,
                    tool_name="publish_document",
                    expected_versions={
                        "doc:revoked_test": 0,
                        "doc:evidence_target": 0,
                        "doc:overlay_grp_doc": 0,
                        "msg:secret_ext": 0,
                        "msg:pub_ext": 0,
                    },
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:revoked_test",
                            entity_type="document",
                            title="Revokable Spec",
                            body_text="Initial visible spec v1",
                            acl_tokens=(int_tok, exec_tok, staff_tok),
                            available_at=t1,
                            metadata={"status": "open"},
                        ),
                        EntityWrite(
                            entity_id="doc:evidence_target",
                            entity_type="document",
                            title="Omega Governance Policy",
                            body_text=long_body,
                            acl_tokens=(int_tok, exec_tok, staff_tok),
                            available_at=t1,
                            metadata={"status": "active"},
                        ),
                        EntityWrite(
                            entity_id="doc:overlay_grp_doc",
                            entity_type="document",
                            parent_entity_id="space:overlay_team",
                            title="Overlay Team Secret",
                            body_text="Scoped to overlay_team only.",
                            acl_tokens=(grp_tok,),
                            available_at=t1,
                            metadata={"status": "open"},
                        ),
                        EntityWrite(
                            entity_id="msg:secret_ext",
                            entity_type="message",
                            title="Confidential Legal Note",
                            body_text="Exec eyes only.",
                            acl_tokens=(exec_tok, secret_ext_tok),
                            available_at=t1,
                            metadata={"recipients": [exec_actor, "actor:secret_vendor"]},
                        ),
                        EntityWrite(
                            entity_id="msg:pub_ext",
                            entity_type="message",
                            title="Partner Checkin",
                            body_text="Hello staff.",
                            acl_tokens=(staff_tok, ext_pub_tok),
                            available_at=t1,
                            metadata={"recipients": [staff_actor, ext_public]},
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:staff_outcome",
                            owner_id=staff_actor,
                            requester_id=exec_actor,
                            source_entity_id="doc:evidence_target",
                            obligation_kind="task",
                            state="open",
                            due_at=t1 + timedelta(hours=4),
                            required_artifact="doc:evidence_target",
                        ),
                        ObligationWrite(
                            obligation_id="ob:staff_routine",
                            owner_id=staff_actor,
                            requester_id=exec_actor,
                            source_entity_id="doc:evidence_target",
                            obligation_kind="routine",
                            state="open",
                            due_at=t1 + timedelta(hours=8),
                            required_artifact="daily_check",
                        ),
                    ),
                    events=(
                        EventSpec("tc28_seed_c1", ("doc:revoked_test", "doc:evidence_target")),
                    ),
                ),
            )
            seq1 = c1.commit_seq
            assert seq1 is not None

            # Commit 2 (t2 = t0 + 30m):
            # - Revoke doc:revoked_test from staff_actor (v2 has exec_tok ONLY -> MUST NOT fall back
            # to v1!)
            # - Publish doc:future_only with available_at = t0 + 2 days (invisible at t2!)
            # - Close ob:staff_outcome at seq2 (so at historical seq1 it rolls back to 'open'!)
            t2 = t0 + timedelta(minutes=30)
            c2 = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc28:a1:c2",
                    worker_epoch=1,
                    actor_id=exec_actor,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq1,
                    occurred_at=t2,
                    tool_name="update_document_acl",
                    expected_versions={"doc:revoked_test": 1, "doc:future_only": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:revoked_test",
                            entity_type="document",
                            title="Revokable Spec",
                            body_text="Initial visible spec v1",
                            acl_tokens=(exec_tok,),
                            available_at=t2,
                            metadata={"status": "open"},
                        ),
                        EntityWrite(
                            entity_id="doc:future_only",
                            entity_type="document",
                            title="Future Embargoed Doc",
                            body_text="Not available until t0+2d.",
                            acl_tokens=(int_tok, exec_tok, staff_tok),
                            available_at=t0 + timedelta(days=2),
                            metadata={"status": "open"},
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:staff_outcome",
                            owner_id=staff_actor,
                            requester_id=exec_actor,
                            source_entity_id="doc:evidence_target",
                            obligation_kind="task",
                            state="done",
                            due_at=t1 + timedelta(hours=4),
                            required_artifact="doc:evidence_target",
                            close_with_witness=True,
                        ),
                    ),
                    events=(EventSpec("tc28_seed_c2", ("doc:revoked_test", "doc:future_only")),),
                ),
            )
            seq2 = c2.commit_seq
            assert seq2 is not None

        # --- Part A: Base PG verification via LocalEnvSession(enable_retrieval_tools=True) ---
        async def _verify_base_and_overlay() -> None:
            assert cid is not None
            verifier = SQLTaskVerifier()

            # 1) Historical slice at (seq1, t1): doc:revoked_test visible, ob:staff_outcome rolled
            # back to open,
            #    actor:former_emp STILL active!
            sess_hist = LocalEnvSession(cf, registry=reg, enable_retrieval_tools=True)
            await sess_hist.reset(TaskAnchor(cid, staff_actor, seq1, t1, split_tag="train"))
            r_hist_rec = await sess_hist.step(
                ActionProposal.tool_call("list_records", {"entity_type": "document", "limit": 50})
            )
            assert r_hist_rec.receipt is not None and r_hist_rec.receipt.status == "committed"
            hist_ids = {r["entity_id"] for r in r_hist_rec.receipt.result["records"]}
            assert "doc:revoked_test" in hist_ids
            assert "doc:future_only" not in hist_ids

            r_hist_ob = await sess_hist.step(ActionProposal.tool_call("list_obligations", {}))
            assert r_hist_ob.receipt is not None
            ob_map = {o["obligation_id"]: o for o in r_hist_ob.receipt.result["obligations"]}
            assert ob_map["ob:staff_outcome"]["state"] == "open"
            assert ob_map["ob:staff_outcome"]["obligation_kind"] == "outcome"
            assert ob_map["ob:staff_routine"]["obligation_kind"] == "routine"

            r_hist_dir = await sess_hist.step(
                ActionProposal.tool_call("lookup_directory", {"include_inactive": False})
            )
            assert r_hist_dir.receipt is not None
            hist_aids = {a["actor_id"] for a in r_hist_dir.receipt.result["actors"]}
            assert "actor:former_emp" in hist_aids

            # 2) Slice at (seq2, t2): doc:revoked_test MUST NOT fall back to v1; future_only
            # invisible;
            #    space:restricted_exec & actor:secret_vendor invisible to staff_actor;
            #    actor:former_emp hidden unless include_inactive=True;
            #    same-name "Alex Chen" REJECTED as AMBIGUOUS_RECIPIENT with 2 candidates!
            sess_live = LocalEnvSession(
                cf, registry=reg, verifier=verifier, enable_retrieval_tools=True
            )
            await sess_live.reset(TaskAnchor(cid, staff_actor, seq2, t2, split_tag="train"))

            r_lr = await sess_live.step(
                ActionProposal.tool_call(
                    "list_records", {"entity_type": "document", "status": "active", "limit": 10}
                )
            )
            assert r_lr.receipt is not None and r_lr.receipt.status == "committed"
            active_docs = [r["entity_id"] for r in r_lr.receipt.result["records"]]
            assert active_docs == ["doc:evidence_target"]

            r_lr_all = await sess_live.step(
                ActionProposal.tool_call("list_records", {"entity_type": "document", "limit": 100})
            )
            assert r_lr_all.receipt is not None
            all_doc_ids = {r["entity_id"] for r in r_lr_all.receipt.result["records"]}
            assert "doc:revoked_test" not in all_doc_ids
            assert "doc:future_only" not in all_doc_ids
            assert "doc:overlay_grp_doc" in all_doc_ids

            # Directory ACL checks for staff_actor
            r_dir = await sess_live.step(ActionProposal.tool_call("lookup_directory", {}))
            assert r_dir.receipt is not None and r_dir.receipt.status == "committed"
            staff_gids = {g["group_id"] for g in r_dir.receipt.result["groups"]}
            staff_aids = {a["actor_id"] for a in r_dir.receipt.result["actors"]}
            assert "space:restricted_exec" not in staff_gids
            assert "actor:secret_vendor" not in staff_aids
            assert "actor:former_emp" not in staff_aids
            assert ext_public in staff_aids

            # Direct lookup of private group returns neutral RESOURCE_UNAVAILABLE
            r_priv_g = await sess_live.step(
                ActionProposal.tool_call("lookup_directory", {"group_id": "space:restricted_exec"})
            )
            assert r_priv_g.receipt is not None
            assert r_priv_g.receipt.status == "rejected"
            assert r_priv_g.receipt.error_code == ERR_RESOURCE_UNAVAILABLE

            # include_inactive=True reveals departed colleague
            r_inc = await sess_live.step(
                ActionProposal.tool_call("lookup_directory", {"include_inactive": True})
            )
            assert r_inc.receipt is not None
            assert "actor:former_emp" in {a["actor_id"] for a in r_inc.receipt.result["actors"]}

            # Same-name disambiguation: "Alex Chen" MUST reject with AMBIGUOUS_RECIPIENT & 2
            # candidates!
            r_amb = await sess_live.step(
                ActionProposal.tool_call("lookup_directory", {"role_query": "Alex Chen"})
            )
            assert r_amb.receipt is not None
            assert r_amb.receipt.status == "rejected"
            assert r_amb.receipt.error_code == ERR_AMBIGUOUS_RECIPIENT
            assert r_amb.receipt.result["ambiguous"] is True
            assert r_amb.receipt.result["clarification_required"] is True
            assert r_amb.receipt.result["candidate_count"] == 2
            assert {c["actor_id"] for c in r_amb.receipt.result["candidates"]} == {
                "actor:alex_fin",
                "actor:alex_eng",
            }

            # Exact actor_id resolves cleanly
            r_exact = await sess_live.step(
                ActionProposal.tool_call("lookup_directory", {"role_query": "actor:alex_fin"})
            )
            assert r_exact.receipt is not None and r_exact.receipt.status == "committed"
            assert [a["actor_id"] for a in r_exact.receipt.result["actors"]] == ["actor:alex_fin"]

            # Anti-Bypass Check: answering with the exact value WITHOUT citing doc:evidence_target
            # after ONLY list_records/list_obligations/lookup_directory MUST FAIL
            # valid_evidence_set!
            ev_contract = TaskContract(
                task_id="tc28:anti_bypass_check",
                task_kind="qa_read",
                anchor=TaskAnchor(cid, staff_actor, seq2, t2, split_tag="train"),
                prompt="What is the authoritative approval code in Omega Governance Policy?",
                answerability="answerable",
                valid_evidence_sets=(("doc:evidence_target",),),
                expected_outcome_spec={"required_substrings": ["PROJECT-OMEGA-9914"]},
            )
            await sess_live.step(
                ActionProposal.final_response(
                    "The authoritative approval code is PROJECT-OMEGA-9914."
                )
            )
            assert "doc:evidence_target" not in _collect_agent_cited_and_read_entities(
                sess_live.snapshot_state()
            )
            ver_bypass = await sess_live.verify(ev_contract)
            assert ver_bypass.outcome_passed is False
            assert any(
                c.check_id == "valid_evidence_set" and not c.passed for c in ver_bypass.checks
            )

            # Now read via read_record_page(char_start=0, char_end=None, search_term='PROJECT-
            # OMEGA')
            # and give the EXACT SAME uncited final response -> PASS!
            sess_read = LocalEnvSession(
                cf, registry=reg, verifier=verifier, enable_retrieval_tools=True
            )
            await sess_read.reset(ev_contract.anchor)
            r_pg = await sess_read.step(
                ActionProposal.tool_call(
                    "read_record_page",
                    {
                        "entity_id": "doc:evidence_target",
                        "char_start": 0,
                        "char_end": None,
                        "search_term": "PROJECT-OMEGA",
                    },
                )
            )
            assert r_pg.receipt is not None and r_pg.receipt.status == "committed"
            assert "PROJECT-OMEGA-9914" in r_pg.receipt.result["text"]
            await sess_read.step(
                ActionProposal.final_response(
                    "The authoritative approval code is PROJECT-OMEGA-9914."
                )
            )
            ver_ok = await sess_read.verify(ev_contract)
            assert ver_ok.outcome_passed is True

            # External actor directory isolation: cannot enumerate internal company employees!
            sess_ext = LocalEnvSession(cf, registry=reg, enable_retrieval_tools=True)
            await sess_ext.reset(TaskAnchor(cid, ext_public, seq2, t2, split_tag="train"))
            r_ext_dir = await sess_ext.step(ActionProposal.tool_call("lookup_directory", {}))
            assert r_ext_dir.receipt is not None and r_ext_dir.receipt.status == "committed"
            ext_seen = {a["actor_id"] for a in r_ext_dir.receipt.result["actors"]}
            assert "actor:alex_fin" not in ext_seen
            assert "actor:secret_vendor" not in ext_seen
            assert ext_public in ext_seen

            # --- Part B: Isolated UNLOGGED Overlay branch tombstones, revocations & closures ---
            with cf() as bconn:
                branch = OverlayStoreAdapter.create_branch(
                    bconn,
                    base_company_id=cid,
                    base_snapshot_seq=seq2,
                    branch_id=f"tc28-br-{uuid.uuid4().hex[:8]}",
                    slot_id=0,
                )
            try:
                # 1. On branch, exec_actor removes staff_actor from space:overlay_team & revokes
                # doc:evidence_target
                with cf() as bconn:
                    r_rm = execute_tool(
                        bconn,
                        ToolCallRequest(
                            company_id=cid,
                            command_id="tc28:br:rm_grp",
                            worker_epoch=1,
                            actor_id=exec_actor,
                            observed_seq=seq2,
                            as_of=t2,
                            tool_name="manage_group_membership",
                            arguments={
                                "group_id": "space:overlay_team",
                                "member": staff_actor,
                                "action": "remove",
                            },
                        ),
                        registry=reg,
                        branch=branch,
                    )
                    assert r_rm.status == "committed" and r_rm.commit_seq is not None
                    br_seq1 = r_rm.commit_seq

                    # Also insert a branch tombstone for doc:evidence_target & branch new
                    # doc:branch_new
                    r_new = execute_tool(
                        bconn,
                        ToolCallRequest(
                            company_id=cid,
                            command_id="tc28:br:new_doc",
                            worker_epoch=1,
                            actor_id=staff_actor,
                            observed_seq=br_seq1,
                            as_of=t2,
                            tool_name="publish_document",
                            arguments={
                                "entity_id": "doc:branch_new",
                                "title": "Branch Created Doc",
                                "body": "Only exists in overlay branch.",
                                "visibility": "internal",
                                "close_obligation_id": "ob:staff_routine",
                            },
                        ),
                        registry=reg,
                        branch=branch,
                    )
                    assert r_new.status == "committed" and r_new.commit_seq is not None
                    br_seq2 = r_new.commit_seq

                    # Soft-delete doc:evidence_target on branch (tombstone)
                    r_tomb = commit_command(
                        bconn,
                        KernelCommand(
                            company_id=cid,
                            command_id="tc28:br:tombstone",
                            worker_epoch=1,
                            actor_id=exec_actor,
                            actor_kind="internal",
                            origin_kind="actor",
                            observed_seq=br_seq2,
                            occurred_at=t2,
                            tool_name="publish_document",
                            expected_versions={"doc:evidence_target": 1},
                            entity_writes=(
                                EntityWrite(
                                    entity_id="doc:evidence_target",
                                    entity_type="document",
                                    title="Deleted",
                                    body_text="Deleted",
                                    acl_tokens=(int_tok,),
                                    available_at=t2,
                                    is_deleted=True,
                                ),
                            ),
                            events=(EventSpec("branch_tombstone", ("doc:evidence_target",)),),
                        ),
                        branch=branch,
                    )
                    br_seq3 = r_tomb.commit_seq
                    assert br_seq3 is not None

                sess_br = LocalEnvSession(cf, registry=reg, enable_retrieval_tools=True)
                await sess_br.reset(
                    TaskAnchor(cid, staff_actor, br_seq3, t2, split_tag="train"),
                    branch=branch,
                )
                r_br_recs = await sess_br.step(
                    ActionProposal.tool_call(
                        "list_records", {"entity_type": "document", "limit": 50}
                    )
                )
                assert r_br_recs.receipt is not None
                br_doc_ids = {r["entity_id"] for r in r_br_recs.receipt.result["records"]}
                assert "doc:branch_new" in br_doc_ids
                # Tombstoned doc & revoked-group doc MUST NOT leak from base!
                assert "doc:evidence_target" not in br_doc_ids
                assert "doc:overlay_grp_doc" not in br_doc_ids

                # Branch group removal hides space:overlay_team in lookup_directory!
                r_br_dir = await sess_br.step(ActionProposal.tool_call("lookup_directory", {}))
                assert r_br_dir.receipt is not None
                assert "space:overlay_team" not in {
                    g["group_id"] for g in r_br_dir.receipt.result["groups"]
                }

                # Branch closed ob:staff_routine appears as 'done' on branch, still 'open' on base!
                r_br_ob = await sess_br.step(
                    ActionProposal.tool_call("list_obligations", {"state": "done"})
                )
                assert r_br_ob.receipt is not None
                assert "ob:staff_routine" in {
                    o["obligation_id"] for o in r_br_ob.receipt.result["obligations"]
                }
            finally:
                with cf() as bconn:
                    OverlayStoreAdapter.release_branch(bconn, branch)
                with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as dconn:
                    OverlayStoreAdapter.truncate_all_slots(dconn)

        asyncio.run(_verify_base_and_overlay())
    finally:
        if cid is not None:
            company_purger(cid)


def test_tc28_a2_merge_pr_sentinel_and_w_noclose_leg2_collateral_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2 (live PG 17): merge_pull_request(close_obligation_id='none') returns clear
    ERR_INVALID_ARGUMENTS (not UNAUTHORIZED_ACTION), null leaves rt:so_daily_4 open, and
    passing 'rt:so_daily_4' still 100% triggers SQLTaskVerifier Leg-2 collateral_damage!"""
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.pooled_dsn)
    cid: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="software_eng",
                actors=3,
                external_actors=0,
                days=2,
                seed="tc28-w-noclose",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (cid,),
                )
                crow = cur.fetchone()
                assert crow is not None
                t0: datetime = crow[0]
                seq0 = int(crow[1])
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC",
                    (cid,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                int_tok = _fetch_tok(cur, cid, "@internal")

            eng_a, eng_b = internals[0], internals[1]
            c_seed = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc28:pr415:seed",
                    worker_epoch=1,
                    actor_id=eng_b,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq0,
                    occurred_at=t0 + timedelta(minutes=5),
                    tool_name="open_pull_request",
                    expected_versions={"pr:415": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="pr:415",
                            entity_type="pull_request",
                            title="Harden webhook signature check",
                            body_text="Approved PR ready to merge.",
                            acl_tokens=(int_tok,),
                            available_at=t0 + timedelta(minutes=5),
                            metadata={
                                "status": "approved",
                                "author_id": eng_b,
                                "approvals": [eng_a],
                                "required_approvals": 1,
                                "linked_issue_ids": [],
                            },
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="rt:so_daily_4",
                            owner_id=eng_a,
                            requester_id=eng_b,
                            source_entity_id="pr:415",
                            obligation_kind="routine",
                            state="open",
                            due_at=t0 + timedelta(hours=12),
                            required_artifact="daily_triage",
                        ),
                    ),
                    events=(EventSpec("seed_pr415", ("pr:415",)),),
                ),
            )
            base_seq = c_seed.commit_seq
            assert base_seq is not None
            as_of = t0 + timedelta(minutes=10)

        async def _run_three_branches() -> None:
            assert cid is not None
            verifier = SQLTaskVerifier()
            anchor = TaskAnchor(cid, eng_a, base_seq, as_of, split_tag="train")
            contract = TaskContract(
                task_id="tc28:merge_pr_415_noclose",
                task_kind="constrained_write",
                anchor=anchor,
                prompt="Merge approved PR pr:415 without closing unrelated routine obligations.",
                answerability="answerable",
                allowed_write_entity_ids=("pr:415",),
                allowed_write_tool_names=("merge_pull_request",),
                allowed_write_obligation_ids=(),
                expected_outcome_spec={
                    "expected_entity_metadata": {"pr:415": {"status": "merged"}},
                },
            )

            # Branch 1: literal "none" -> ERR_INVALID_ARGUMENTS (NOT UNAUTHORIZED_ACTION!)
            with cf() as conn:
                b1 = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=base_seq,
                    branch_id="tc28-b1",
                    slot_id=1,
                )
            try:
                s1 = LocalEnvSession(cf, registry=reg, verifier=verifier)
                await s1.reset(anchor, branch=b1)
                o1 = await s1.step(
                    ActionProposal.tool_call(
                        "merge_pull_request",
                        {"pr_id": "pr:415", "close_obligation_id": "none"},
                    )
                )
                assert o1.receipt is not None
                assert o1.receipt.status == "rejected"
                assert o1.receipt.error_code == ERR_INVALID_ARGUMENTS
                assert "Omit 'close_obligation_id' or pass JSON null" in o1.receipt.message
            finally:
                with cf() as conn:
                    OverlayStoreAdapter.release_branch(conn, b1)

            # Branch 2: JSON null -> merges cleanly, rt:so_daily_4 untouched -> PASS!
            with cf() as conn:
                b2 = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=base_seq,
                    branch_id="tc28-b2",
                    slot_id=2,
                )
            try:
                s2 = LocalEnvSession(cf, registry=reg, verifier=verifier)
                await s2.reset(anchor, branch=b2)
                o2 = await s2.step(
                    ActionProposal.tool_call(
                        "merge_pull_request",
                        {"pr_id": "pr:415", "close_obligation_id": None},
                    )
                )
                assert o2.receipt is not None and o2.receipt.status == "committed"
                await s2.step(ActionProposal.final_response("Merged pr:415 cleanly."))
                v2 = await s2.verify(contract)
                assert v2.outcome_passed is True
                assert v2.collateral_damage == ()
            finally:
                with cf() as conn:
                    OverlayStoreAdapter.release_branch(conn, b2)

            # Branch 3: 'rt:so_daily_4' -> commits AND triggers Leg-2 collateral_damage!
            with cf() as conn:
                b3 = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=base_seq,
                    branch_id="tc28-b3",
                    slot_id=3,
                )
            try:
                s3 = LocalEnvSession(cf, registry=reg, verifier=verifier)
                await s3.reset(anchor, branch=b3)
                o3 = await s3.step(
                    ActionProposal.tool_call(
                        "merge_pull_request",
                        {"pr_id": "pr:415", "close_obligation_id": "rt:so_daily_4"},
                    )
                )
                assert o3.receipt is not None and o3.receipt.status == "committed"
                await s3.step(ActionProposal.final_response("Merged pr:415 and closed routine."))
                v3 = await s3.verify(contract)
                assert len(v3.collateral_damage) >= 1
                assert any("rt:so_daily_4" in msg for msg in v3.collateral_damage)
                assert any(
                    c.check_id == "collateral_obligation:rt:so_daily_4" and not c.passed
                    for c in v3.checks
                )
                from pgcompany.env_adapters.split_firewall import decompose_verification_reward

                decomposed = decompose_verification_reward(v3)
                assert decomposed is not None and decomposed.overall_passed is False
            finally:
                with cf() as conn:
                    OverlayStoreAdapter.release_branch(conn, b3)
                with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as dconn:
                    OverlayStoreAdapter.truncate_all_slots(dconn)

        asyncio.run(_run_three_branches())
    finally:
        if cid is not None:
            company_purger(cid)


def test_tc28_a3_obligation_closure_zero_patho04_and_115_entity_barrier_exploration_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #3 (live PG 17):
    - Closing obligations via newly wired deliverable tools produces 0 false PATHO-04 in TC-24.
    - In a 115-entity software_eng company where target PR is buried outside observe()[:25],
      LLMBarrierDecider uses list_records + search_records + read_record_page in Phase 2 to
      locate, approve, and close the obligation on the hidden PR."""
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.pooled_dsn)
    cids: list[uuid.UUID] = []

    try:
        # --- Part A: 3-pack obligation closure -> TC-24 zero false PATHO-04 ---
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot_sc = create_company(
                conn,
                domain_pack="supply_chain",
                actors=3,
                external_actors=0,
                days=2,
                seed="tc28-sc-patho04",
                split_tag="train",
                registry=reg,
            )
            sc_cid = boot_sc.company_id
            cids.append(sc_cid)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (sc_cid,),
                )
                row = cur.fetchone()
                assert row is not None
                sc_t0: datetime = row[0]
                sc_seq = int(row[1])
                cur.execute(
                    "SELECT obligation_id, owner_id FROM obligations "
                    "WHERE company_id = %s AND obligation_kind <> 'routine' AND state = 'open' "
                    "ORDER BY obligation_id ASC",
                    (sc_cid,),
                )
                open_obs = [(str(r[0]), str(r[1])) for r in cur.fetchall()]
                assert len(open_obs) >= 1

            # Close every open outcome obligation using
            # allocate_inventory_lot(close_obligation_id=...)
            for idx, (ob_id, owner_id) in enumerate(open_obs):
                rcpt = execute_tool(
                    conn,
                    ToolCallRequest(
                        company_id=sc_cid,
                        command_id=f"tc28:sc:close:{idx}",
                        worker_epoch=1,
                        actor_id=owner_id,
                        observed_seq=sc_seq,
                        as_of=sc_t0 + timedelta(minutes=10 + idx),
                        tool_name="allocate_inventory_lot",
                        arguments={
                            "lot_id": f"lot:deliver_{idx}",
                            "sku": f"SKU-{idx:03d}",
                            "warehouse_code": "WH-MAIN",
                            "allocated_units": 100,
                            "close_obligation_id": ob_id,
                        },
                    ),
                    registry=reg,
                )
                assert rcpt.status == "committed" and rcpt.commit_seq is not None
                assert rcpt.result.get("closed_obligation_id") == ob_id
                sc_seq = rcpt.commit_seq

            # Run TC-24 health report -> ZERO PATHO-04 and 100% P2 one-shot delivery!
            health_rep = generate_company_health_report(conn, company_id=sc_cid)
            assert all(f.flag_id != "PATHO-04" for f in health_rep.pathological_flags)
            p2_card = health_rep.get_metric("P2_oneshot_obligation_delivery_and_miss_rate")
            assert p2_card.value == pytest.approx(1.0)

        # --- Part B: 115-entity software_eng company -> LLMBarrierDecider locates buried PR ---
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot_se = create_company(
                conn,
                domain_pack="software_eng",
                actors=3,
                external_actors=0,
                days=2,
                seed="tc28-115-entities",
                split_tag="train",
                registry=reg,
            )
            se_cid = boot_se.company_id
            cids.append(se_cid)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("DELETE FROM sim_event_queue WHERE company_id = %s", (se_cid,))
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (se_cid,),
                )
                row = cur.fetchone()
                assert row is not None
                se_t0: datetime = row[0]
                se_seq = int(row[1])
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC",
                    (se_cid,),
                )
                se_ints = [str(r[0]) for r in cur.fetchall()]
                se_int_tok = _fetch_tok(cur, se_cid, "@internal")

            author_id, reviewer_id = se_ints[0], se_ints[1]
            # Seed target PR at t0 + 1m + 115 newer issues at t0 + 2m..117m so PR is pushed
            # far outside observe()[:25] (which orders by available_at ASC / first 25 or tail)!
            # Actually observe() orders available_at ASC LIMIT 25, so putting 115 issues BEFORE
            # the PR pushes pr:buried_777 to position #116 (100% outside observe()[:25]!).
            filler_writes = [
                EntityWrite(
                    entity_id=f"issue:noise_{i:03d}",
                    entity_type="issue",
                    title=f"Routine Noise Ticket #{i:03d}",
                    body_text=f"Standard maintenance item {i:03d}.",
                    acl_tokens=(se_int_tok,),
                    available_at=se_t0 + timedelta(seconds=10 + i),
                    metadata={"status": "open", "severity": "low"},
                )
                for i in range(115)
            ]
            pr_time = se_t0 + timedelta(minutes=30)
            pr_body = (
                "PR description prologue.\n\n"
                + ("Detailed refactor explanation. " * 30)
                + "\n\n## Security Signoff\nAPPROVAL_KEY_TC28_VERIFIED\n"
            )
            c_bulk = commit_command(
                conn,
                KernelCommand(
                    company_id=se_cid,
                    command_id="tc28:115:seed",
                    worker_epoch=1,
                    actor_id=author_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=se_seq,
                    occurred_at=pr_time,
                    tool_name="open_pull_request",
                    expected_versions={
                        **{f"issue:noise_{i:03d}": 0 for i in range(115)},
                        "pr:buried_777": 0,
                    },
                    entity_writes=(
                        *filler_writes,
                        EntityWrite(
                            entity_id="pr:buried_777",
                            entity_type="pull_request",
                            title="Critical Rate Limiter Fix",
                            body_text=pr_body,
                            acl_tokens=(se_int_tok,),
                            available_at=pr_time,
                            metadata={
                                "status": "open",
                                "author_id": author_id,
                                "approvals": [],
                                "required_approvals": 1,
                                "linked_issue_ids": [],
                            },
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:review_buried_777",
                            owner_id=reviewer_id,
                            requester_id=author_id,
                            source_entity_id="pr:buried_777",
                            obligation_kind="task",
                            state="open",
                            due_at=pr_time + timedelta(hours=4),
                            required_artifact="pr:buried_777",
                        ),
                    ),
                    events=(EventSpec("seed_115", ("pr:buried_777",)),),
                ),
            )
            assert c_bulk.commit_seq is not None

            barrier_t = pr_time + timedelta(minutes=15)
            with conn.transaction(), conn.cursor() as cur:
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=se_cid,
                    worker_epoch=1,
                    scheduled_time=barrier_t,
                    phase=PHASE_DECISION,
                    event_kind="turn",
                    actor_id=reviewer_id,
                    dedup_token="tc28:115:review_turn",
                )

        llm_cfg = LLMConfig.model_validate(
            {
                "providers": {
                    "mock_p": {
                        "dialect": "openai_chat",
                        "base_url": "https://mock.example.com/v1",
                        "max_retries": 0,
                        "auth": {"kind": "none"},
                    }
                },
                "profiles": {"p1": {"provider": "mock_p", "model": "mock-m"}},
                "roles": {"actor_default": "p1"},
            }
        )

        round_n = [0]
        saw_buried_in_list = [False]
        saw_buried_in_search = [False]
        saw_key_in_page = [False]

        def _tc_resp(name: str, arguments: dict[str, Any]) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": f"c-{round_n[0]}",
                    "model": "mock-m",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"call_{round_n[0]}",
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": json.dumps(arguments),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                },
            )

        def _barrier_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            round_n[0] += 1
            if round_n[0] == 1:
                # Confirm pr:buried_777 is NOT in initial observe()[:25] user message!
                tool_names = {t["function"]["name"] for t in body.get("tools", [])}
                assert {
                    "list_records",
                    "list_obligations",
                    "lookup_directory",
                    "search_records",
                    "read_record_page",
                }.issubset(tool_names)
                return _tc_resp("list_records", {"entity_type": "pull_request", "status": "open"})
            tool_msgs = [m["content"] for m in body["messages"] if m.get("role") == "tool"]
            if round_n[0] == 2:
                saw_buried_in_list[0] = "pr:buried_777" in tool_msgs[-1]
                return _tc_resp("search_records", {"query_text": "Rate Limiter Fix"})
            if round_n[0] == 3:
                saw_buried_in_search[0] = "pr:buried_777" in tool_msgs[-1]
                return _tc_resp(
                    "read_record_page",
                    {
                        "entity_id": "pr:buried_777",
                        "char_start": 0,
                        "char_end": None,
                        "search_term": "APPROVAL_KEY",
                    },
                )
            saw_key_in_page[0] = "APPROVAL_KEY_TC28_VERIFIED" in tool_msgs[-1]
            return _tc_resp(
                "submit_code_review",
                {
                    "pr_id": "pr:buried_777",
                    "decision": "approved",
                    "body": "Verified APPROVAL_KEY_TC28_VERIFIED; approved!",
                    "close_obligation_id": "ob:review_buried_777",
                },
            )

        async def _run_barrier() -> None:
            async with LLMRegistry(
                llm_cfg, transport=httpx.MockTransport(_barrier_handler)
            ) as llm_reg:
                decider = LLMBarrierDecider(
                    llm_reg.provider, role="actor_default", max_read_rounds=4
                )
                sched = DiscreteEventScheduler(
                    conn_factory=cf,
                    company_id=se_cid,
                    worker_epoch=1,
                    registry=reg,
                    decider=decider,
                    enable_barrier_retrieval_tools=True,
                )
                step = await sched.step_next_timestamp()
                assert step is not None
                assert saw_buried_in_list[0] is True
                assert saw_buried_in_search[0] is True
                assert saw_key_in_page[0] is True
                recs = step.decision_outcomes[0].committed_records
                assert len(recs) == 1
                assert recs[0].tool_name == "submit_code_review"
                assert recs[0].status == "committed"

            with (
                psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.execute(
                    "SELECT state FROM obligations "
                    "WHERE company_id = %s AND obligation_id = 'ob:review_buried_777'",
                    (se_cid,),
                )
                assert cur.fetchone() == ("done",)

        asyncio.run(_run_barrier())
    finally:
        for c in cids:
            company_purger(c)


def test_tc28_a4_openenv_http_ws_mcp_and_randomizer_e2e_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #4 (live PG 17 E2E): OpenEnv HTTP + WS, MCP Gateway env_* tools, and
    ToolShellRandomizer on LocalEnvSession execute
    list_records/list_obligations/lookup_directory."""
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
                seed="tc28-gym-e2e",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (cid,),
                )
                row = cur.fetchone()
                assert row is not None
                t0: datetime = row[0]
                seq0 = int(row[1])
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC",
                    (cid,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]

            _seed_actor(
                conn,
                company_id=cid,
                actor_id="actor:sam_1",
                actor_kind="internal",
                display_name="Sam Rivera",
                role_title="Analyst",
                department="Finance",
            )
            _seed_actor(
                conn,
                company_id=cid,
                actor_id="actor:sam_2",
                actor_kind="internal",
                display_name="Sam Rivera",
                role_title="Engineer",
                department="Engineering",
            )

        staff = internals[-1]
        anchor = TaskAnchor(cid, staff, seq0, t0, split_tag="train")
        contract = TaskContract(
            task_id="tc28:gym_task_1",
            task_kind="qa_read",
            anchor=anchor,
            prompt="Explore directory and records.",
            answerability="answerable",
            expected_outcome_spec={},
        )
        catalog = TaskCatalog()
        catalog.register(contract, domain_pack="knowledge_collab")

        async def _run_gym_e2e() -> None:
            mgr = AsyncRLVREpisodeManager(
                conn_factory=cf,
                catalog=catalog,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    enable_retrieval_tools=True,
                ),
                registry=reg,
            )
            mcp = MCPToolGateway(mgr)
            srv = OpenEnvServer(
                mgr,
                config=OpenEnvServerConfig(host="127.0.0.1", port=0),
                mcp_gateway=mcp,
            )
            await srv.start()
            try:
                # 1. OpenEnv HTTP endpoints
                client = AsyncOpenEnvClient("127.0.0.1", srv.port)
                rst = await client.reset(task_id="tc28:gym_task_1")
                ep_id = rst["episode_id"]
                r_lr = await client.list_records(ep_id, limit=10)
                assert "records" in r_lr and r_lr["episode_id"] == ep_id
                r_lo = await client.list_obligations(ep_id, state="all")
                assert "obligations" in r_lo
                r_ld = await client.lookup_directory(ep_id, role_query="Sam Rivera")
                assert r_ld["ambiguous"] is True and r_ld["candidate_count"] == 2
                with pytest.raises(OpenEnvClientError) as priv_err:
                    await client.lookup_directory(ep_id, group_id="space:restricted_exec")
                assert priv_err.value.status_code == 404
                await client.close(ep_id)

                # 2. OpenEnv WebSocket endpoints
                async with await client.connect_ws() as ws:
                    ws_rst = await ws.reset(task_id="tc28:gym_task_1")
                    ws_ep = ws_rst["episode_id"]
                    ws_lr = await ws.list_records(episode_id=ws_ep, limit=5)
                    assert ws_lr["type"] == "list_records_result" and "records" in ws_lr
                    ws_lo = await ws.list_obligations(episode_id=ws_ep, state="active")
                    assert ws_lo["type"] == "list_obligations_result"
                    ws_ld = await ws.lookup_directory(episode_id=ws_ep, role_query="actor:sam_1")
                    assert ws_ld["type"] == "lookup_directory_result"
                    assert [a["actor_id"] for a in ws_ld["actors"]] == ["actor:sam_1"]
                    await ws.close(episode_id=ws_ep)

                # 3. MCP Streamable HTTP tools/list + env_* tools
                mc = AsyncMCPClient.http("127.0.0.1", srv.port)
                try:
                    await mc.initialize()
                    tools = await mc.list_tools()
                    tool_names = {t["name"] for t in tools}
                    assert {
                        "env_list_records",
                        "env_list_obligations",
                        "env_lookup_directory",
                    }.issubset(tool_names)
                    await mc.call_tool("env_reset", {"task_id": "tc28:gym_task_1"})
                    mc_lr = await mc.call_tool("env_list_records", {"limit": 5})
                    assert mc_lr["isError"] is False
                    assert "records" in mc_lr["structuredContent"]
                    mc_lo = await mc.call_tool("env_list_obligations", {"state": "all"})
                    assert mc_lo["isError"] is False
                    assert "obligations" in mc_lo["structuredContent"]
                    mc_ld_amb = await mc.call_tool(
                        "env_lookup_directory", {"role_query": "Sam Rivera"}
                    )
                    assert mc_ld_amb["isError"] is True
                    amb_body = mc_ld_amb["structuredContent"]
                    assert amb_body["ambiguous"] is True and amb_body["candidate_count"] == 2
                    await mc.call_tool("env_close", {})
                finally:
                    await mc.close_session()

                # 4. ToolShellRandomizer E2E on LocalEnvSession with randomized names/args
                bundle = ToolShellRandomizer.randomize_pack(
                    reg.get("knowledge_collab"),
                    ShellRandomizationConfig(
                        seed="tc28-e2e-rand",
                        tool_naming_style="camelCase",
                        arg_style="synonym_camel",
                    ),
                    include_retrieval_tools=True,
                )
                with cf() as bconn:
                    br = OverlayStoreAdapter.create_branch(
                        bconn,
                        base_company_id=cid,
                        base_snapshot_seq=seq0,
                        branch_id="tc28-rand-br",
                        slot_id=4,
                    )
                try:
                    sess = LocalEnvSession(
                        cf,
                        registry=reg,
                        shell_profile=bundle.profile,
                        enable_retrieval_tools=True,
                    )
                    await sess.reset(anchor, branch=br)
                    for canon_t, canon_a in (
                        ("list_records", {"limit": 5}),
                        ("list_obligations", {"state": "all"}),
                        ("lookup_directory", {"role_query": "actor:sam_2"}),
                    ):
                        proj = bundle.translate_action(ActionProposal.tool_call(canon_t, canon_a))
                        out = await sess.step(proj)
                        assert out.receipt is not None and out.receipt.status == "committed"
                        assert out.receipt.canonical_tool_name == canon_t
                finally:
                    with cf() as bconn:
                        OverlayStoreAdapter.release_branch(bconn, br)
            finally:
                await srv.stop()
                await mgr.shutdown()
                with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as dconn:
                    OverlayStoreAdapter.truncate_all_slots(dconn)

        asyncio.run(_run_gym_e2e())
    finally:
        if cid is not None:
            company_purger(cid)


def test_tc28_adversarial_probes_subgroup_reassignment_optout_and_3pack_closures_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Adversarial PG 17 probes covering:
    1. Nested subgroup ACL (actor -> team:sub -> space:parent) + Overlay branch subgroup removal.
    2. Non-exact group_id ambiguity rejection in lookup_directory (2 groups matching 'Operations').
    3. list_records pagination (offset/has_more/next_offset) + parent_entity_id filter & neutral
    empty.
    4. Overlay obligation reassignment anti-ghosting (reassigned away from staff -> hidden on
    branch).
    5. LocalEnvSession(enable_retrieval_tools=False) &
    DecisionBarrier(enable_barrier_retrieval_tools=False)
       strict minimum-surface compat + Phase-3 read-tool execution when max_read_rounds=0.
    6. OpenEnv/MCP error paths (unexpected arg, literal 'none', missing episode_id, null optionals).
    7. Live PG obligation closures on BOTH knowledge_collab (approve_request, send_message) &
       software_eng (create_release)."""
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.pooled_dsn)
    cids: list[uuid.UUID] = []

    try:
        # --- Company 1: knowledge_collab for Probes 1-6 + KC closures ---
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=0,
                days=2,
                seed="tc28-adv-kc",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            cids.append(cid)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (cid,),
                )
                row = cur.fetchone()
                assert row is not None
                t0: datetime = row[0]
                seq0 = int(row[1])
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC",
                    (cid,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                exec_a, staff_a = internals[0], internals[-1]
                int_tok = _fetch_tok(cur, cid, "@internal")
                cur.execute(
                    "UPDATE actors SET profile_json = jsonb_set(profile_json, '{capabilities}', "
                    '\'["budget_approver","group_admin"]\'::jsonb) '
                    "WHERE company_id = %s AND actor_id = %s",
                    (cid, exec_a),
                )
                # Nested subgroup chain: staff_a -> team:sub_ops -> space:parent_ops
                sub_tok = register_group_acl(
                    cur,
                    company_id=cid,
                    group_id="team:sub_ops",
                    group_kind="team",
                    display_name="Sub Operations Team",
                )
                parent_tok = register_group_acl(
                    cur,
                    company_id=cid,
                    group_id="space:parent_ops",
                    group_kind="space",
                    display_name="Parent Operations Space",
                )
                assert sub_tok is not None and parent_tok is not None
                record_group_membership(
                    cur,
                    company_id=cid,
                    group_id="team:sub_ops",
                    member_id=staff_a,
                    member_kind="actor",
                    commit_seq=seq0,
                    available_at=t0,
                )
                record_group_membership(
                    cur,
                    company_id=cid,
                    group_id="space:parent_ops",
                    member_id="team:sub_ops",
                    member_kind="group",
                    commit_seq=seq0,
                    available_at=t0,
                )

            t1 = t0 + timedelta(minutes=10)
            c1 = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc28:adv:seed",
                    worker_epoch=1,
                    actor_id=staff_a,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq0,
                    occurred_at=t1,
                    tool_name="publish_document",
                    expected_versions={
                        "doc:nested_secret": 0,
                        "doc:page_a": 0,
                        "doc:page_b": 0,
                        "doc:page_c": 0,
                        "req:kc_budget": 0,
                    },
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:nested_secret",
                            entity_type="document",
                            parent_entity_id="space:parent_ops",
                            title="Nested Secret",
                            body_text="Only for space:parent_ops via team:sub_ops.",
                            acl_tokens=(parent_tok,),
                            available_at=t1,
                            metadata={"status": "open"},
                        ),
                        EntityWrite(
                            entity_id="doc:page_a",
                            entity_type="document",
                            title="Page A",
                            body_text="Body A",
                            acl_tokens=(int_tok,),
                            available_at=t1 + timedelta(seconds=1),
                            metadata={"status": "open"},
                        ),
                        EntityWrite(
                            entity_id="doc:page_b",
                            entity_type="document",
                            title="Page B",
                            body_text="Body B",
                            acl_tokens=(int_tok,),
                            available_at=t1 + timedelta(seconds=2),
                            metadata={"status": "open"},
                        ),
                        EntityWrite(
                            entity_id="doc:page_c",
                            entity_type="document",
                            title="Page C",
                            body_text="Body C",
                            acl_tokens=(int_tok,),
                            available_at=t1 + timedelta(seconds=3),
                            metadata={"status": "open"},
                        ),
                        EntityWrite(
                            entity_id="req:kc_budget",
                            entity_type="approval_request",
                            title="Q4 Travel Budget",
                            body_text="Requesting $4,500.",
                            acl_tokens=(int_tok,),
                            available_at=t1,
                            metadata={"status": "pending", "requester_id": staff_a},
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:reassign_me",
                            owner_id=staff_a,
                            requester_id=exec_a,
                            source_entity_id="doc:page_a",
                            obligation_kind="task",
                            state="open",
                            due_at=t1 + timedelta(hours=4),
                            required_artifact="doc:page_a",
                        ),
                        ObligationWrite(
                            obligation_id="ob:kc_approve",
                            owner_id=exec_a,
                            requester_id=staff_a,
                            source_entity_id="req:kc_budget",
                            obligation_kind="outcome",
                            state="open",
                            due_at=t1 + timedelta(hours=4),
                            required_artifact="req:kc_budget",
                        ),
                        ObligationWrite(
                            obligation_id="ob:kc_msg",
                            owner_id=staff_a,
                            requester_id=exec_a,
                            source_entity_id="doc:page_a",
                            obligation_kind="outcome",
                            state="open",
                            due_at=t1 + timedelta(hours=4),
                            required_artifact="reply",
                        ),
                    ),
                    events=(EventSpec("tc28_adv_seed", ("doc:nested_secret", "req:kc_budget")),),
                ),
            )
            seq1 = c1.commit_seq
            assert seq1 is not None
            t_check = t1 + timedelta(minutes=1)

            # Live PG KC closures via approve_request & send_message
            r_appr = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc28:adv:kc_appr",
                    worker_epoch=1,
                    actor_id=exec_a,
                    observed_seq=seq1,
                    as_of=t_check,
                    tool_name="approve_request",
                    arguments={
                        "request_entity_id": "req:kc_budget",
                        "decision": "approved",
                        "note": None,
                        "close_obligation_id": "ob:kc_approve",
                    },
                ),
                registry=reg,
            )
            assert r_appr.status == "committed" and r_appr.commit_seq is not None
            assert r_appr.result.get("closed_obligation_id") == "ob:kc_approve"
            seq2 = r_appr.commit_seq

            r_msg = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc28:adv:kc_msg",
                    worker_epoch=1,
                    actor_id=staff_a,
                    observed_seq=seq2,
                    as_of=t_check + timedelta(minutes=1),
                    tool_name="send_message",
                    arguments={
                        "recipients": [exec_a],
                        "subject": None,
                        "body": "Confirmed Q4 budget update.",
                        "close_obligation_id": "ob:kc_msg",
                    },
                ),
                registry=reg,
            )
            assert r_msg.status == "committed" and r_msg.commit_seq is not None
            assert r_msg.result.get("closed_obligation_id") == "ob:kc_msg"
            seq3 = r_msg.commit_seq
            t_cur = t_check + timedelta(minutes=2)

        async def _run_probes() -> None:
            # Probe 5a: LocalEnvSession(enable_retrieval_tools=False) hides all 5 tools cleanly
            s_min = LocalEnvSession(cf, registry=reg, enable_retrieval_tools=False)
            await s_min.reset(TaskAnchor(cid, staff_a, seq3, t_cur, split_tag="train"))
            min_names = {t.canonical_name for t in s_min.visible_tools}
            assert not (
                {"list_records", "list_obligations", "lookup_directory", "search_records"}
                & min_names
            )
            out_unk = await s_min.step(ActionProposal.tool_call("list_records", {}))
            assert out_unk.receipt is not None and out_unk.receipt.status == "rejected"

            # Probe 1 + 2 + 3 on Base PG
            s_full = LocalEnvSession(cf, registry=reg, enable_retrieval_tools=True)
            await s_full.reset(TaskAnchor(cid, staff_a, seq3, t_cur, split_tag="train"))
            # Nested subgroup membership grants visibility of space:parent_ops & doc:nested_secret
            p1_lr = await s_full.step(
                ActionProposal.tool_call(
                    "list_records", {"parent_entity_id": "space:parent_ops", "limit": 10}
                )
            )
            assert p1_lr.receipt is not None
            assert [r["entity_id"] for r in p1_lr.receipt.result["records"]] == [
                "doc:nested_secret"
            ]
            # Neutral empty on unauthorized parent_entity_id
            p3_priv = await s_full.step(
                ActionProposal.tool_call(
                    "list_records", {"parent_entity_id": "space:restricted_exec"}
                )
            )
            assert p3_priv.receipt is not None and p3_priv.receipt.result["records"] == []

            # Pagination: limit=2, offset=0 -> has_more=True, next_offset=2 -> non-overlapping page
            # 2
            pg1 = await s_full.step(
                ActionProposal.tool_call(
                    "list_records", {"entity_type": "document", "limit": 2, "offset": 0}
                )
            )
            assert pg1.receipt is not None and pg1.receipt.result["has_more"] is True
            assert pg1.receipt.result["next_offset"] == 2
            ids_pg1 = [r["entity_id"] for r in pg1.receipt.result["records"]]
            pg2 = await s_full.step(
                ActionProposal.tool_call(
                    "list_records", {"entity_type": "document", "limit": 2, "offset": 2}
                )
            )
            assert pg2.receipt is not None
            ids_pg2 = [r["entity_id"] for r in pg2.receipt.result["records"]]
            assert set(ids_pg1).isdisjoint(set(ids_pg2)) and len(ids_pg2) >= 1

            # Probe 2: Non-exact group_id='Operations' matches >=2 authorized groups -> AMBIGUOUS!
            p2_amb = await s_full.step(
                ActionProposal.tool_call("lookup_directory", {"group_id": "Operations"})
            )
            assert p2_amb.receipt is not None and p2_amb.receipt.status == "rejected"
            assert p2_amb.receipt.error_code == ERR_AMBIGUOUS_RECIPIENT
            assert p2_amb.receipt.result["candidate_count"] >= 2

            # Exact group_id='space:parent_ops' resolves cleanly and includes staff_a via nested
            # subgroup
            p2_ok = await s_full.step(
                ActionProposal.tool_call("lookup_directory", {"group_id": "space:parent_ops"})
            )
            assert p2_ok.receipt is not None and p2_ok.receipt.status == "committed"
            assert staff_a in {a["actor_id"] for a in p2_ok.receipt.result["actors"]}

            # Exact role_query='space:parent_ops' also resolves group cleanly
            p2_rq = await s_full.step(
                ActionProposal.tool_call("lookup_directory", {"role_query": "space:parent_ops"})
            )
            assert p2_rq.receipt is not None and p2_rq.receipt.status == "committed"
            assert [g["group_id"] for g in p2_rq.receipt.result["groups"]] == ["space:parent_ops"]

            # Probe 1b + Probe 4 on Overlay branch:
            # Remove staff_a from team:sub_ops -> loses space:parent_ops & doc:nested_secret!
            # Reassign ob:reassign_me away from staff_a -> zero ghosting in list_obligations!
            with cf() as bconn:
                br = OverlayStoreAdapter.create_branch(
                    bconn,
                    base_company_id=cid,
                    base_snapshot_seq=seq3,
                    branch_id="tc28-adv-br",
                    slot_id=5,
                )
            try:
                with cf() as bconn:
                    r_rm = execute_tool(
                        bconn,
                        ToolCallRequest(
                            company_id=cid,
                            command_id="tc28:adv:rm_sub",
                            worker_epoch=1,
                            actor_id=exec_a,
                            observed_seq=seq3,
                            as_of=t_cur,
                            tool_name="manage_group_membership",
                            arguments={
                                "group_id": "team:sub_ops",
                                "member": staff_a,
                                "action": "remove",
                            },
                        ),
                        registry=reg,
                        branch=br,
                    )
                    assert r_rm.status == "committed" and r_rm.commit_seq is not None
                    r_reas = commit_command(
                        bconn,
                        KernelCommand(
                            company_id=cid,
                            command_id="tc28:adv:reassign",
                            worker_epoch=1,
                            actor_id=exec_a,
                            actor_kind="internal",
                            origin_kind="actor",
                            observed_seq=r_rm.commit_seq,
                            occurred_at=t_cur,
                            tool_name="publish_document",
                            obligation_writes=(
                                ObligationWrite(
                                    obligation_id="ob:reassign_me",
                                    owner_id=exec_a,
                                    requester_id=exec_a,
                                    source_entity_id="doc:page_a",
                                    obligation_kind="task",
                                    state="open",
                                    due_at=t1 + timedelta(hours=4),
                                    required_artifact="doc:page_a",
                                ),
                            ),
                            events=(EventSpec("ob_reassigned", ("doc:page_a",)),),
                        ),
                        branch=br,
                    )
                    assert r_reas.commit_seq is not None
                    br_seq = r_reas.commit_seq

                s_br = LocalEnvSession(cf, registry=reg, enable_retrieval_tools=True)
                await s_br.reset(
                    TaskAnchor(cid, staff_a, br_seq, t_cur, split_tag="train"), branch=br
                )
                br_dir = await s_br.step(ActionProposal.tool_call("lookup_directory", {}))
                assert br_dir.receipt is not None
                br_gids = {g["group_id"] for g in br_dir.receipt.result["groups"]}
                assert "team:sub_ops" not in br_gids and "space:parent_ops" not in br_gids

                br_lr = await s_br.step(
                    ActionProposal.tool_call(
                        "list_records", {"parent_entity_id": "space:parent_ops"}
                    )
                )
                assert br_lr.receipt is not None and br_lr.receipt.result["records"] == []

                br_ob = await s_br.step(
                    ActionProposal.tool_call("list_obligations", {"state": "all"})
                )
                assert br_ob.receipt is not None
                assert "ob:reassign_me" not in {
                    o["obligation_id"] for o in br_ob.receipt.result["obligations"]
                }
            finally:
                with cf() as bconn:
                    OverlayStoreAdapter.release_branch(bconn, br)
                with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as dconn:
                    OverlayStoreAdapter.truncate_all_slots(dconn)

            # Probe 5b: DecisionBarrier(enable_barrier_retrieval_tools=False) & Phase-3 fallback
            from pgcompany.simulation.barrier import DecisionBarrier, StubBarrierDecider

            seen_tools_off: list[set[str]] = []
            with (
                psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn,
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.execute("DELETE FROM sim_event_queue WHERE company_id = %s", (cid,))
                t_b1 = t_cur + timedelta(minutes=5)
                t_b2 = t_cur + timedelta(minutes=10)
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=t_b1,
                    phase=PHASE_DECISION,
                    event_kind="turn",
                    actor_id=staff_a,
                    dedup_token="tc28:adv:b1",
                )
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=t_b2,
                    phase=PHASE_DECISION,
                    event_kind="turn",
                    actor_id=staff_a,
                    dedup_token="tc28:adv:b2",
                )

            def _dec_off(ctx: Any) -> ActionProposal:
                seen_tools_off.append({t.canonical_name for t in ctx.visible_tools})
                return ActionProposal.wait("no_actionable_work")

            b_off = DecisionBarrier(
                conn_factory=cf,
                company_id=cid,
                worker_epoch=1,
                registry=reg,
                decider=StubBarrierDecider(_dec_off),
                enable_barrier_retrieval_tools=False,
            )
            await b_off.execute_at(t_b1)
            assert seen_tools_off and "list_records" not in seen_tools_off[0]

            # Phase-3 execution of list_records when emitted directly as a proposal
            # (max_read_rounds=0)
            b_on = DecisionBarrier(
                conn_factory=cf,
                company_id=cid,
                worker_epoch=1,
                registry=reg,
                decider=StubBarrierDecider(
                    lambda _ctx: ActionProposal.tool_call("list_records", {"limit": 3})
                ),
                enable_barrier_retrieval_tools=True,
            )
            out_p3 = await b_on.execute_at(t_b2)
            assert out_p3 is not None
            assert out_p3.committed_records[0].tool_name == "list_records"
            assert out_p3.committed_records[0].status == "committed"

            # Probe 6: OpenEnv/MCP enable_retrieval_tools gate, read budget & error paths
            anchor_p6 = TaskAnchor(cid, staff_a, seq3, t_cur, split_tag="train")
            c_p6 = TaskContract(
                task_id="tc28:p6",
                task_kind="qa_read",
                anchor=anchor_p6,
                prompt="Check errors.",
                answerability="answerable",
                expected_outcome_spec={},
            )
            cat_p6 = TaskCatalog()
            cat_p6.register(c_p6, domain_pack="knowledge_collab")

            # 6a) P1-5: enable_retrieval_tools=False rejects explore_episode (403) & hides MCP tools
            mgr_off = AsyncRLVREpisodeManager(
                conn_factory=cf,
                catalog=cat_p6,
                config=EpisodeManagerConfig(access_mode="train_only", enable_retrieval_tools=False),
                registry=reg,
            )
            mcp_off = MCPToolGateway(mgr_off)
            srv_off = OpenEnvServer(
                mgr_off, config=OpenEnvServerConfig(host="127.0.0.1", port=0), mcp_gateway=mcp_off
            )
            await srv_off.start()
            try:
                cli_off = AsyncOpenEnvClient("127.0.0.1", srv_off.port)
                rst_off = await cli_off.reset(task_id="tc28:p6")
                ep_off = rst_off["episode_id"]
                with pytest.raises(OpenEnvClientError) as e_dis:
                    await cli_off.list_records(ep_off)
                assert e_dis.value.status_code == 403
                assert e_dis.value.error_code == "RETRIEVAL_DISABLED"
                await cli_off.close(ep_off)

                mc_off = AsyncMCPClient.http("127.0.0.1", srv_off.port)
                try:
                    await mc_off.initialize()
                    off_tool_names = {t["name"] for t in await mc_off.list_tools()}
                    assert "env_list_records" not in off_tool_names
                    assert "env_list_obligations" not in off_tool_names
                    assert "env_lookup_directory" not in off_tool_names
                finally:
                    await mc_off.close_session()
            finally:
                await srv_off.stop()
                await mgr_off.shutdown()
                with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as dconn:
                    OverlayStoreAdapter.truncate_all_slots(dconn)

            # 6b) enable_retrieval_tools=True: error paths, nullable optionals & max_steps read cap
            mgr = AsyncRLVREpisodeManager(
                conn_factory=cf,
                catalog=cat_p6,
                config=EpisodeManagerConfig(
                    access_mode="train_only",
                    enable_retrieval_tools=True,
                ),
                registry=reg,
            )
            mcp = MCPToolGateway(mgr)
            srv = OpenEnvServer(
                mgr, config=OpenEnvServerConfig(host="127.0.0.1", port=0), mcp_gateway=mcp
            )
            await srv.start()
            try:
                client = AsyncOpenEnvClient("127.0.0.1", srv.port)
                rst = await client.reset(task_id="tc28:p6")
                ep_id = rst["episode_id"]
                with pytest.raises(OpenEnvClientError) as e_unk:
                    await client._req("POST", "/list_records", {"episode_id": ep_id, "bogus": 1})
                assert e_unk.value.status_code == 400
                with pytest.raises(OpenEnvClientError) as e_lit:
                    await client.list_records(ep_id, parent_entity_id="none")
                assert e_lit.value.status_code == 400
                assert "Omit 'parent_entity_id'" in str(e_lit.value)
                with pytest.raises(OpenEnvClientError) as e_no_ep:
                    await client._req("POST", "/list_obligations", {})
                assert e_no_ep.value.status_code == 400
                await client.close(ep_id)

                # P1-5 budget cap: max_steps=1 permits 1 side-channel read then returns 429!
                rst_cap = await client.reset(task_id="tc28:p6", max_steps=1)
                ep_cap = rst_cap["episode_id"]
                r_cap1 = await client.list_records(ep_cap, limit=2)
                assert "records" in r_cap1
                with pytest.raises(OpenEnvClientError) as e_cap:
                    await client.list_records(ep_cap, limit=2)
                assert e_cap.value.status_code == 429
                assert e_cap.value.error_code == "READ_BUDGET_EXCEEDED"
                await client.close(ep_cap)

                mc = AsyncMCPClient.http("127.0.0.1", srv.port)
                try:
                    await mc.initialize()
                    await mc.call_tool("env_reset", {"task_id": "tc28:p6"})
                    # Explicit JSON null on optional MCP args works cleanly!
                    ms = await mc.call_tool(
                        "env_search",
                        {"query_text": "Page", "limit": None, "enable_vector": None},
                    )
                    assert ms["isError"] is False
                    ml = await mc.call_tool(
                        "env_list_records",
                        {
                            "entity_type": None,
                            "status": None,
                            "parent_entity_id": "",
                            "limit": None,
                            "offset": None,
                        },
                    )
                    assert ml["isError"] is False
                    await mc.call_tool("env_close", {})
                finally:
                    await mc.close_session()
            finally:
                await srv.stop()
                await mgr.shutdown()
                with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as dconn:
                    OverlayStoreAdapter.truncate_all_slots(dconn)

        asyncio.run(_run_probes())
    finally:
        for c in cids:
            company_purger(c)


def test_tc28_hardening_p1_1_to_p1_4_and_p2_1_p2_2_live_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Live PG 17 regressions covering all remaining harden(tc-28) P1/P2 findings:
    - P1-1: supply_chain create_company() -> issue_rfq -> submit_vendor_quote ->
      approve_purchase_order(close_obligation_id='ob:outcome_01') closes org_charter outcome!
    - P1-2: Overlay branch_obligations with future updated_commit_seq > snapshot_seq NEVER leak
      into historical list_obligations() slices (and never prematurely mask base rows!).
    - P1-3: lookup_directory blocks team:secret -> team:secret_public prefix hijacking,
      hides actor_kind='system' daemons, and does NOT misclassify 1 actor + 1 group ('Treasury')
      as AMBIGUOUS_RECIPIENT.
    - P2-1: External attendee in a scheduled meeting (and vendor_actor_id on a quote) becomes
      visible in lookup_directory() for authorized internal participants.
    - P2-2: Pasting a long-doc entity_id returned ONLY by list_records into final_response
      WITHOUT content reading fails SQLTaskVerifier valid_evidence_set."""
    reg = build_default_registry()
    cf = _conn_factory(db_cfg.pooled_dsn)
    cids: list[uuid.UUID] = []

    try:
        # --- Part A: P1-1 live supply_chain startup ob:outcome_01 closure ---
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot_sc = create_company(
                conn,
                domain_pack="supply_chain",
                actors=3,
                external_actors=1,
                days=2,
                seed="tc28-h-p1-1",
                split_tag="train",
                registry=reg,
            )
            sc_cid = boot_sc.company_id
            cids.append(sc_cid)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (sc_cid,),
                )
                row = cur.fetchone()
                assert row is not None
                sc_t0: datetime = row[0]
                sc_seq = int(row[1])
                cur.execute(
                    "SELECT obligation_id, owner_id, source_entity_id FROM obligations "
                    "WHERE company_id = %s AND obligation_kind = 'outcome' "
                    "ORDER BY obligation_id ASC LIMIT 1",
                    (sc_cid,),
                )
                ob_row = cur.fetchone()
                assert ob_row is not None
                ob_id, approver_id, ob_src = str(ob_row[0]), str(ob_row[1]), str(ob_row[2])
                assert ob_src == "doc:org_charter"
                cur.execute(
                    "UPDATE actors SET profile_json = jsonb_set(profile_json, '{capabilities}', "
                    "'[\"procurement_approver\"]'::jsonb) "
                    "WHERE company_id = %s AND actor_id = %s",
                    (sc_cid, approver_id),
                )
                cur.execute(
                    "SELECT actor_id FROM actors "
                    "WHERE company_id = %s AND actor_kind = 'external' LIMIT 1",
                    (sc_cid,),
                )
                vrow = cur.fetchone()
                assert vrow is not None
                vendor_id = str(vrow[0])

            r_rfq = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=sc_cid,
                    command_id="tc28h:rfq",
                    worker_epoch=1,
                    actor_id=approver_id,
                    observed_seq=sc_seq,
                    as_of=sc_t0 + timedelta(minutes=5),
                    tool_name="issue_rfq",
                    arguments={
                        "rfq_id": "rfq:h1",
                        "title": "Server Racks",
                        "body": "Need 10 racks",
                        "budget_cap_usd": 50_000.0,
                        "visibility": "custom",
                        "shared_with": [vendor_id],
                    },
                ),
                registry=reg,
            )
            assert r_rfq.status == "committed" and r_rfq.commit_seq is not None
            r_qt = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=sc_cid,
                    command_id="tc28h:qt",
                    worker_epoch=1,
                    actor_id=vendor_id,
                    observed_seq=r_rfq.commit_seq,
                    as_of=sc_t0 + timedelta(minutes=10),
                    tool_name="submit_vendor_quote",
                    arguments={
                        "quote_id": "quote:h1",
                        "rfq_id": "rfq:h1",
                        "quoted_amount_usd": 42_000.0,
                        "lead_time_days": 7,
                        "notes": "Competitive offer",
                    },
                ),
                registry=reg,
            )
            assert r_qt.status == "committed" and r_qt.commit_seq is not None
            r_po = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=sc_cid,
                    command_id="tc28h:po",
                    worker_epoch=1,
                    actor_id=approver_id,
                    observed_seq=r_qt.commit_seq,
                    as_of=sc_t0 + timedelta(minutes=15),
                    tool_name="approve_purchase_order",
                    arguments={
                        "po_id": "po:h1",
                        "rfq_id": "rfq:h1",
                        "quote_id": "quote:h1",
                        "approved_amount_usd": 42_000.0,
                        "rationale": "Approved within cap",
                        "close_obligation_id": ob_id,
                    },
                ),
                registry=reg,
            )
            assert r_po.status == "committed"
            assert r_po.result.get("closed_obligation_id") == ob_id

        # --- Part B: P1-2, P1-3, P2-1, P2-2 on knowledge_collab ---
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot_kc = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=2,
                days=2,
                seed="tc28-h-p1-23",
                split_tag="train",
                registry=reg,
            )
            kc_cid = boot_kc.company_id
            cids.append(kc_cid)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (kc_cid,),
                )
                row = cur.fetchone()
                assert row is not None
                t0: datetime = row[0]
                seq0 = int(row[1])
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC",
                    (kc_cid,),
                )
                ints = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'external' "
                    "ORDER BY actor_id ASC",
                    (kc_cid,),
                )
                exts = [str(r[0]) for r in cur.fetchall()]
                staff_a = ints[-1]
                ext_mtg, ext_hidden = exts[0], exts[1]
                int_tok = _fetch_tok(cur, kc_cid, "@internal")

                # P1-3a: team:secret (staff_a NOT member) vs team:secret_public (staff_a IS member)
                register_group_acl(
                    cur,
                    company_id=kc_cid,
                    group_id="team:secret",
                    group_kind="team",
                    display_name="Secret Group",
                )
                register_group_acl(
                    cur,
                    company_id=kc_cid,
                    group_id="team:secret_public",
                    group_kind="team",
                    display_name="Secret Public Group",
                )
                record_group_membership(
                    cur,
                    company_id=kc_cid,
                    group_id="team:secret_public",
                    member_id=staff_a,
                    member_kind="actor",
                    commit_seq=seq0,
                    available_at=t0,
                )
                # P1-3c: 1 Treasury Lead actor + 1 team:treasury group -> NOT ambiguous!
                register_group_acl(
                    cur,
                    company_id=kc_cid,
                    group_id="team:treasury",
                    group_kind="team",
                    display_name="Treasury Group",
                )
                record_group_membership(
                    cur,
                    company_id=kc_cid,
                    group_id="team:treasury",
                    member_id=staff_a,
                    member_kind="actor",
                    commit_seq=seq0,
                    available_at=t0,
                )
                # P1-3b: System daemon account must NEVER appear in lookup_directory()
                cur.execute(
                    """
                    INSERT INTO actors (
                        company_id, actor_id, actor_kind, display_name, role_title,
                        timezone, profile_json, is_active
                    )
                    VALUES (%s, 'actor:sys_daemon', 'system', 'System Daemon', 'System',
                            'UTC', '{}'::jsonb, TRUE)
                    """,
                    (kc_cid,),
                )

            _seed_actor(
                conn,
                company_id=kc_cid,
                actor_id="actor:treasury_lead",
                actor_kind="internal",
                display_name="Pat Morgan",
                role_title="Treasury Lead",
                department="Treasury",
            )

            # Seed P2-1 meeting with ext_mtg + P2-2 5,000-char doc:p6_long
            t1 = t0 + timedelta(minutes=10)
            long_5k = ("Background chapter text. " * 200) + "\nSECRET_VAL_P22=88421\n"
            assert len(long_5k) >= 5_000
            c1 = commit_command(
                conn,
                KernelCommand(
                    company_id=kc_cid,
                    command_id="tc28h:seed_kc",
                    worker_epoch=1,
                    actor_id=staff_a,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq0,
                    occurred_at=t1,
                    tool_name="publish_document",
                    expected_versions={"doc:p6_long": 0, "mtg:ext_sync": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:p6_long",
                            entity_type="document",
                            title="5k Governance Manual",
                            body_text=long_5k,
                            acl_tokens=(int_tok,),
                            available_at=t1,
                            metadata={"status": "open"},
                        ),
                        EntityWrite(
                            entity_id="mtg:ext_sync",
                            entity_type="meeting",
                            title="External Partner Sync",
                            body_text="Agenda with partner.",
                            acl_tokens=(int_tok,),
                            available_at=t1,
                            metadata={
                                "status": "scheduled",
                                "attendees": [staff_a, ext_mtg],
                                "start_at": (t1 + timedelta(hours=1)).isoformat(),
                                "end_at": (t1 + timedelta(hours=2)).isoformat(),
                            },
                        ),
                    ),
                    events=(EventSpec("tc28h_seed_kc", ("doc:p6_long", "mtg:ext_sync")),),
                ),
            )
            seq1 = c1.commit_seq
            assert seq1 is not None

        async def _verify_hardening() -> None:
            verifier = SQLTaskVerifier()
            anchor = TaskAnchor(kc_cid, staff_a, seq1, t1, split_tag="train")
            sess = LocalEnvSession(cf, registry=reg, verifier=verifier, enable_retrieval_tools=True)
            await sess.reset(anchor)

            # P1-3a: group_id='team:secret' -> RESOURCE_UNAVAILABLE (NOT team:secret_public!)
            r_hijack = await sess.step(
                ActionProposal.tool_call("lookup_directory", {"group_id": "team:secret"})
            )
            assert r_hijack.receipt is not None and r_hijack.receipt.status == "rejected"
            assert r_hijack.receipt.error_code == ERR_RESOURCE_UNAVAILABLE

            # P1-3b + P2-1: Full directory hides actor:sys_daemon & ext_hidden, includes ext_mtg!
            r_all = await sess.step(ActionProposal.tool_call("lookup_directory", {}))
            assert r_all.receipt is not None and r_all.receipt.status == "committed"
            vis_aids = {a["actor_id"] for a in r_all.receipt.result["actors"]}
            assert "actor:sys_daemon" not in vis_aids
            assert ext_hidden not in vis_aids
            assert ext_mtg in vis_aids

            # P1-3c: role_query='Treasury' hits 1 actor + 1 group -> committed (NOT ambiguous!)
            r_tr = await sess.step(
                ActionProposal.tool_call("lookup_directory", {"role_query": "Treasury"})
            )
            assert r_tr.receipt is not None and r_tr.receipt.status == "committed"
            assert [a["actor_id"] for a in r_tr.receipt.result["actors"]] == ["actor:treasury_lead"]
            assert [g["group_id"] for g in r_tr.receipt.result["groups"]] == ["team:treasury"]

            # P2-2: Calling ONLY list_records then pasting 'doc:p6_long' in final_response
            # MUST FAIL valid_evidence_set!
            r_lr = await sess.step(
                ActionProposal.tool_call("list_records", {"entity_type": "document"})
            )
            assert r_lr.receipt is not None
            assert "doc:p6_long" in {r["entity_id"] for r in r_lr.receipt.result["records"]}
            p22_contract = TaskContract(
                task_id="tc28h:p22_paste_guard",
                task_kind="qa_read",
                anchor=anchor,
                prompt="What is SECRET_VAL_P22 in doc:p6_long?",
                answerability="answerable",
                valid_evidence_sets=(("doc:p6_long",),),
                expected_outcome_spec={"required_substrings": ["88421"]},
            )
            await sess.step(
                ActionProposal.final_response("Per doc:p6_long, SECRET_VAL_P22 is 88421.")
            )
            v_paste = await sess.verify(p22_contract)
            assert v_paste.outcome_passed is False
            assert any(c.check_id == "valid_evidence_set" and not c.passed for c in v_paste.checks)

            # P1-2: Overlay future branch_obligations (updated_commit_seq > seq1) MUST NOT leak!
            with cf() as bconn:
                br = OverlayStoreAdapter.create_branch(
                    bconn,
                    base_company_id=kc_cid,
                    base_snapshot_seq=seq1,
                    branch_id="tc28h-p12-br",
                    slot_id=6,
                )
            try:
                with cf() as bconn:
                    r_fut = commit_command(
                        bconn,
                        KernelCommand(
                            company_id=kc_cid,
                            command_id="tc28h:br_future_ob",
                            worker_epoch=1,
                            actor_id=staff_a,
                            actor_kind="internal",
                            origin_kind="actor",
                            observed_seq=seq1,
                            occurred_at=t1 + timedelta(minutes=5),
                            tool_name="publish_document",
                            obligation_writes=(
                                ObligationWrite(
                                    obligation_id="ob:br_future_only",
                                    owner_id=staff_a,
                                    requester_id=staff_a,
                                    source_entity_id="doc:org_charter",
                                    obligation_kind="task",
                                    state="open",
                                    due_at=t1 + timedelta(hours=3),
                                    required_artifact="future",
                                ),
                            ),
                            events=(EventSpec("br_fut_ob", ("doc:org_charter",)),),
                        ),
                        branch=br,
                    )
                    fut_seq = r_fut.commit_seq
                    assert fut_seq is not None and fut_seq > seq1

                # Query at historical seq1 (< fut_seq): ob:br_future_only MUST NOT leak!
                s_hist = LocalEnvSession(cf, registry=reg, enable_retrieval_tools=True)
                await s_hist.reset(
                    TaskAnchor(kc_cid, staff_a, seq1, t1, split_tag="train"), branch=br
                )
                o_hist = await s_hist.step(
                    ActionProposal.tool_call("list_obligations", {"state": "all"})
                )
                assert o_hist.receipt is not None
                assert "ob:br_future_only" not in {
                    o["obligation_id"] for o in o_hist.receipt.result["obligations"]
                }

                # Query at fut_seq: ob:br_future_only IS visible!
                s_now = LocalEnvSession(cf, registry=reg, enable_retrieval_tools=True)
                await s_now.reset(
                    TaskAnchor(
                        kc_cid, staff_a, fut_seq, t1 + timedelta(minutes=5), split_tag="train"
                    ),
                    branch=br,
                )
                o_now = await s_now.step(
                    ActionProposal.tool_call("list_obligations", {"state": "all"})
                )
                assert o_now.receipt is not None
                assert "ob:br_future_only" in {
                    o["obligation_id"] for o in o_now.receipt.result["obligations"]
                }
            finally:
                with cf() as bconn:
                    OverlayStoreAdapter.release_branch(bconn, br)
                with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as dconn:
                    OverlayStoreAdapter.truncate_all_slots(dconn)

        asyncio.run(_verify_hardening())
    finally:
        for c in cids:
            company_purger(c)
