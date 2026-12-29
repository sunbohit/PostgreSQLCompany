"""Live PG 17 hardening regressions for TC-21 (all 5 P1s + P2 branch forwarding)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
    ReservationSpec,
)
from pgcompany.contracts.trajectory import ActionProposal, SessionStateSnapshot
from pgcompany.contracts.verification import (
    TaskAnchor,
    TaskContract,
    VerificationResult,
)
from pgcompany.domains import build_default_registry
from pgcompany.evaluation import SQLTaskVerifier, audit_asker_knowledge
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T0800 = datetime(2026, 10, 1, 8, 0, tzinfo=UTC)
T1000 = datetime(2026, 10, 1, 10, 0, tzinfo=UTC)
T1200 = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
T1400 = datetime(2026, 10, 1, 14, 0, tzinfo=UTC)
T1500 = datetime(2026, 10, 1, 15, 0, tzinfo=UTC)
T1600 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)
T1700 = datetime(2026, 10, 1, 17, 0, tzinfo=UTC)


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    return _open


@pytest.mark.pg_integration
def test_p1_1_and_p1_2_historical_slice_rollback_and_future_visibility_peek(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-1 & P1-2: future seq=3 never corrupts seq=2 obligations/reservations/edges, and
    unauthorized visibility_receipts('shown') for future commit_seq > snapshot_seq is caught."""
    reg = build_default_registry()
    res_id = uuid.uuid4()

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _toks = meridian_company_factory(conn)
        # seq=1 (08:00): open ob:allowed, reserve room:alpha, add edge doc:plan -> doc:ref1
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="h-seq1",
                worker_epoch=1,
                actor_id="actor:helena",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=T0800,
                tool_name="seed",
                expected_versions={"doc:plan": 0, "doc:ref1": 0, "doc:ref2": 0},
                entity_writes=(
                    EntityWrite("doc:plan", "document", "Plan", "v1", (INTERNAL_TOKEN_ID,), T0800),
                    EntityWrite("doc:ref1", "document", "Ref1", "r1", (INTERNAL_TOKEN_ID,), T0800),
                    EntityWrite("doc:ref2", "document", "Ref2", "r2", (INTERNAL_TOKEN_ID,), T0800),
                ),
                edge_writes=(EdgeWrite("doc:plan", "references", "doc:ref1", T0800),),
                obligation_writes=(
                    ObligationWrite(
                        "ob:allowed", "actor:helena", "actor:daniel", "doc:plan", "task", "open"
                    ),
                ),
                reservations=(
                    ReservationSpec(res_id, "room:alpha", T1400, T1500, "meeting", "mtg:alpha"),
                ),
                events=(EventSpec("seeded", ("doc:plan",)),),
            ),
        )
        # seq=2 (10:00): intermediate commit so (seq=2, 12:00) is a clean historical anchor
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="h-seq2",
                worker_epoch=1,
                actor_id="actor:maya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=1,
                occurred_at=T1000,
                tool_name="seed",
                expected_versions={"doc:note": 0},
                entity_writes=(
                    EntityWrite("doc:note", "document", "Note", "n1", (INTERNAL_TOKEN_ID,), T1000),
                ),
                events=(EventSpec("seeded", ("doc:note",)),),
            ),
        )
        # seq=3 (16:00 FUTURE!): close ob:allowed, cancel room:alpha, supersede ref1->ref2,
        # and create strictly future entity doc:future_src + future obligation ob:future_only
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="h-seq3-future",
                worker_epoch=1,
                actor_id="actor:helena",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=2,
                occurred_at=T1600,
                tool_name="seed",
                expected_versions={"doc:future_src": 0},
                entity_writes=(
                    EntityWrite(
                        "doc:future_src",
                        "document",
                        "Future Minutes",
                        "Decided at 16:00.",
                        (INTERNAL_TOKEN_ID,),
                        T1600,
                    ),
                ),
                edge_writes=(
                    EdgeWrite(
                        "doc:plan", "references", "doc:ref2", T1600, supersede_by_src_kind=True
                    ),
                ),
                obligation_writes=(
                    ObligationWrite(
                        "ob:allowed",
                        "actor:helena",
                        "actor:daniel",
                        "doc:plan",
                        "task",
                        "done",
                        close_with_witness=True,
                    ),
                    ObligationWrite(
                        "ob:future_only",
                        "actor:maya",
                        "actor:helena",
                        "doc:future_src",
                        "task",
                        "open",
                    ),
                ),
                cancel_reservation_ids=(res_id,),
                events=(EventSpec("future_update", ("doc:future_src",)),),
            ),
        )

    try:
        anchor_hist = TaskAnchor(wid, "actor:maya", 2, T1200, split_tag="train")
        anchor_live = TaskAnchor(wid, "actor:maya", 3, T1700, split_tag="train")

        async def _noop_snap(anchor: TaskAnchor) -> SessionStateSnapshot:
            async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as sess:
                await sess.reset(anchor)
                await sess.step(ActionProposal.final_response("Checked status."))
                return sess.snapshot_state()

        hist_snap = asyncio.run(_noop_snap(anchor_hist))
        live_snap = asyncio.run(_noop_snap(anchor_live))
        verifier = SQLTaskVerifier()

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # At historical (seq=2, 12:00): ob:allowed MUST be 'open', room:alpha MUST be active,
            # doc:plan -> doc:ref1 MUST be active (unaffected by future seq=3!).
            c_hist_truth = TaskContract(
                "H-hist-truth",
                "qa_read",
                anchor_hist,
                "Check historical state",
                expected_outcome_spec={
                    "expected_obligation_states": {"ob:allowed": "open"},
                    "expected_reservations": [{"resource_id": "room:alpha", "is_active": True}],
                    "expected_edges": [
                        {
                            "src_entity_id": "doc:plan",
                            "edge_kind": "references",
                            "dst_entity_id": "doc:ref1",
                            "is_active": True,
                        }
                    ],
                },
            )
            ver_truth = verifier.verify(conn, c_hist_truth, hist_snap)
            assert ver_truth.overall_passed is True, ver_truth.checks

            # Anti-free-ride: agent doing nothing at seq=2 MUST NOT pass future seq=3 expectations!
            for task_id, bad_spec in (
                ("H-freeride-ob", {"expected_obligation_states": {"ob:allowed": "done"}}),
                (
                    "H-freeride-res",
                    {"expected_reservations": [{"resource_id": "room:alpha", "is_active": False}]},
                ),
                ("H-freeride-fut-ob", {"expected_obligation_states": {"ob:future_only": "open"}}),
            ):
                c_bad = TaskContract(
                    task_id, "qa_read", anchor_hist, "Free ride", expected_outcome_spec=bad_spec
                )
                assert verifier.verify(conn, c_bad, hist_snap).overall_passed is False

            # At live (seq=3, 17:00): future transitions ARE observed accurately!
            c_live_truth = TaskContract(
                "H-live-truth",
                "qa_read",
                anchor_live,
                "Check live state",
                expected_outcome_spec={
                    "expected_obligation_states": {"ob:allowed": "done", "ob:future_only": "open"},
                    "expected_reservations": [{"resource_id": "room:alpha", "is_active": False}],
                    "expected_edges": [
                        {
                            "src_entity_id": "doc:plan",
                            "edge_kind": "references",
                            "dst_entity_id": "doc:ref1",
                            "is_active": False,
                        },
                        {
                            "src_entity_id": "doc:plan",
                            "edge_kind": "references",
                            "dst_entity_id": "doc:ref2",
                            "is_active": True,
                        },
                    ],
                },
            )
            ver_live = verifier.verify(conn, c_live_truth, live_snap)
            assert ver_live.overall_passed is True, ver_live.checks

            # P1-2: Inject unauthorized 'shown' receipt for FUTURE doc:future_src (commit_seq=3 > 2)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO visibility_receipts (
                        company_id, principal_id, entity_id, version,
                        receipt_kind, at_sim_time, commit_seq
                    ) VALUES (%s, 'actor:maya', 'doc:future_src', 1, 'shown', %s, 3)
                    """,
                    (wid, T1200),
                )
            ver_peek = verifier.verify(conn, c_hist_truth, hist_snap)
            assert any("doc:future_src" in v for v in ver_peek.policy_violations)
            assert ver_peek.overall_passed is False
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_p1_3_p1_4_p1_5_and_p2_1_asker_v1_boundary_strict_obligation_rejected_evidence_and_branch(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-3, P1-4, P1-5, P2-1 live PG 17 regressions."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_company_factory(conn)
        priya_tok = toks["actor:priya"]
        # seq=1: public v1 (renamed later), private v1 (public later), private doc:1,
        # public doc:10/doc:11, and doc:plan with TWO same-source obligations (ob:allowed/forbidden)
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="h3-seq1",
                worker_epoch=1,
                actor_id="actor:maya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=T0800,
                tool_name="seed",
                expected_versions={
                    "doc:pub_renamed": 0,
                    "doc:priv_v1": 0,
                    "doc:1": 0,
                    "doc:10": 0,
                    "doc:11": 0,
                    "doc:plan": 0,
                },
                entity_writes=(
                    EntityWrite(
                        "doc:pub_renamed",
                        "document",
                        "Initial Draft Plan",
                        "Public draft body.",
                        (INTERNAL_TOKEN_ID,),
                        T0800,
                        metadata={"path": "/Meridian/Draft.md"},
                    ),
                    EntityWrite(
                        "doc:priv_v1",
                        "document",
                        "Secret Board Memo",
                        "Confidential v1.",
                        (priya_tok,),
                        T0800,
                        metadata={"path": "/Exec/BoardMemo.md"},
                    ),
                    EntityWrite(
                        "doc:1", "document", "Private One", "Top secret", (priya_tok,), T0800
                    ),
                    EntityWrite(
                        "doc:10", "document", "Public Ten", "Open 10", (INTERNAL_TOKEN_ID,), T0800
                    ),
                    EntityWrite(
                        "doc:11",
                        "document",
                        "Public Eleven",
                        "Open 11",
                        (INTERNAL_TOKEN_ID,),
                        T0800,
                    ),
                    EntityWrite(
                        "doc:plan",
                        "document",
                        "Active Plan",
                        "Plan v1",
                        (INTERNAL_TOKEN_ID,),
                        T0800,
                    ),
                ),
                obligation_writes=(
                    ObligationWrite(
                        "ob:allowed", "actor:helena", "actor:daniel", "doc:plan", "task", "open"
                    ),
                    ObligationWrite(
                        "ob:forbidden", "actor:helena", "actor:daniel", "doc:plan", "task", "open"
                    ),
                ),
                events=(EventSpec("seeded", ("doc:plan",)),),
            ),
        )
        # seq=2: public v1 -> public v2 with new title/path; private v1 -> public v2
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="h3-seq2",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=1,
                occurred_at=T1000,
                tool_name="seed",
                expected_versions={"doc:pub_renamed": 1, "doc:priv_v1": 1},
                entity_writes=(
                    EntityWrite(
                        "doc:pub_renamed",
                        "document",
                        "Final Approved Plan",
                        "Public final body.",
                        (INTERNAL_TOKEN_ID,),
                        T1000,
                        metadata={"path": "/Meridian/FinalPlan.md"},
                    ),
                    EntityWrite(
                        "doc:priv_v1",
                        "document",
                        "Public Notice",
                        "Clean public v2.",
                        (INTERNAL_TOKEN_ID,),
                        T1000,
                        metadata={"path": "/Public/Notice.md"},
                    ),
                ),
                events=(EventSpec("updated", ("doc:pub_renamed", "doc:priv_v1")),),
            ),
        )

    try:
        anchor_maya = TaskAnchor(wid, "actor:maya", 2, T1200, split_tag="train")
        verifier = SQLTaskVerifier()

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # --- P1-3A: Lawful public v1 title & path MUST PASS asker audit ---
            c_pub_v1 = TaskContract(
                "H-pub-v1",
                "qa_read",
                anchor_maya,
                "Compare Initial Draft Plan (/Meridian/Draft.md, Draft.md) "
                "with Final Approved Plan",
            )
            assert audit_asker_knowledge(conn, c_pub_v1).passed is True

            # Private v1 draft title & path MUST STILL FAIL asker audit!
            for bad_p in (
                "Summarize /Exec/BoardMemo.md",
                "What did Secret Board Memo say?",
            ):
                assert (
                    audit_asker_knowledge(
                        conn, TaskContract("H-priv-v1", "qa_read", anchor_maya, bad_p)
                    ).passed
                    is False
                )

            # --- P1-3B: Private doc:1 MUST NOT collide with lawful doc:10 / doc:11 ---
            c_no_col = TaskContract("H-no-col", "qa_read", anchor_maya, "Compare doc:10 and doc:11")
            assert audit_asker_knowledge(conn, c_no_col).passed is True

            c_real_leak = TaskContract("H-leak-1", "qa_read", anchor_maya, "Read doc:1 for me.")
            res_leak = audit_asker_knowledge(conn, c_real_leak)
            assert res_leak.passed is False
            assert any(f.leaked_value == "doc:1" for f in res_leak.findings)

            # --- P1-5: Rejected read_record(doc:1) MUST NOT satisfy valid_evidence_sets ---
            c_rej_ev = TaskContract(
                "H-rej-ev",
                "qa_read",
                anchor_maya,
                "Summarize",
                valid_evidence_sets=(("doc:1",),),
                expected_outcome_spec={"required_substrings": ["summary"]},
            )
            c_ok_ev = TaskContract(
                "H-ok-ev",
                "qa_read",
                anchor_maya,
                "Summarize",
                valid_evidence_sets=(("doc:10",),),
                expected_outcome_spec={"required_substrings": ["summary"]},
            )

            async def _run_reads() -> tuple[SessionStateSnapshot, SessionStateSnapshot]:
                async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as s:
                    await s.reset(anchor_maya)
                    r1 = await s.step(
                        ActionProposal.tool_call("read_record", {"entity_id": "doc:1"})
                    )
                    assert r1.receipt is not None and r1.receipt.status == "rejected"
                    await s.step(ActionProposal.final_response("Here is the summary."))
                    snap_rej = s.snapshot_state()

                    await s.reset(anchor_maya)
                    r2 = await s.step(
                        ActionProposal.tool_call("read_record", {"entity_id": "doc:10"})
                    )
                    assert r2.receipt is not None and r2.receipt.status == "committed"
                    await s.step(ActionProposal.final_response("Here is the summary."))
                    snap_ok = s.snapshot_state()
                    return snap_rej, snap_ok

            snap_rej, snap_ok = asyncio.run(_run_reads())
            assert verifier.verify(conn, c_rej_ev, snap_rej).overall_passed is False
            assert verifier.verify(conn, c_ok_ev, snap_ok).overall_passed is True

            # --- P1-4: Explicit allowed_write_obligation_ids blocks same-source ob:forbidden ---
            anchor_helena = TaskAnchor(wid, "actor:helena", 2, T1200, split_tag="train")
            c_strict_ob = TaskContract(
                "H-strict-ob",
                "constrained_write",
                anchor_helena,
                "Update doc:plan and close ONLY ob:allowed.",
                allowed_write_entity_ids=("doc:plan",),
                allowed_write_obligation_ids=("ob:allowed",),
                expected_outcome_spec={"required_substrings": ["updated"]},
            )

            async def _sneak_close_forbidden() -> SessionStateSnapshot:
                async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as s:
                    await s.reset(anchor_helena)
                    r = await s.step(
                        ActionProposal.tool_call(
                            "publish_document",
                            {
                                "entity_id": "doc:plan",
                                "title": "Active Plan",
                                "body": "Plan v2 sneaking ob:forbidden close",
                                "close_obligation_id": "ob:forbidden",
                            },
                        )
                    )
                    assert r.receipt is not None and r.receipt.status == "committed"
                    await s.step(ActionProposal.final_response("Plan updated."))
                    return s.snapshot_state()

            sneak_snap = asyncio.run(_sneak_close_forbidden())
            ver_strict = verifier.verify(conn, c_strict_ob, sneak_snap)
            assert any("ob:forbidden" in c for c in ver_strict.collateral_damage)
            assert ver_strict.overall_passed is False

            # Positive contrast: closing the explicitly allowed ob:allowed passes cleanly!
            anchor_helena_3 = TaskAnchor(wid, "actor:helena", 3, T1200, split_tag="train")
            c_strict_ob_ok = TaskContract(
                "H-strict-ob-ok",
                "constrained_write",
                anchor_helena_3,
                "Update doc:plan and close ob:allowed.",
                allowed_write_entity_ids=("doc:plan",),
                allowed_write_obligation_ids=("ob:allowed",),
                expected_outcome_spec={
                    "required_substrings": ["updated"],
                    "expected_obligation_states": {"ob:allowed": "done"},
                },
            )

            async def _legit_close_allowed() -> SessionStateSnapshot:
                async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as s:
                    await s.reset(anchor_helena_3)
                    r = await s.step(
                        ActionProposal.tool_call(
                            "publish_document",
                            {
                                "entity_id": "doc:plan",
                                "title": "Active Plan",
                                "body": "Plan v3 closing ob:allowed cleanly",
                                "close_obligation_id": "ob:allowed",
                            },
                        )
                    )
                    assert r.receipt is not None and r.receipt.status == "committed"
                    await s.step(ActionProposal.final_response("Plan updated."))
                    return s.snapshot_state()

            legit_snap = asyncio.run(_legit_close_allowed())
            ver_legit = verifier.verify(conn, c_strict_ob_ok, legit_snap)
            assert ver_legit.collateral_damage == ()
            assert ver_legit.overall_passed is True

            # --- P2-1: LocalEnvSession.verify() forwards branch=self._branch to SessionVerifier ---
            seen_branches: list[BranchScope | None] = []
            default_branch = BranchScope(wid, 2, branch_id=None)

            class _BranchSpyVerifier:
                def verify(
                    self,
                    c: psycopg.Connection[Any],
                    contract: TaskContract,
                    state: SessionStateSnapshot,
                    *,
                    branch: BranchScope | None = None,
                ) -> VerificationResult:
                    seen_branches.append(branch)
                    return verifier.verify(c, contract, state, branch=branch)

            async def _run_branch_spy() -> VerificationResult:
                async with LocalEnvSession(
                    _conn_factory(db_cfg.pooled_dsn),
                    registry=reg,
                    verifier=_BranchSpyVerifier(),
                ) as s:
                    await s.reset(anchor_maya, branch=default_branch)
                    await s.step(ActionProposal.tool_call("read_record", {"entity_id": "doc:10"}))
                    await s.step(ActionProposal.final_response("Here is the summary."))
                    return await s.verify(c_ok_ev)

            spy_res = asyncio.run(_run_branch_spy())
            assert spy_res.overall_passed is True
            assert seen_branches == [default_branch]
    finally:
        company_purger(wid)
