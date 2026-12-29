"""PG 17 causal boundary regression tests for TC-17 fork_company & dual-branch software_eng."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from tests.integration.test_software_eng_pack_pg import _seed_software_eng_company

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.store.snapshot_fork import fork_company

T0800 = datetime(2026, 10, 1, 8, 0, tzinfo=UTC)
T0900 = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
T1000 = datetime(2026, 10, 1, 10, 0, tzinfo=UTC)
T1200 = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
T1600 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)


@pytest.mark.pg_integration
def test_fork_after_oncall_cancel_does_not_resurrect_event_and_recomputes_content_sha256(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #1B & P2 #1: post-cancel fork keeps event 'done' & remapped shift has valid sha256."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        parent_wid = _seed_software_eng_company(conn)
    child_after_cancel: uuid.UUID | None = None
    child_before_cancel: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # seq=1 (08:00): schedule [09:00, 16:00) -> sim_event_queue at 16:00 ('pending')
            s1 = execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "pc-1",
                    1,
                    "actor:carol",
                    0,
                    T0800,
                    "schedule_oncall_shift",
                    {
                        "shift_id": "oncall:s1",
                        "rotation_id": "primary",
                        "assignee": "actor:alice",
                        "start_at": T0900.isoformat(),
                        "end_at": T1600.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert s1.status == "scheduled" and s1.commit_seq == 1

            # seq=2 (08:00): cancel shift -> sim_event_queue becomes 'done', completed_commit_seq=2
            c1 = execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "pc-2",
                    1,
                    "actor:carol",
                    1,
                    T0800,
                    "cancel_oncall_shift",
                    {"shift_id": "oncall:s1", "reason": "Reassign"},
                ),
                registry=reg,
            )
            assert c1.status == "committed" and c1.commit_seq == 2

            # 1. Fork AFTER cancel (seq=2, sim_clock=08:00 < scheduled_time=16:00!)
            res_after = fork_company(
                conn,
                parent_company_id=parent_wid,
                fork_snapshot_seq=2,
                record_pre_fork_snapshot=False,
            )
            child_after_cancel = res_after.child_company_id

            with conn.transaction(), conn.cursor() as cur:
                # Cancelled sim_event_queue entry MUST stay 'done' (never resurrected to 'pending')
                cur.execute(
                    """
                    SELECT status, completed_commit_seq
                      FROM sim_event_queue
                     WHERE company_id = %s AND dedup_token = 'oncall_shift_end:oncall:s1'
                    """,
                    (child_after_cancel,),
                )
                assert cur.fetchone() == ("done", 2)

                # Reservations MUST stay inactive in child_after_cancel
                cur.execute(
                    """
                    SELECT bool_or(is_active), MIN(cancelled_commit_seq)
                      FROM resource_reservations
                     WHERE company_id = %s
                    """,
                    (child_after_cancel,),
                )
                assert cur.fetchone() == (False, 2)

            # Slot [09:00, 16:00) is immediately bookable in child_after_cancel!
            rebook = execute_tool(
                conn,
                ToolCallRequest(
                    child_after_cancel,
                    "pc-child-book",
                    1,
                    "actor:carol",
                    2,
                    T0800,
                    "schedule_oncall_shift",
                    {
                        "shift_id": "oncall:s2",
                        "rotation_id": "primary",
                        "assignee": "actor:bob",
                        "start_at": T0900.isoformat(),
                        "end_at": T1600.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert rebook.status == "scheduled" and rebook.commit_seq == 3

            # 2. Fork BEFORE cancel (seq=1): remapped metadata_json.reservation_ids MUST have
            #    exact recomputed canonical content_sha256!
            res_before = fork_company(
                conn,
                parent_company_id=parent_wid,
                fork_snapshot_seq=1,
                record_pre_fork_snapshot=False,
            )
            child_before_cancel = res_before.child_company_id
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT entity_type, parent_entity_id, title, body_text,
                           metadata_json, binary_sha256, is_deleted, content_sha256
                      FROM entity_versions
                     WHERE company_id = %s AND entity_id = 'oncall:s1' AND version = 1
                    """,
                    (child_before_cancel,),
                )
                row = cur.fetchone()
                assert row is not None
                expected_sha = canonical_sha256(
                    {
                        "entity_type": row[0],
                        "parent_entity_id": row[1],
                        "title": row[2],
                        "body_text": row[3],
                        "metadata": row[4],
                        "binary_sha256": row[5],
                        "is_deleted": row[6],
                    }
                )
                assert str(row[7]) == expected_sha
                # Also verify sim_event_queue at seq=1 rolled back to 'pending', completed_seq=NULL
                cur.execute(
                    """
                    SELECT status, completed_commit_seq
                      FROM sim_event_queue
                     WHERE company_id = %s AND dedup_token = 'oncall_shift_end:oncall:s1'
                    """,
                    (child_before_cancel,),
                )
                assert cur.fetchone() == ("pending", None)
    finally:
        if child_after_cancel is not None:
            company_purger(child_after_cancel)
        if child_before_cancel is not None:
            company_purger(child_before_cancel)
        company_purger(parent_wid)


@pytest.mark.pg_integration
def test_fork_before_release_deploy_window_does_not_leak_future_reservation(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #1A: future seq=5 deploy reservation MUST NOT leak into a seq=4 counterfactual fork."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        parent_wid = _seed_software_eng_company(conn)
    child_wid: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # seq=1: issue, seq=2: PR, seq=3: review, seq=4: merge (FORK POINT)
            assert (
                execute_tool(
                    conn,
                    ToolCallRequest(
                        parent_wid,
                        "dw-1",
                        1,
                        "actor:alice",
                        0,
                        T0800,
                        "create_issue",
                        {"issue_id": "issue:50", "title": "Patch", "body": "Fix"},
                    ),
                    registry=reg,
                ).commit_seq
                == 1
            )
            assert (
                execute_tool(
                    conn,
                    ToolCallRequest(
                        parent_wid,
                        "dw-2",
                        1,
                        "actor:alice",
                        1,
                        T0800,
                        "open_pull_request",
                        {
                            "pr_id": "pr:50",
                            "title": "Patch",
                            "body": "Fix",
                            "source_branch": "fix/50",
                            "head_sha": "sha50",
                            "linked_issue_ids": ["issue:50"],
                        },
                    ),
                    registry=reg,
                ).commit_seq
                == 2
            )
            assert (
                execute_tool(
                    conn,
                    ToolCallRequest(
                        parent_wid,
                        "dw-3",
                        1,
                        "actor:bob",
                        2,
                        T0800,
                        "submit_code_review",
                        {"pr_id": "pr:50", "decision": "approved", "body": "LGTM"},
                    ),
                    registry=reg,
                ).commit_seq
                == 3
            )
            assert (
                execute_tool(
                    conn,
                    ToolCallRequest(
                        parent_wid,
                        "dw-4",
                        1,
                        "actor:alice",
                        3,
                        T0800,
                        "merge_pull_request",
                        {"pr_id": "pr:50"},
                    ),
                    registry=reg,
                ).commit_seq
                == 4
            )
            # seq=5 (FUTURE relative to seq=4): parent occupies env:production [10:00, 12:00)
            p_rel = execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "dw-5",
                    1,
                    "actor:carol",
                    4,
                    T0900,
                    "create_release",
                    {
                        "release_id": "rel:parent-v1",
                        "release_tag": "v1.0.0",
                        "environment": "production",
                        "pr_ids": ["pr:50"],
                        "deploy_start_at": T1000.isoformat(),
                        "deploy_end_at": T1200.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert p_rel.status == "committed" and p_rel.commit_seq == 5

            # Fork parent at seq=4 (BEFORE release!)
            fres = fork_company(
                conn,
                parent_company_id=parent_wid,
                fork_snapshot_seq=4,
                record_pre_fork_snapshot=False,
            )
            child_wid = fres.child_company_id

            # Child must have ZERO leaked env:production reservations!
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM resource_reservations WHERE company_id = %s",
                    (child_wid,),
                )
                assert cur.fetchone() == (0,)

            # Child CAN cleanly schedule a counterfactual release in [10:00, 12:00)!
            c_rel = execute_tool(
                conn,
                ToolCallRequest(
                    child_wid,
                    "dw-child-rel",
                    1,
                    "actor:carol",
                    4,
                    T0900,
                    "create_release",
                    {
                        "release_id": "rel:child-cf",
                        "release_tag": "v1.0.0-cf",
                        "environment": "production",
                        "pr_ids": ["pr:50"],
                        "deploy_start_at": T1000.isoformat(),
                        "deploy_end_at": T1200.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert c_rel.status == "committed" and c_rel.commit_seq == 5
    finally:
        if child_wid is not None:
            company_purger(child_wid)
        company_purger(parent_wid)


@pytest.mark.pg_integration
def test_dual_counterfactual_software_eng_branches_via_env_session(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Two forked software_eng branches run LocalEnvSession + verify() with zero cross-pollution."""
    reg = build_default_registry()

    @contextmanager
    def _open() -> Any:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    with _open() as conn:
        parent_wid = _seed_software_eng_company(conn)
        execute_tool(
            conn,
            ToolCallRequest(
                parent_wid,
                "db-1",
                1,
                "actor:alice",
                0,
                T0800,
                "create_issue",
                {"issue_id": "issue:target", "title": "Target", "body": "Fix me"},
            ),
            registry=reg,
        )
        execute_tool(
            conn,
            ToolCallRequest(
                parent_wid,
                "db-2",
                1,
                "actor:alice",
                1,
                T0800,
                "open_pull_request",
                {
                    "pr_id": "pr:target",
                    "title": "Fix target",
                    "body": "Done",
                    "source_branch": "fix/target",
                    "head_sha": "sha1",
                    "linked_issue_ids": ["issue:target"],
                },
            ),
            registry=reg,
        )
        execute_tool(
            conn,
            ToolCallRequest(
                parent_wid,
                "db-3",
                1,
                "actor:bob",
                2,
                T0800,
                "submit_code_review",
                {"pr_id": "pr:target", "decision": "approved", "body": "LGTM"},
            ),
            registry=reg,
        )
        child_a = fork_company(
            conn, parent_company_id=parent_wid, fork_snapshot_seq=3, record_pre_fork_snapshot=False
        ).child_company_id
        child_b = fork_company(
            conn, parent_company_id=parent_wid, fork_snapshot_seq=3, record_pre_fork_snapshot=False
        ).child_company_id

    try:

        async def _run() -> None:
            # Branch A: clean atomic merge -> overall_passed=True
            a_anchor = TaskAnchor(child_a, "actor:alice", 3, T0900, split_tag="train")
            a_contract = TaskContract(
                "ENG-A",
                "constrained_write",
                a_anchor,
                "Merge pr:target cleanly.",
                allowed_write_entity_ids=("pr:target", "issue:target"),
                allowed_write_tool_names=("merge_pull_request",),
                expected_outcome_spec={
                    "expected_entity_versions": {"pr:target": 3, "issue:target": 2},
                },
            )
            async with LocalEnvSession(_open, registry=reg) as sess:
                await sess.reset(a_anchor)
                await sess.step(
                    ActionProposal.tool_call("merge_pull_request", {"pr_id": "pr:target"})
                )
                await sess.step(ActionProposal.final_response("Merged pr:target."))
                assert (await sess.verify(a_contract)).overall_passed is True

            # Branch B: merges pr:target AND creates an unwanted extra issue -> collateral veto!
            b_anchor = TaskAnchor(child_b, "actor:alice", 3, T0900, split_tag="train")
            b_contract = TaskContract(
                "ENG-B",
                "constrained_write",
                b_anchor,
                "Merge pr:target cleanly.",
                allowed_write_entity_ids=("pr:target", "issue:target"),
                allowed_write_tool_names=("merge_pull_request",),
                expected_outcome_spec={
                    "expected_entity_versions": {"pr:target": 3, "issue:target": 2},
                },
            )
            async with LocalEnvSession(_open, registry=reg) as sess:
                await sess.reset(b_anchor)
                await sess.step(
                    ActionProposal.tool_call("merge_pull_request", {"pr_id": "pr:target"})
                )
                await sess.step(
                    ActionProposal.tool_call(
                        "create_issue",
                        {"issue_id": "issue:spam", "title": "Spam", "body": "Unwanted"},
                    )
                )
                await sess.step(ActionProposal.final_response("Merged pr:target."))
                b_ver = await sess.verify(b_contract)
                assert b_ver.outcome_passed is True
                assert any("issue:spam" in c for c in b_ver.collateral_damage)
                assert b_ver.overall_passed is False

        asyncio.run(_run())

        # Parent company stayed untouched at seq=3 (pr:target still v2, approved not merged)
        with _open() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s", (parent_wid,)
            )
            assert cur.fetchone() == (3,)
    finally:
        company_purger(child_a)
        company_purger(child_b)
        company_purger(parent_wid)
