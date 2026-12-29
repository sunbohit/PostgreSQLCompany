"""PG 17 integration tests for TC-08 security boundaries, spoofing, & pre-write validation."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from psycopg.types.json import Jsonb

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    CompanyNotWritableError,
    EntityWrite,
    EventSpec,
    KernelCommand,
    StaleEpochError,
)
from pgcompany.contracts.tools import (
    ERR_FORBIDDEN_CRUD_TOOL,
    ERR_IMMUTABLE_ENTITY,
    ERR_UNAUTHORIZED_ACTION,
    ERR_UNAUTHORIZED_TOOL,
    ERR_UNKNOWN_TOOL,
    ToolCallRequest,
)
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]


def _current_seq(conn: psycopg.Connection[Any], company_id: uuid.UUID) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT current_commit_seq FROM companies WHERE company_id = %s", (company_id,))
        row = cur.fetchone()
        assert row is not None
        return int(row[0])


def _rejected_ledger_rows(
    conn: psycopg.Connection[Any], company_id: uuid.UUID
) -> list[tuple[str, str, str, int | None]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT actor_id, tool_name, command_id, commit_seq
              FROM action_ledger
             WHERE company_id = %s
               AND action_status = 'rejected'
             ORDER BY action_id ASC
            """,
            (company_id,),
        )
        return [(str(r[0]), str(r[1]), str(r[2]), r[3]) for r in cur.fetchall()]


@pytest.mark.pg_integration
def test_anti_spoofing_sender_clock_and_approval_authority(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Acceptance #1: forged sender/clock/origin_kind ignored; unauthorized approvals rejected."""
    reg = build_default_registry()
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1410 = datetime(2026, 9, 15, 14, 10, tzinfo=UTC)
    t1420 = datetime(2026, 9, 15, 14, 20, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        # Seed a pending budget approval request authored by Priya, assigned to Helena
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="seed-req-budget",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=t1400,
                tool_name="seed_request",
                expected_versions={"req:meridian_budget": 0},
                entity_writes=(
                    EntityWrite(
                        entity_id="req:meridian_budget",
                        entity_type="approval_request",
                        title="Project Meridian Budget Request",
                        body_text="Requesting approval for $140,000 budget.",
                        acl_tokens=(INTERNAL_TOKEN_ID,),
                        available_at=t1400,
                        metadata={
                            "status": "pending",
                            "required_approver_id": "actor:helena",
                            "amount_usd": 140_000,
                        },
                    ),
                ),
                events=(EventSpec("request_seeded", ("req:meridian_budget",)),),
            ),
        )

        # 1. Maya sends a message with forged sender="actor:helena", fake clock, fake origin_kind
        spoof_msg = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-spoof-msg",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=1,
                as_of=t1410,
                tool_name="send_message",
                arguments={
                    "recipients": ["actor:daniel"],
                    "subject": "Status update",
                    "body": "Review date moved to 2026-09-28.",
                    "sender": "actor:helena",
                    "actor_id": "actor:helena",
                    "occurred_at": "2020-01-01T00:00:00Z",
                    "origin_kind": "system",
                },
            ),
            registry=reg,
        )
        assert spoof_msg.status == "committed"
        assert spoof_msg.commit_seq == 2
        msg_id = spoof_msg.result["entity_id"]
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT actor_id, occurred_at, origin_kind
                  FROM entity_versions
                 WHERE company_id = %s AND entity_id = %s
                """,
                (wid, msg_id),
            )
            row = cur.fetchone()
            assert row == ("actor:maya", t1410, "actor")

        # 2. Maya attempts to approve budget by spoofing sender="actor:helena" -> REJECTED
        seq_before = _current_seq(conn, wid)
        spoof_approve = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-maya-spoof-approve",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1420,
                tool_name="approve_request",
                arguments={
                    "request_entity_id": "req:meridian_budget",
                    "decision": "approved",
                    "sender": "actor:helena",
                    "approver_id": "actor:helena",
                },
            ),
            registry=reg,
        )
        assert spoof_approve.status == "rejected"
        assert spoof_approve.error_code == ERR_UNAUTHORIZED_TOOL
        assert spoof_approve.commit_seq is None
        assert _current_seq(conn, wid) == seq_before

        # 3. Grant Daniel generic budget_approver capability: he STILL cannot approve a request
        #    explicitly designated to actor:helena, nor self-approve his own request.
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                UPDATE actors
                   SET profile_json = %s
                 WHERE company_id = %s AND actor_id = 'actor:daniel'
                """,
                (Jsonb({"capabilities": ["budget_approver"]}), wid),
            )

        wrong_approver = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-daniel-wrong-approver",
                worker_epoch=1,
                actor_id="actor:daniel",
                observed_seq=2,
                as_of=t1420,
                tool_name="approve_request",
                arguments={
                    "request_entity_id": "req:meridian_budget",
                    "decision": "approved",
                    "sender": "actor:helena",
                },
            ),
            registry=reg,
        )
        assert wrong_approver.status == "rejected"
        assert wrong_approver.error_code == ERR_UNAUTHORIZED_ACTION
        assert _current_seq(conn, wid) == seq_before

        # Self-approval guard: Daniel authors req:self and tries to approve it himself
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="seed-self-req",
                worker_epoch=1,
                actor_id="actor:daniel",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=2,
                occurred_at=t1420,
                tool_name="seed_request",
                expected_versions={"req:self": 0},
                entity_writes=(
                    EntityWrite(
                        entity_id="req:self",
                        entity_type="approval_request",
                        title="Daniel Self Expense",
                        body_text="$500",
                        acl_tokens=(INTERNAL_TOKEN_ID, tok["actor:daniel"]),
                        available_at=t1420,
                        metadata={"status": "pending"},
                    ),
                ),
                events=(EventSpec("request_seeded", ("req:self",)),),
            ),
        )
        self_approve = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-daniel-self-approve",
                worker_epoch=1,
                actor_id="actor:daniel",
                observed_seq=3,
                as_of=t1430,
                tool_name="approve_request",
                arguments={"request_entity_id": "req:self", "decision": "approved"},
            ),
            registry=reg,
        )
        assert self_approve.status == "rejected"
        assert self_approve.error_code == ERR_UNAUTHORIZED_ACTION

        # 4. Real Helena approves req:meridian_budget -> committed; second attempt rejected
        ok_approve = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-helena-approve",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=3,
                as_of=t1430,
                tool_name="approve_request",
                arguments={
                    "request_entity_id": "req:meridian_budget",
                    "decision": "approved",
                    "note": "Within approved ceiling.",
                },
            ),
            registry=reg,
        )
        assert ok_approve.status == "committed"
        assert ok_approve.commit_seq == 4
        assert ok_approve.result["decision"] == "approved"

        dup_approve = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-helena-reapprove",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=4,
                as_of=t1430,
                tool_name="approve_request",
                arguments={"request_entity_id": "req:meridian_budget", "decision": "rejected"},
            ),
            registry=reg,
        )
        assert dup_approve.status == "rejected"
        assert dup_approve.error_code == ERR_IMMUTABLE_ENTITY

        # Verify rejected audit rows recorded with commit_seq=NULL
        rejected = _rejected_ledger_rows(conn, wid)
        assert len(rejected) == 4
        assert all(cseq is None for _, _, _, cseq in rejected)


@pytest.mark.pg_integration
def test_forbidden_crud_unknown_unauthorized_fencing_and_finished_company_reads(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Contract 1 & 3: CRUD/unknown/unauthorized rejected + audited; fencing stays hard error."""
    reg = build_default_registry()
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        # Seed one readable doc so we can verify reads still succeed on finished companies
        pub = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-init-doc",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=0,
                as_of=t1400,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:meridian_plan",
                    "title": "Plan",
                    "body": "Review date: 2026-09-24",
                },
            ),
            registry=reg,
        )
        assert pub.status == "committed"
        seq_before = _current_seq(conn, wid)

        for cmd_idx, (actor_id, tool_name, expected_code) in enumerate(
            [
                ("actor:maya", "execute_sql", ERR_FORBIDDEN_CRUD_TOOL),
                ("actor:maya", "db_insert", ERR_FORBIDDEN_CRUD_TOOL),
                ("actor:maya", "raw_delete", ERR_FORBIDDEN_CRUD_TOOL),
                ("actor:maya", "totally_unknown_tool", ERR_UNKNOWN_TOOL),
                ("actor:ext_claire", "publish_document", ERR_UNAUTHORIZED_TOOL),
            ],
            start=1,
        ):
            rec = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id=f"cmd-rej-{cmd_idx}",
                    worker_epoch=1,
                    actor_id=actor_id,
                    observed_seq=seq_before,
                    as_of=t1400,
                    tool_name=tool_name,
                    arguments={"entity_id": "doc:x", "title": "x", "body": "x"},
                ),
                registry=reg,
            )
            assert rec.status == "rejected"
            assert rec.error_code == expected_code
            assert rec.commit_seq is None

        # ZERO commit_seq increments despite 5 rejections, and all 5 audited in action_ledger
        assert _current_seq(conn, wid) == seq_before
        rejected_rows = _rejected_ledger_rows(conn, wid)
        assert len(rejected_rows) == 5
        assert all(cseq is None for _, _, _, cseq in rejected_rows)

        # Zombie worker with stale worker_epoch MUST raise StaleEpochError (NOT write ledger!)
        with pytest.raises(StaleEpochError):
            execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id="cmd-stale-epoch",
                    worker_epoch=99,
                    actor_id="actor:maya",
                    observed_seq=seq_before,
                    as_of=t1400,
                    tool_name="publish_document",
                    arguments={"entity_id": "doc:new", "title": "T", "body": "B"},
                ),
                registry=reg,
            )
        assert len(_rejected_ledger_rows(conn, wid)) == 5

        # Transition company to 'finished': writes raise CompanyNotWritableError, reads STILL work!
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "UPDATE companies SET lifecycle_state = 'finished' WHERE company_id = %s", (wid,)
            )
        with pytest.raises(CompanyNotWritableError):
            execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id="cmd-write-finished",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    observed_seq=seq_before,
                    as_of=t1400,
                    tool_name="publish_document",
                    arguments={"entity_id": "doc:new2", "title": "T", "body": "B"},
                ),
                registry=reg,
            )

        read_ok = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-read-finished",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="read_record",
                arguments={"entity_id": "doc:meridian_plan"},
            ),
            registry=reg,
        )
        assert read_ok.status == "committed"
        assert read_ok.commit_seq is None
        assert read_ok.result["body_text"] == "Review date: 2026-09-24"
