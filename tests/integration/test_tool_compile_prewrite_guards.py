"""PG 17 integration tests for TC-08 <1ms deterministic pre-write validation guards."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_EMPTY_EDIT_REFUSED,
    ERR_NO_ACL_CHANGE,
    ERR_PATH_CASE_CONFLICT,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_UNAUTHORIZED_ACTION,
    ERR_VERSION_CONFLICT,
    ToolCallRequest,
)
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_actor_acl, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]


def _current_seq(conn: psycopg.Connection[Any], company_id: uuid.UUID) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT current_commit_seq FROM companies WHERE company_id = %s", (company_id,))
        row = cur.fetchone()
        assert row is not None
        return int(row[0])


@pytest.mark.pg_integration
def test_ambiguous_recipient_and_not_found_across_all_tools(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Acceptance #2: two same-name contacts MUST return AMBIGUOUS_RECIPIENT (never pick first)."""
    reg = build_default_registry()
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
    t1530 = datetime(2026, 9, 15, 15, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        # Add two active actors sharing the exact display_name "Alex Rivera" + a channel
        with conn.transaction(), conn.cursor() as cur:
            for aid in ("actor:alex_1", "actor:alex_2"):
                cur.execute(
                    """
                    INSERT INTO actors (company_id, actor_id, actor_kind, display_name, role_title)
                    VALUES (%s, %s, 'internal', 'Alex Rivera', 'Consultant')
                    """,
                    (wid, aid),
                )
                register_actor_acl(
                    cur, company_id=wid, actor_id=aid, actor_kind="internal", policy_seq=0
                )
            register_group_acl(
                cur,
                company_id=wid,
                group_id="channel:meridian-ops",
                group_kind="channel",
                display_name="Meridian Ops",
            )

        # Seed a doc owned by Maya for ACL ambiguity check
        pub = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="amb-seed-doc",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=0,
                as_of=t1400,
                tool_name="publish_document",
                arguments={"entity_id": "doc:shared", "title": "Shared", "body": "Initial"},
            ),
            registry=reg,
        )
        assert pub.status == "committed"
        seq_before = _current_seq(conn, wid)

        # 1. send_message with ambiguous name -> AMBIGUOUS_RECIPIENT
        r_msg = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="amb-msg",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="send_message",
                arguments={"recipients": ["Alex Rivera"], "subject": "Hi", "body": "Ping"},
            ),
            registry=reg,
        )
        assert r_msg.status == "rejected"
        assert r_msg.error_code == ERR_AMBIGUOUS_RECIPIENT

        # 2. schedule_meeting with ambiguous attendee -> AMBIGUOUS_RECIPIENT
        r_mtg = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="amb-mtg",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="schedule_meeting",
                arguments={
                    "title": "Sync",
                    "attendees": ["alex rivera"],
                    "start_at": t1500.isoformat(),
                    "end_at": t1530.isoformat(),
                },
            ),
            registry=reg,
        )
        assert r_mtg.status == "rejected"
        assert r_mtg.error_code == ERR_AMBIGUOUS_RECIPIENT

        # 3. update_document_acl with ambiguous shared_with -> AMBIGUOUS_RECIPIENT
        r_acl = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="amb-acl",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="update_document_acl",
                arguments={
                    "entity_id": "doc:shared",
                    "visibility": "custom",
                    "shared_with": ["Alex Rivera"],
                },
            ),
            registry=reg,
        )
        assert r_acl.status == "rejected"
        assert r_acl.error_code == ERR_AMBIGUOUS_RECIPIENT

        # 4. manage_group_membership with ambiguous member -> AMBIGUOUS_RECIPIENT
        r_grp = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="amb-grp",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "channel:meridian-ops",
                    "member": "Alex Rivera",
                    "action": "add",
                },
            ),
            registry=reg,
        )
        assert r_grp.status == "rejected"
        assert r_grp.error_code == ERR_AMBIGUOUS_RECIPIENT

        # 5. Unknown recipient -> RECIPIENT_NOT_FOUND
        r_nf = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="amb-nf",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="send_message",
                arguments={"recipients": ["Ghost Person"], "body": "Hello"},
            ),
            registry=reg,
        )
        assert r_nf.status == "rejected"
        assert r_nf.error_code == ERR_RECIPIENT_NOT_FOUND
        assert _current_seq(conn, wid) == seq_before

        # 6. Unique display name ("Daniel Okafor") and explicit stable ID ("actor:alex_1") succeed
        ok = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="amb-ok",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "recipients": ["Daniel Okafor", "actor:alex_1"],
                    "subject": "Disambiguated",
                    "body": "Explicit ID works.",
                },
            ),
            registry=reg,
        )
        assert ok.status == "committed"
        assert ok.commit_seq == seq_before + 1


@pytest.mark.pg_integration
def test_attachment_validation_forbids_missing_and_unauthorized_without_oracle(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Acceptance #3: missing or unauthorized attachments fail neutrally with zero fabrication."""
    reg = build_default_registry()
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        # Seed a public doc and Priya's private $145,000 budget cap doc
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="att-seed",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=t1400,
                tool_name="seed",
                expected_versions={"doc:public": 0, "doc:meridian_budget_cap": 0},
                entity_writes=(
                    EntityWrite(
                        "doc:public", "document", "Public Plan", "Open", (INTERNAL_TOKEN_ID,), t1400
                    ),
                    EntityWrite(
                        "doc:meridian_budget_cap",
                        "document",
                        "Private Budget Cap",
                        "Hard ceiling: $145,000",
                        (tok["actor:priya"], tok["actor:helena"]),
                        t1400,
                    ),
                ),
                events=(EventSpec("seeded", ("doc:public", "doc:meridian_budget_cap")),),
            ),
        )
        seq_before = _current_seq(conn, wid)

        # Missing attachment -> ATTACHMENT_UNAVAILABLE + neutral message, zero fabrication
        r_missing = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="att-missing",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "recipients": ["actor:daniel"],
                    "body": "See attached.",
                    "attachments": ["doc:client_receipt_v3.pdf"],
                },
            ),
            registry=reg,
        )
        # Unauthorized private attachment -> IDENTICAL code & neutral message (zero oracle!)
        r_unauth = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="att-unauth",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "recipients": ["actor:daniel"],
                    "body": "Leaking budget.",
                    "attachments": ["doc:meridian_budget_cap"],
                },
            ),
            registry=reg,
        )

        assert r_missing.status == "rejected"
        assert r_unauth.status == "rejected"
        assert r_missing.error_code == ERR_ATTACHMENT_UNAVAILABLE
        assert r_unauth.error_code == ERR_ATTACHMENT_UNAVAILABLE
        assert r_missing.message == NEUTRAL_UNAVAILABLE_MESSAGE
        assert r_unauth.message == NEUTRAL_UNAVAILABLE_MESSAGE
        assert "$145,000" not in r_unauth.message
        assert _current_seq(conn, wid) == seq_before

        # Confirm zero fabricated entities or edges
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM entity_versions WHERE company_id = %s AND entity_id = %s",
                (wid, "doc:client_receipt_v3.pdf"),
            )
            assert cur.fetchone() == (0,)
            cur.execute("SELECT count(*) FROM entity_edges WHERE company_id = %s", (wid,))
            assert cur.fetchone() == (0,)

        # Authorized attachment succeeds and creates attaches edge
        r_ok = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="att-ok",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=seq_before,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "recipients": ["actor:daniel"],
                    "subject": "Plan attached",
                    "body": "Please review attached public plan.",
                    "attachments": ["doc:public"],
                },
            ),
            registry=reg,
        )
        assert r_ok.status == "committed"
        env = observe(
            conn,
            company_id=wid,
            principal_id="actor:daniel",
            snapshot_seq=r_ok.commit_seq or 0,
            as_of=t1400,
        )
        sent = [r for r in env.records if r.entity_id == r_ok.result["entity_id"]]
        assert len(sent) == 1
        assert [a.entity_id for a in sent[0].attachments] == ["doc:public"]


@pytest.mark.pg_integration
def test_empty_edit_refused_vs_pure_acl_update_and_path_case_conflict(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Acceptance #4 & Contract 3: EMPTY_EDIT_REFUSED, pure ACL allowed, PATH_CASE_CONFLICT."""
    reg = build_default_registry()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1330 = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        # Create initial plan doc with mixed-case path /Meridian/Plan.md
        c1 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="doc-v1",
                worker_epoch=1,
                actor_id="actor:priya",
                observed_seq=0,
                as_of=t1300,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:meridian_cap",
                    "title": "Meridian Budget Draft",
                    "body": "Working cap: $145,000",
                    "path": "/Meridian/Budget.md",
                    "visibility": "internal",
                },
            ),
            registry=reg,
        )
        assert c1.status == "committed"
        assert c1.commit_seq == 1

        # Maya stores a subjective memory referencing doc:meridian_cap
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO actor_memories (
                    memory_id, company_id, actor_id, memory_kind, content_text,
                    confidence, observed_seq, observed_at, source_entity_refs
                ) VALUES (
                    %s, %s, 'actor:maya', 'episodic', 'Saw budget draft $145,000',
                    0.9, 1, %s, ARRAY['doc:meridian_cap']::text[]
                )
                """,
                (uuid.uuid4(), wid, t1330),
            )

        # 1. Identical body/title/path edit -> EMPTY_EDIT_REFUSED (zero commit_seq bump!)
        r_empty = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="doc-empty-edit",
                worker_epoch=1,
                actor_id="actor:priya",
                observed_seq=1,
                as_of=t1400,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:meridian_cap",
                    "title": "Meridian Budget Draft",
                    "body": "Working cap: $145,000",
                    "path": "/Meridian/Budget.md",
                },
            ),
            registry=reg,
        )
        assert r_empty.status == "rejected"
        assert r_empty.error_code == ERR_EMPTY_EDIT_REFUSED
        assert _current_seq(conn, wid) == 1

        # 2. Pure ACL revocation (body 100% UNCHANGED) via update_document_acl -> MUST SUCCEED!
        r_acl = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="doc-acl-revoke",
                worker_epoch=1,
                actor_id="actor:priya",
                observed_seq=1,
                as_of=t1400,
                tool_name="update_document_acl",
                arguments={
                    "entity_id": "doc:meridian_cap",
                    "visibility": "custom",
                    "shared_with": ["actor:helena"],
                },
            ),
            registry=reg,
            memory_revocation_mode="strict_revoke",
        )
        assert r_acl.status == "committed"
        assert r_acl.commit_seq == 2
        assert r_acl.result["written_versions"] == {"doc:meridian_cap": 2}

        # Confirm strict_revoke atomically invalidated Maya's memory & hid doc from Maya
        maya_env = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1400
        )
        assert maya_env.records == ()
        assert maya_env.memories == ()

        # Re-applying identical ACL -> NO_ACL_CHANGE (not EMPTY_EDIT_REFUSED)
        r_noop_acl = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="doc-acl-noop",
                worker_epoch=1,
                actor_id="actor:priya",
                observed_seq=2,
                as_of=t1400,
                tool_name="update_document_acl",
                arguments={
                    "entity_id": "doc:meridian_cap",
                    "visibility": "custom",
                    "shared_with": ["actor:helena"],
                },
            ),
            registry=reg,
        )
        assert r_noop_acl.status == "rejected"
        assert r_noop_acl.error_code == ERR_NO_ACL_CHANGE

        # 3. Case-insensitive path conflict (/meridian/budget.md vs /Meridian/Budget.md)
        r_path = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="doc-path-conflict",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1400,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:other_budget",
                    "title": "Other Budget",
                    "body": "Different body",
                    "path": "/meridian/budget.md",
                },
            ),
            registry=reg,
        )
        assert r_path.status == "rejected"
        assert r_path.error_code == ERR_PATH_CASE_CONFLICT
        assert _current_seq(conn, wid) == 2

        # Self-update keeping same path succeeds (exclude_entity_id works)
        r_self = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="doc-self-update",
                worker_epoch=1,
                actor_id="actor:priya",
                observed_seq=2,
                as_of=t1400,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:meridian_cap",
                    "title": "Meridian Budget Final",
                    "body": "Confirmed cap: $145,000",
                    "path": "/Meridian/Budget.md",
                },
            ),
            registry=reg,
        )
        assert r_self.status == "committed"
        assert r_self.commit_seq == 3

        # 4. Read-only actor (Lucas) cannot publish docs
        r_ro = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="doc-lucas-ro",
                worker_epoch=1,
                actor_id="actor:lucas",
                observed_seq=3,
                as_of=t1400,
                tool_name="publish_document",
                arguments={"entity_id": "doc:lucas_try", "title": "T", "body": "B"},
            ),
            registry=reg,
        )
        assert r_ro.status == "rejected"
        assert r_ro.error_code == ERR_UNAUTHORIZED_ACTION

        # 5. Stale expected_version -> VERSION_CONFLICT (logged in action_ledger, zero seq bump)
        r_ver = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="doc-stale-ver",
                worker_epoch=1,
                actor_id="actor:priya",
                observed_seq=3,
                as_of=t1400,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:meridian_cap",
                    "title": "Meridian Budget Stale",
                    "body": "Stale overwrite attempt",
                    "expected_version": 1,
                },
            ),
            registry=reg,
        )
        assert r_ver.status == "rejected"
        assert r_ver.error_code == ERR_VERSION_CONFLICT
        assert _current_seq(conn, wid) == 3
