"""Focused PG 17 integration tests for TC-08 P0 stale-slice security, concurrency, & edges."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import CommandConflictError, EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_NO_ACL_CHANGE,
    ERR_PATH_CASE_CONFLICT,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ERR_UNAUTHORIZED_TOOL,
    ERR_VERSION_CONFLICT,
    ToolCallRequest,
)
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe, read_entity_as

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]


@pytest.mark.pg_integration
def test_stale_observed_seq_cannot_bypass_revocation_or_copy_secret_v2(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """P0 regression: stale observed_seq omitting expected_version MUST NOT peek live v2."""
    reg = build_default_registry()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1330 = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        # seq=1 (13:00): public draft v1 visible to Maya
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="p0-v1",
                worker_epoch=1,
                actor_id="actor:maya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=0,
                occurred_at=t1300,
                tool_name="publish_document",
                expected_versions={"doc:budget": 0},
                entity_writes=(
                    EntityWrite(
                        "doc:budget",
                        "document",
                        "Budget Draft",
                        "Public placeholder",
                        (INTERNAL_TOKEN_ID, tok["actor:maya"]),
                        t1300,
                    ),
                ),
                events=(EventSpec("document_published", ("doc:budget",)),),
            ),
        )
        # seq=2 (14:00): Priya revokes Maya & writes private $145,000 cap in v2
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="p0-v2-revoke",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=1,
                occurred_at=t1400,
                tool_name="publish_document",
                expected_versions={"doc:budget": 1},
                entity_writes=(
                    EntityWrite(
                        "doc:budget",
                        "document",
                        "Confidential Budget Cap",
                        "Hard ceiling: $145,000",
                        (tok["actor:priya"], tok["actor:helena"]),
                        t1400,
                    ),
                ),
                events=(EventSpec("document_published", ("doc:budget",)),),
            ),
        )

        # Maya still at stale (observed_seq=1, as_of=13:30), omitting expected_version!
        # Attack A1: visibility='internal' matches v1's ACL -> rejected as NO_ACL_CHANGE
        # (proves compiler bound to v1 slice and NEVER peeked at revoked v2!).
        acl_same_as_v1 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="p0-maya-acl-same",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=1,
                as_of=t1330,
                tool_name="update_document_acl",
                arguments={"entity_id": "doc:budget", "visibility": "internal"},
            ),
            registry=reg,
        )
        assert acl_same_as_v1.status == "rejected"
        assert acl_same_as_v1.error_code == ERR_NO_ACL_CHANGE

        # Attack A2: real ACL change from v1 -> expected_version=1 -> VERSION_CONFLICT
        acl_attack = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="p0-maya-acl-attack",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=1,
                as_of=t1330,
                tool_name="update_document_acl",
                arguments={
                    "entity_id": "doc:budget",
                    "visibility": "custom",
                    "shared_with": ["actor:daniel"],
                },
            ),
            registry=reg,
        )
        assert acl_attack.status == "rejected"
        assert acl_attack.error_code == ERR_VERSION_CONFLICT

        # Attack B: attempt publish_document omitting expected_version -> must hit VERSION_CONFLICT
        edit_attack = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="p0-maya-edit-attack",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=1,
                as_of=t1330,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:budget",
                    "title": "Hijacked Budget",
                    "body": "Overwritten from stale slice",
                },
            ),
            registry=reg,
        )
        assert edit_attack.status == "rejected"
        assert edit_attack.error_code == ERR_VERSION_CONFLICT

        # Verify doc:budget stayed untouched at v2, private to Priya/Helena, invisible to Maya
        priya_view = read_entity_as(
            conn,
            company_id=wid,
            principal_id="actor:priya",
            entity_id="doc:budget",
            snapshot_seq=2,
            as_of=t1400,
        )
        assert priya_view.version == 2
        assert priya_view.body_text == "Hard ceiling: $145,000"
        assert (
            observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1400
            ).records
            == ()
        )


@pytest.mark.pg_integration
def test_concurrent_two_thread_same_path_and_same_doc_execute_tool_races(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """P0 concurrency: PG UNIQUE path index + optimistic lock allow exactly 1 winner per race."""
    reg = build_default_registry()
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as setup_conn:
        wid, _ = meridian_company_factory(setup_conn)
        # Seed shared doc for Race B
        seed = execute_tool(
            setup_conn,
            ToolCallRequest(
                company_id=wid,
                command_id="race-seed",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=0,
                as_of=t1400,
                tool_name="publish_document",
                arguments={"entity_id": "doc:race_shared", "title": "Shared", "body": "v1"},
            ),
            registry=reg,
        )
        assert seed.status == "committed" and seed.commit_seq == 1

    # Race A: Two threads simultaneously create DIFFERENT entity_ids with case-colliding paths
    barrier_a = threading.Barrier(2)
    results_a: list[tuple[str, str | None]] = []
    lock = threading.Lock()

    def _run_path_race(actor_id: str, entity_id: str, path: str, cmd_id: str) -> None:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as tconn:
            barrier_a.wait()
            rec = execute_tool(
                tconn,
                ToolCallRequest(
                    company_id=wid,
                    command_id=cmd_id,
                    worker_epoch=1,
                    actor_id=actor_id,
                    observed_seq=1,
                    as_of=t1400,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": entity_id,
                        "title": entity_id,
                        "body": "B",
                        "path": path,
                    },
                ),
                registry=reg,
            )
            with lock:
                results_a.append((rec.status, rec.error_code))

    t1 = threading.Thread(
        target=_run_path_race, args=("actor:maya", "doc:path_a", "/Meridian/Race.md", "race-path-a")
    )
    t2 = threading.Thread(
        target=_run_path_race,
        args=("actor:daniel", "doc:path_b", "/meridian/race.md", "race-path-b"),
    )
    t1.start()
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert sorted(results_a) == [("committed", None), ("rejected", ERR_PATH_CASE_CONFLICT)]

    # Race B: Two threads simultaneously edit doc:race_shared omitting expected_version
    barrier_b = threading.Barrier(2)
    results_b: list[tuple[str, str | None]] = []

    def _run_doc_race(actor_id: str, body: str, cmd_id: str) -> None:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as tconn:
            barrier_b.wait()
            rec = execute_tool(
                tconn,
                ToolCallRequest(
                    company_id=wid,
                    command_id=cmd_id,
                    worker_epoch=1,
                    actor_id=actor_id,
                    observed_seq=1,
                    as_of=t1400,
                    tool_name="publish_document",
                    arguments={"entity_id": "doc:race_shared", "title": "Shared", "body": body},
                ),
                registry=reg,
            )
            with lock:
                results_b.append((rec.status, rec.error_code))

    t3 = threading.Thread(target=_run_doc_race, args=("actor:maya", "Maya edit", "race-doc-maya"))
    t4 = threading.Thread(
        target=_run_doc_race, args=("actor:daniel", "Daniel edit", "race-doc-daniel")
    )
    t3.start()
    t4.start()
    t3.join(timeout=15)
    t4.join(timeout=15)
    assert sorted(results_b) == [("committed", None), ("rejected", ERR_VERSION_CONFLICT)]


@pytest.mark.pg_integration
def test_cross_space_same_path_coexists_and_parent_title_preserved_in_search_chunks(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Distinct spaces may share /Plan.md; same space rejects; doc edits keep parent_title."""
    reg = build_default_registry()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
        with conn.transaction(), conn.cursor() as cur:
            register_group_acl(
                cur,
                company_id=wid,
                group_id="space:meridian",
                group_kind="space",
                display_name="Project Meridian",
            )
            register_group_acl(
                cur,
                company_id=wid,
                group_id="space:apollo",
                group_kind="space",
                display_name="Project Apollo",
            )

        for idx, gid in enumerate(("space:meridian", "space:apollo"), start=1):
            add = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id=f"sp-add-{idx}",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=idx - 1,
                    as_of=t1300,
                    tool_name="manage_group_membership",
                    arguments={"group_id": gid, "member": "actor:maya", "action": "add"},
                ),
                registry=reg,
            )
            assert add.status == "committed"

        # Same path /Plan.md in space:meridian AND space:apollo -> BOTH allowed!
        m_doc = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="sp-doc-m",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1300,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:m_plan",
                    "title": "Meridian Plan",
                    "body": "v1",
                    "space_id": "space:meridian",
                    "visibility": "container",
                    "path": "/Plan.md",
                },
            ),
            registry=reg,
        )
        a_doc = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="sp-doc-a",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=3,
                as_of=t1300,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:a_plan",
                    "title": "Apollo Plan",
                    "body": "v1",
                    "space_id": "space:apollo",
                    "visibility": "container",
                    "path": "/Plan.md",
                },
            ),
            registry=reg,
        )
        assert m_doc.status == "committed" and a_doc.status == "committed"

        # Colliding /plan.md inside space:meridian -> PATH_CASE_CONFLICT
        dup_m = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="sp-doc-m-dup",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=4,
                as_of=t1300,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:m_plan_2",
                    "title": "Dup",
                    "body": "v1",
                    "space_id": "space:meridian",
                    "visibility": "container",
                    "path": "/plan.md",
                },
            ),
            registry=reg,
        )
        assert dup_m.status == "rejected" and dup_m.error_code == ERR_PATH_CASE_CONFLICT

        # Update doc:m_plan omitting visibility -> search_chunks.parent_title MUST stay preserved!
        upd = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="sp-doc-m-v2",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=4,
                as_of=t1400,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:m_plan",
                    "title": "Meridian Plan",
                    "body": "v2 updated",
                },
            ),
            registry=reg,
        )
        assert upd.status == "committed"
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT parent_title
                  FROM search_chunks
                 WHERE company_id = %s AND entity_id = 'doc:m_plan' AND version = 2
                """,
                (wid,),
            )
            assert cur.fetchone() == ("Project Meridian",)


@pytest.mark.pg_integration
def test_read_record_deleted_private_audit_flag_inactive_actor_and_command_conflict(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Verify read_record on private/deleted docs, audit flag, inactive/missing actor, conflict."""
    reg = build_default_registry()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        # Seed private doc, deleted doc, private message, and reworked approval_request
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="edge-seed-1",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=t1300,
                tool_name="seed",
                expected_versions={
                    "doc:priv": 0,
                    "doc:del": 0,
                    "msg:priv_dm": 0,
                    "req:helena_origin": 0,
                },
                entity_writes=(
                    EntityWrite(
                        "doc:priv", "document", "Secret", "$145,000", (tok["actor:priya"],), t1300
                    ),
                    EntityWrite("doc:del", "document", "Temp", "Gone", (INTERNAL_TOKEN_ID,), t1300),
                    EntityWrite(
                        "msg:priv_dm",
                        "message",
                        "Private DM",
                        "Eyes only",
                        (tok["actor:priya"], tok["actor:helena"]),
                        t1300,
                    ),
                    EntityWrite(
                        "req:helena_origin",
                        "approval_request",
                        "Director Expense",
                        "$3,000",
                        (INTERNAL_TOKEN_ID,),
                        t1300,
                        metadata={"status": "pending", "requester_id": "actor:helena"},
                    ),
                ),
                events=(EventSpec("seeded"),),
            ),
        )
        # Logically delete doc:del at seq=2
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="edge-del-2",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=1,
                occurred_at=t1400,
                tool_name="delete",
                expected_versions={"doc:del": 1},
                entity_writes=(
                    EntityWrite(
                        "doc:del",
                        "document",
                        "Temp",
                        "",
                        (INTERNAL_TOKEN_ID,),
                        t1400,
                        is_deleted=True,
                    ),
                ),
                events=(EventSpec("deleted", ("doc:del",)),),
            ),
        )

        # 1. read_record on private & deleted docs -> neutral RESOURCE_UNAVAILABLE + non-measurable
        for cid, eid in (("rd-priv", "doc:priv"), ("rd-del", "doc:del")):
            res = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id=cid,
                    worker_epoch=1,
                    actor_id="actor:maya",
                    observed_seq=2,
                    as_of=t1400,
                    tool_name="read_record",
                    arguments={"entity_id": eid},
                ),
                registry=reg,
            )
            assert res.status == "rejected"
            assert res.error_code == ERR_RESOURCE_UNAVAILABLE
            assert res.message == NEUTRAL_UNAVAILABLE_MESSAGE

        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT command_id, is_measurable_act
                  FROM action_ledger
                 WHERE company_id = %s AND command_id IN ('rd-priv', 'rd-del')
                 ORDER BY command_id ASC
                """,
                (wid,),
            )
            assert cur.fetchall() == [("rd-del", False), ("rd-priv", False)]

        # 2. record_audit_on_reject=False writes ZERO action_ledger row
        no_audit = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="no-audit-cmd",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1400,
                tool_name="read_record",
                arguments={"entity_id": "doc:priv"},
            ),
            registry=reg,
            record_audit_on_reject=False,
        )
        assert no_audit.status == "rejected"
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT count(*)
                  FROM action_ledger
                 WHERE company_id = %s AND command_id = 'no-audit-cmd'
                """,
                (wid,),
            )
            assert cur.fetchone() == (0,)

        # 3. Private message_id collision by unauthorized Maya -> neutral RESOURCE_UNAVAILABLE
        msg_oracle = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="oracle-msg",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "message_id": "msg:priv_dm",
                    "recipients": ["actor:daniel"],
                    "body": "Probing ID",
                },
            ),
            registry=reg,
        )
        assert msg_oracle.status == "rejected"
        assert msg_oracle.error_code == ERR_RESOURCE_UNAVAILABLE
        assert msg_oracle.message == NEUTRAL_UNAVAILABLE_MESSAGE

        # 4. Helena cannot self-approve req:helena_origin even though Priya authored v1!
        req_self = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="req-helena-self",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=2,
                as_of=t1400,
                tool_name="approve_request",
                arguments={"request_entity_id": "req:helena_origin", "decision": "approved"},
            ),
            registry=reg,
        )
        assert req_self.status == "rejected" and req_self.error_code == ERR_UNAUTHORIZED_ACTION

        # 5. Inactive actor & nonexistent actor -> UNAUTHORIZED_TOOL
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                UPDATE actors
                   SET is_active = FALSE
                 WHERE company_id = %s AND actor_id = 'actor:lucas'
                """,
                (wid,),
            )
        for cid, aid in (("inact-1", "actor:lucas"), ("missing-1", "actor:ghost")):
            res = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id=cid,
                    worker_epoch=1,
                    actor_id=aid,
                    observed_seq=2,
                    as_of=t1400,
                    tool_name="read_record",
                    arguments={"entity_id": "doc:priv"},
                ),
                registry=reg,
            )
            assert res.status == "rejected" and res.error_code == ERR_UNAUTHORIZED_TOOL

        # 6. Idempotent retry of create replays; tampered payload raises CommandConflictError
        first = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-tamper-id",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1400,
                tool_name="publish_document",
                arguments={"entity_id": "doc:t1", "title": "Original", "body": "Body 1"},
            ),
            registry=reg,
        )
        assert first.status == "committed"
        replay = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="cmd-tamper-id",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1400,
                tool_name="publish_document",
                arguments={"entity_id": "doc:t1", "title": "Original", "body": "Body 1"},
            ),
            registry=reg,
        )
        assert replay.replayed is True
        assert replay.commit_seq == first.commit_seq
        assert replay.result["entity_id"] == "doc:t1"
        assert "_tool_request_sha256" not in replay.result

        with pytest.raises(CommandConflictError):
            execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id="cmd-tamper-id",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    observed_seq=2,
                    as_of=t1400,
                    tool_name="publish_document",
                    arguments={"entity_id": "doc:t1", "title": "Tampered", "body": "Body 2"},
                ),
                registry=reg,
            )
