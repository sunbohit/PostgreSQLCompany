"""PG 17 integration tests for TC-08 long actions, group commands, mail snapshots, & shells."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import StaleEpochError
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_INVALID_ARGUMENTS,
    ERR_RESERVATION_CONFLICT,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ERR_UNAUTHORIZED_TOOL,
    ToolCallRequest,
    ToolShellProfile,
    ToolShellSpec,
)
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import register_group_acl
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe
from pgcompany.store import tool_queries

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]


@pytest.mark.pg_integration
def test_long_action_schedule_meeting_overlap_and_due_completion_lifecycle(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Contract 4: long action returns status='scheduled'; due event delivers 'committed'."""
    reg = build_default_registry()
    t1420 = datetime(2026, 9, 15, 14, 20, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
    t1515 = datetime(2026, 9, 15, 15, 15, tzinfo=UTC)
    t1520 = datetime(2026, 9, 15, 15, 20, tzinfo=UTC)
    t1530 = datetime(2026, 9, 15, 15, 30, tzinfo=UTC)
    t1535 = datetime(2026, 9, 15, 15, 35, tzinfo=UTC)
    t1545 = datetime(2026, 9, 15, 15, 45, tzinfo=UTC)
    t1600 = datetime(2026, 9, 15, 16, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        # 1. Kenji schedules [15:00, 15:30) Meridian review meeting -> status='scheduled'
        sched = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="mtg-sched-1",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=0,
                as_of=t1420,
                tool_name="schedule_meeting",
                arguments={
                    "meeting_id": "mtg:meridian_review",
                    "title": "Project Meridian Review",
                    "attendees": ["actor:daniel", "actor:maya", "actor:helena"],
                    "start_at": t1500.isoformat(),
                    "end_at": t1530.isoformat(),
                    "room_id": "room:meridian-a",
                    "agenda": "Review revised date and budget approval.",
                },
            ),
            registry=reg,
        )
        assert sched.status == "scheduled"
        assert sched.commit_seq == 1
        assert sched.error_code is None
        assert len(sched.result["reservation_ids"]) == 4  # 3 attendees + 1 room

        # Verify sim_event_queue has pending completion event at end_at=15:30, phase=0
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT scheduled_time, phase, event_kind, status
                  FROM sim_event_queue
                 WHERE company_id = %s AND dedup_token = %s
                """,
                (wid, sched.result["scheduled_event_token"]),
            )
            assert cur.fetchone() == (t1530, 0, "meeting_completed", "pending")

        # 2. Overlapping [15:15, 15:45) booking for Maya -> PG EXCLUDE rejects RESERVATION_CONFLICT
        overlap = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="mtg-overlap",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=1,
                as_of=t1420,
                tool_name="schedule_meeting",
                arguments={
                    "title": "Conflicting Sync",
                    "attendees": ["actor:maya"],
                    "start_at": t1515.isoformat(),
                    "end_at": t1545.isoformat(),
                },
            ),
            registry=reg,
        )
        assert overlap.status == "rejected"
        assert overlap.error_code == ERR_RESERVATION_CONFLICT
        assert overlap.commit_seq is None

        # 3. Adjacent half-open [15:30, 16:00) booking for Maya + same room -> ALLOWED
        adjacent = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="mtg-adjacent",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=1,
                as_of=t1420,
                tool_name="schedule_meeting",
                arguments={
                    "title": "Follow-up Huddle",
                    "attendees": ["actor:maya"],
                    "start_at": t1530.isoformat(),
                    "end_at": t1600.isoformat(),
                    "room_id": "room:meridian-a",
                },
            ),
            registry=reg,
        )
        assert adjacent.status == "scheduled"
        assert adjacent.commit_seq == 2

        # 4. Premature completion at 15:20 (before end_at=15:30) -> REJECTED
        early = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="mtg-early",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=2,
                as_of=t1520,
                tool_name="complete_meeting",
                arguments={
                    "meeting_id": "mtg:meridian_review",
                    "minutes_body": "Too early!",
                },
            ),
            registry=reg,
        )
        assert early.status == "rejected"
        assert early.error_code == ERR_INVALID_ARGUMENTS

        # 5. Due completion at 15:30 with delayed minutes_available_at=15:45 -> status='committed'
        done = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="mtg-complete",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=2,
                as_of=t1530,
                tool_name="complete_meeting",
                arguments={
                    "meeting_id": "mtg:meridian_review",
                    "minutes_body": "Decision: Helena approved budget and 2026-09-28 date.",
                    "minutes_available_at": t1545.isoformat(),
                },
            ),
            registry=reg,
        )
        assert done.status == "committed"
        assert done.commit_seq == 3
        minutes_id = done.result["minutes_entity_id"]

        # Confirm sim_event_queue row transitioned to 'done'
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT status FROM sim_event_queue
                 WHERE company_id = %s AND dedup_token = %s
                """,
                (wid, sched.result["scheduled_event_token"]),
            )
            assert cur.fetchone() == ("done",)

        # Bitemporal guard: minutes invisible via read_record at 15:35, visible at 15:45!
        too_soon = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="read-min-1535",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=3,
                as_of=t1535,
                tool_name="read_record",
                arguments={"entity_id": minutes_id},
            ),
            registry=reg,
        )
        assert too_soon.status == "rejected"
        assert too_soon.error_code == ERR_RESOURCE_UNAVAILABLE
        assert too_soon.message == NEUTRAL_UNAVAILABLE_MESSAGE

        on_time = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="read-min-1545",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=3,
                as_of=t1545,
                tool_name="read_record",
                arguments={"entity_id": minutes_id},
            ),
            registry=reg,
        )
        assert on_time.status == "committed"
        assert "2026-09-28" in on_time.result["body_text"]


@pytest.mark.pg_integration
def test_manage_group_membership_via_fenced_kernel_command_and_strict_revoke(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Contract 2: group membership tools commit via KernelCommand (fenced, idempotent, audited)."""
    reg = build_default_registry()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
        with conn.transaction(), conn.cursor() as cur:
            register_group_acl(
                cur,
                company_id=wid,
                group_id="channel:meridian-warroom",
                group_kind="channel",
                display_name="Meridian Warroom",
            )

        # Non-admin Maya cannot manage group membership
        maya_try = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="grp-maya-denied",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=0,
                as_of=t1300,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "channel:meridian-warroom",
                    "member": "actor:lucas",
                    "action": "add",
                },
            ),
            registry=reg,
        )
        assert maya_try.status == "rejected"
        assert maya_try.error_code == ERR_UNAUTHORIZED_TOOL

        # External actor cannot be added to internal-only channel
        ext_try = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="grp-ext-denied",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=0,
                as_of=t1300,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "channel:meridian-warroom",
                    "member": "actor:ext_claire",
                    "action": "add",
                },
            ),
            registry=reg,
        )
        assert ext_try.status == "rejected"
        assert ext_try.error_code == ERR_UNAUTHORIZED_ACTION

        # Helena adds Helena & Lucas through fenced KernelCommand
        add_helena = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="grp-add-helena",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=0,
                as_of=t1300,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "channel:meridian-warroom",
                    "member": "actor:helena",
                    "action": "add",
                },
            ),
            registry=reg,
        )
        add_lucas = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="grp-add-lucas",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=1,
                as_of=t1300,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "channel:meridian-warroom",
                    "member": "actor:lucas",
                    "action": "add",
                },
            ),
            registry=reg,
        )
        assert add_helena.status == "committed" and add_helena.commit_seq == 1
        assert add_lucas.status == "committed" and add_lucas.commit_seq == 2

        # Idempotent retry of add_lucas replays cleanly without bumping commit_seq!
        replay_lucas = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="grp-add-lucas",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=1,
                as_of=t1300,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "channel:meridian-warroom",
                    "member": "actor:lucas",
                    "action": "add",
                },
            ),
            registry=reg,
        )
        assert replay_lucas.replayed is True
        assert replay_lucas.commit_seq == 2

        # Helena posts a channel message; Lucas sees it and stores a memory
        ch_msg = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="ch-post-1",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=2,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "channel_id": "channel:meridian-warroom",
                    "subject": "Warroom note",
                    "body": "Internal escalation details.",
                    "message_kind": "chat",
                },
            ),
            registry=reg,
        )
        assert ch_msg.status == "committed" and ch_msg.commit_seq == 3
        msg_id = ch_msg.result["entity_id"]

        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO actor_memories (
                    memory_id, company_id, actor_id, memory_kind, content_text,
                    confidence, observed_seq, observed_at, source_entity_refs
                ) VALUES (
                    %s, %s, 'actor:lucas', 'episodic', 'Read warroom escalation',
                    0.9, 3, %s, ARRAY[%s]::text[]
                )
                """,
                (uuid.uuid4(), wid, t1430, msg_id),
            )

        # Stale epoch fencing check on group removal
        with pytest.raises(StaleEpochError):
            execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id="grp-rm-stale",
                    worker_epoch=2,
                    actor_id="actor:helena",
                    observed_seq=3,
                    as_of=t1500,
                    tool_name="manage_group_membership",
                    arguments={
                        "group_id": "channel:meridian-warroom",
                        "member": "actor:lucas",
                        "action": "remove",
                    },
                ),
                registry=reg,
            )

        # Helena removes Lucas via manage_group_membership -> strict_revoke clears memory + access
        rm_lucas = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="grp-rm-lucas",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=3,
                as_of=t1500,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "channel:meridian-warroom",
                    "member": "actor:lucas",
                    "action": "remove",
                },
            ),
            registry=reg,
            memory_revocation_mode="strict_revoke",
        )
        assert rm_lucas.status == "committed" and rm_lucas.commit_seq == 4

        lucas_after = observe(
            conn, company_id=wid, principal_id="actor:lucas", snapshot_seq=4, as_of=t1500
        )
        assert lucas_after.records == ()
        assert lucas_after.memories == ()

        # Confirm event ledger recorded group_membership_changed events
        with conn.cursor() as cur:
            cur.execute(
                "SELECT count(*) FROM events WHERE company_id = %s AND event_type = %s",
                (wid, "group_membership_changed"),
            )
            assert cur.fetchone() == (3,)


@pytest.mark.pg_integration
def test_mail_group_snapshot_delegation_and_obligation_witness_close(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Mail-group send-time snapshot + delegated task + witness-bound obligation closure."""
    reg = build_default_registry()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1415 = datetime(2026, 9, 15, 14, 15, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
        with conn.transaction(), conn.cursor() as cur:
            register_group_acl(
                cur,
                company_id=wid,
                group_id="mail:meridian_team",
                group_kind="mail_group",
                display_name="Meridian Mailing List",
            )

        # Add Maya to mail:meridian_team at 13:00 (Lucas is NOT a member yet)
        execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="mail-add-maya",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=0,
                as_of=t1300,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "mail:meridian_team",
                    "member": "actor:maya",
                    "action": "add",
                },
            ),
            registry=reg,
        )

        # Daniel sends email to mail:meridian_team delegating ob:maya_update_plan to Maya
        sent = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="mail-send-deleg",
                worker_epoch=1,
                actor_id="actor:daniel",
                observed_seq=1,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "recipients": ["mail:meridian_team"],
                    "subject": "Client date change",
                    "body": "Claire confirmed 2026-09-28; Maya please update plan.",
                    "delegated_obligation": {
                        "obligation_id": "ob:maya_update_plan",
                        "owner_id": "actor:maya",
                        "due_at": t1500.isoformat(),
                        "required_artifact": "doc:meridian_plan",
                    },
                },
            ),
            registry=reg,
        )
        assert sent.status == "committed" and sent.commit_seq == 2
        mail_id = sent.result["entity_id"]

        # Maya fulfills task and closes ob:maya_update_plan with witness_commit_seq
        pub = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="maya-fulfill",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1415,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:meridian_plan",
                    "title": "Meridian Plan",
                    "body": "Updated review date: 2026-09-28",
                    "close_obligation_id": "ob:maya_update_plan",
                },
            ),
            registry=reg,
        )
        assert pub.status == "committed" and pub.commit_seq == 3
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT state, witness_commit_seq
                  FROM obligations
                 WHERE company_id = %s AND obligation_id = %s
                """,
                (wid, "ob:maya_update_plan"),
            )
            assert cur.fetchone() == ("done", 3)

        # Lucas joins mail:meridian_team at 15:00 -> STILL cannot read 14:00 frozen mail!
        execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="mail-add-lucas-late",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=3,
                as_of=t1500,
                tool_name="manage_group_membership",
                arguments={
                    "group_id": "mail:meridian_team",
                    "member": "actor:lucas",
                    "action": "add",
                },
            ),
            registry=reg,
        )
        lucas_read = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="lucas-read-old-mail",
                worker_epoch=1,
                actor_id="actor:lucas",
                observed_seq=4,
                as_of=t1500,
                tool_name="read_record",
                arguments={"entity_id": mail_id},
            ),
            registry=reg,
        )
        assert lucas_read.status == "rejected"
        assert lucas_read.error_code == ERR_RESOURCE_UNAVAILABLE
        assert lucas_read.message == NEUTRAL_UNAVAILABLE_MESSAGE


@pytest.mark.pg_integration
def test_layered_tool_shell_profile_equivalence_and_path_index_explain(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Contract 5 + <1ms path index: randomized shell commits identical canonical command."""
    reg = build_default_registry()
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    randomized_profile = ToolShellProfile(
        profile_id="camel-v1",
        overrides={
            "publish_document": ToolShellSpec(
                canonical_name="publish_document",
                exposed_name="postWikiArticle",
                description="Create or update a wiki article.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "docId": {"type": "string"},
                        "headline": {"type": "string"},
                        "articleBody": {"type": "string"},
                        "docPath": {"type": "string"},
                    },
                    "required": ["docId", "headline", "articleBody"],
                },
                arg_map={
                    "docId": "entity_id",
                    "headline": "title",
                    "articleBody": "body",
                    "docPath": "path",
                },
            )
        },
    )

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        res = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="shell-cmd-1",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=0,
                as_of=t1400,
                tool_name="postWikiArticle",
                arguments={
                    "docId": "doc:wiki_plan",
                    "headline": "Meridian Wiki",
                    "articleBody": "Canonical body via randomized shell",
                    "docPath": "/Meridian/Wiki.md",
                    "sender": "actor:helena",  # stripped even through randomized shell!
                },
            ),
            registry=reg,
            shell_profile=randomized_profile,
        )
        assert res.status == "committed"
        assert res.canonical_tool_name == "publish_document"
        assert res.exposed_tool_name == "postWikiArticle"
        assert res.commit_seq == 1

        # Verify DB stored canonical tool_name and real actor_id
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT actor_id, title, metadata_json->>'path'
                  FROM entity_versions
                 WHERE company_id = %s AND entity_id = 'doc:wiki_plan'
                """,
                (wid,),
            )
            assert cur.fetchone() == ("actor:maya", "Meridian Wiki", "/Meridian/Wiki.md")

    # EXPLAIN (ANALYZE, BUFFERS) check for idx_ev_live_lower_path on 2,000 docs (auto-purged)
    bench_wid = uuid.uuid4()
    try:
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=15, autocommit=True) as aconn,
            aconn.cursor() as cur,
        ):
            cur.execute(
                """
                INSERT INTO companies (
                    company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, current_commit_seq, sim_clock, horizon_end,
                    schema_version, policy_version, config_json
                ) VALUES (
                    %s, 'Path Bench', 'knowledge_collab', '0.1.0', 'running',
                    1, 2000, %s, %s, 'v1', 'v1', '{}'::jsonb
                )
                """,
                (bench_wid, t1400, t1400 + timedelta(days=7)),
            )
            cur.execute(
                """
                INSERT INTO entity_versions (
                    company_id, entity_id, version, entity_type, commit_seq,
                    occurred_at, available_at, acl_tokens, origin_kind,
                    actor_id, actor_kind, title, body_text, metadata_json,
                    content_sha256, command_id
                )
                SELECT
                    %s, 'doc:p-' || gs, 1, 'document', gs,
                    %s, %s, ARRAY[1]::int4[], 'seed',
                    'actor:maya', 'internal', 'Doc ' || gs, 'Body ' || gs,
                    jsonb_build_object('path', '/Meridian/File_' || gs || '.md'),
                    md5('p-' || gs) || md5('p-' || gs), 'cmd-p-' || gs
                  FROM generate_series(1, 2000) AS gs
                """,
                (bench_wid, t1400, t1400),
            )
            cur.execute("VACUUM ANALYZE entity_versions")
            cur.execute(
                """
                SELECT child.relname
                  FROM pg_inherits inh
                  JOIN pg_class child ON child.oid = inh.inhrelid
                  JOIN pg_class parent ON parent.oid = inh.inhparent
                 WHERE parent.relname = 'idx_ev_live_lower_path'
                """
            )
            path_idx_children = {str(r[0]) for r in cur.fetchall()}

            cur.execute(
                "EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + tool_queries.PATH_CASE_CONFLICT_SQL,
                (bench_wid, None, "/meridian/file_42.md", "doc:new", "doc:new"),
            )
            plan = "\n".join(r[0] for r in cur.fetchall())
            assert any(child in plan for child in path_idx_children), (
                f"Expected idx_ev_live_lower_path in plan:\n{plan}"
            )
            assert "Seq Scan" not in plan, f"Unexpected Seq Scan in path check:\n{plan}"
    finally:
        company_purger(bench_wid)
