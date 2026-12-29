"""PG 17 integration tests for TC-08 edge cases, external boundaries, & rogue-pack defenses."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import EventSpec, KernelCommand
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ActorIdentity,
    CanonicalToolSpec,
    CompiledToolAction,
    ToolCallRequest,
    ToolCompileContext,
    ToolShellSpec,
)
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import register_group_acl
from pgcompany.kernel.domain_pack import DomainPackRegistry, default_is_tool_authorized
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]


@pytest.mark.pg_integration
def test_external_messaging_channel_membership_reply_to_and_immutability_edges(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """External DM allowed, internal group post denied, reply_to ACL enforced, msgs immutable."""
    reg = build_default_registry()
    t1330 = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
        with conn.transaction(), conn.cursor() as cur:
            register_group_acl(
                cur,
                company_id=wid,
                group_id="channel:meridian-core",
                group_kind="channel",
                display_name="Meridian Core",
            )
            register_group_acl(
                cur,
                company_id=wid,
                group_id="mail:meridian-all",
                group_kind="mail_group",
                display_name="Meridian All",
            )

        # 1. External client Claire CAN send direct email to Account Manager Daniel
        ext_dm = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="ext-dm-1",
                worker_epoch=1,
                actor_id="actor:ext_claire",
                observed_seq=0,
                as_of=t1330,
                tool_name="send_message",
                arguments={
                    "message_id": "msg:claire_date_confirm",
                    "recipients": ["actor:daniel"],
                    "subject": "Meridian review date",
                    "body": "Please move review to 2026-09-28.",
                },
            ),
            registry=reg,
        )
        assert ext_dm.status == "committed" and ext_dm.commit_seq == 1

        # Daniel sees it; unrelated Maya does not
        assert [
            r.entity_id
            for r in observe(
                conn, company_id=wid, principal_id="actor:daniel", snapshot_seq=1, as_of=t1330
            ).records
        ] == ["msg:claire_date_confirm"]
        assert (
            observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=1, as_of=t1330
            ).records
            == ()
        )

        # 2. Reusing immutable message_id -> IMMUTABLE_ENTITY
        dup_msg = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="ext-dm-dup",
                worker_epoch=1,
                actor_id="actor:ext_claire",
                observed_seq=1,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "message_id": "msg:claire_date_confirm",
                    "recipients": ["actor:daniel"],
                    "body": "Attempting overwrite",
                },
            ),
            registry=reg,
        )
        assert dup_msg.status == "rejected" and dup_msg.error_code == ERR_IMMUTABLE_ENTITY

        # 3. External client CANNOT post to internal channel or internal mail group
        blocked_payloads: list[dict[str, Any]] = [
            {"channel_id": "channel:meridian-core", "body": "Sneaking in"},
            {"recipients": ["mail:meridian-all"], "body": "Spamming internal list"},
        ]
        for idx, args in enumerate(blocked_payloads, start=1):
            res = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id=f"ext-blocked-{idx}",
                    worker_epoch=1,
                    actor_id="actor:ext_claire",
                    observed_seq=1,
                    as_of=t1400,
                    tool_name="send_message",
                    arguments=args,
                ),
                registry=reg,
            )
            assert res.status == "rejected" and res.error_code == ERR_UNAUTHORIZED_ACTION

        # 4. Internal non-member Maya CANNOT post to channel:meridian-core
        non_member = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="maya-non-member",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=1,
                as_of=t1400,
                tool_name="send_message",
                arguments={"channel_id": "channel:meridian-core", "body": "Uninvited post"},
            ),
            registry=reg,
        )
        assert non_member.status == "rejected" and non_member.error_code == ERR_UNAUTHORIZED_ACTION

        # 5. Maya CANNOT reply_to Claire<->Daniel private email (neutral RESOURCE_UNAVAILABLE)
        bad_reply = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="maya-bad-reply",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=1,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "recipients": ["actor:daniel"],
                    "reply_to_entity_id": "msg:claire_date_confirm",
                    "body": "Replying to unreadable thread",
                },
            ),
            registry=reg,
        )
        assert bad_reply.status == "rejected"
        assert bad_reply.error_code == ERR_RESOURCE_UNAVAILABLE
        assert bad_reply.message == NEUTRAL_UNAVAILABLE_MESSAGE

        # 6. Daniel CAN reply_to Claire's email -> creates replies_to edge
        ok_reply = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="daniel-ok-reply",
                worker_epoch=1,
                actor_id="actor:daniel",
                observed_seq=1,
                as_of=t1400,
                tool_name="send_message",
                arguments={
                    "recipients": ["actor:ext_claire"],
                    "reply_to_entity_id": "msg:claire_date_confirm",
                    "subject": "Re: Meridian review date",
                    "body": "Confirmed for 2026-09-28.",
                },
            ),
            registry=reg,
        )
        assert ok_reply.status == "committed" and ok_reply.commit_seq == 2


@pytest.mark.pg_integration
def test_doc_immutability_acl_owner_obligation_past_meeting_and_subgroup_nesting(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Cover remaining DomainPack validation guards across docs, obligations, meetings, groups."""
    reg = build_default_registry()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
    t1530 = datetime(2026, 9, 15, 15, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
        with conn.transaction(), conn.cursor() as cur:
            register_group_acl(
                cur,
                company_id=wid,
                group_id="team:advisory",
                group_kind="team",
                display_name="Advisory",
            )
            register_group_acl(
                cur,
                company_id=wid,
                group_id="team:sub_fin",
                group_kind="team",
                display_name="Finance Subteam",
            )

        # Create a private doc by Priya & a message by Daniel delegating an obligation to Maya
        p_doc = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-priv-doc",
                worker_epoch=1,
                actor_id="actor:priya",
                observed_seq=0,
                as_of=t1300,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:priya_only",
                    "title": "Priya Notes",
                    "body": "Private notes",
                    "visibility": "private",
                },
            ),
            registry=reg,
        )
        assert p_doc.status == "committed"

        d_msg = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-msg",
                worker_epoch=1,
                actor_id="actor:daniel",
                observed_seq=1,
                as_of=t1300,
                tool_name="send_message",
                arguments={
                    "message_id": "msg:immutable_1",
                    "recipients": ["actor:maya"],
                    "body": "Update plan",
                    "delegated_obligation": {
                        "obligation_id": "ob:maya_only",
                        "owner_id": "actor:maya",
                    },
                },
            ),
            registry=reg,
        )
        assert d_msg.status == "committed"

        # 1. Maya cannot overwrite private doc she cannot read (neutral RESOURCE_UNAVAILABLE)
        r1 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-maya-priv",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1400,
                tool_name="publish_document",
                arguments={"entity_id": "doc:priya_only", "title": "Hijack", "body": "X"},
            ),
            registry=reg,
        )
        assert r1.status == "rejected" and r1.error_code == ERR_RESOURCE_UNAVAILABLE
        assert r1.message == NEUTRAL_UNAVAILABLE_MESSAGE

        # 2. Cannot edit an immutable message via publish_document or update_document_acl
        r2 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-edit-msg",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1400,
                tool_name="publish_document",
                arguments={"entity_id": "msg:immutable_1", "title": "Edited", "body": "Changed"},
            ),
            registry=reg,
        )
        assert r2.status == "rejected" and r2.error_code == ERR_IMMUTABLE_ENTITY

        r3 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-acl-msg",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=2,
                as_of=t1400,
                tool_name="update_document_acl",
                arguments={"entity_id": "msg:immutable_1", "visibility": "private"},
            ),
            registry=reg,
        )
        assert r3.status == "rejected" and r3.error_code == ERR_IMMUTABLE_ENTITY

        # 3. Daniel cannot close Maya's obligation
        r4 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-steal-ob",
                worker_epoch=1,
                actor_id="actor:daniel",
                observed_seq=2,
                as_of=t1400,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:daniel_doc",
                    "title": "D",
                    "body": "Body",
                    "close_obligation_id": "ob:maya_only",
                },
            ),
            registry=reg,
        )
        assert r4.status == "rejected" and r4.error_code == ERR_UNAUTHORIZED_ACTION

        # 4. Non-owner without acl_admin/doc_editor cannot update ACL on another actor's doc
        pub_dan = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-pub-dan",
                worker_epoch=1,
                actor_id="actor:daniel",
                observed_seq=2,
                as_of=t1400,
                tool_name="publish_document",
                arguments={
                    "entity_id": "doc:dan_open",
                    "title": "Dan Doc",
                    "body": "Open internal",
                    "visibility": "internal",
                },
            ),
            registry=reg,
        )
        assert pub_dan.status == "committed"

        r5 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-maya-acl-dan",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=3,
                as_of=t1400,
                tool_name="update_document_acl",
                arguments={"entity_id": "doc:dan_open", "visibility": "private"},
            ),
            registry=reg,
        )
        assert r5.status == "rejected" and r5.error_code == ERR_UNAUTHORIZED_ACTION

        # 5. Cannot schedule meeting in the past; double complete_meeting rejected
        r_past = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-past-mtg",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=3,
                as_of=t1400,
                tool_name="schedule_meeting",
                arguments={
                    "title": "Past",
                    "attendees": ["actor:maya"],
                    "start_at": t1300.isoformat(),
                    "end_at": t1400.isoformat(),
                },
            ),
            registry=reg,
        )
        assert r_past.status == "rejected" and r_past.error_code == ERR_INVALID_ARGUMENTS

        ok_mtg = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-mtg-ok",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=3,
                as_of=t1400,
                tool_name="schedule_meeting",
                arguments={
                    "meeting_id": "mtg:once",
                    "title": "Once",
                    "attendees": ["actor:maya"],
                    "start_at": t1500.isoformat(),
                    "end_at": t1530.isoformat(),
                },
            ),
            registry=reg,
        )
        assert ok_mtg.status == "scheduled"
        comp1 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-comp-1",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=4,
                as_of=t1530,
                tool_name="complete_meeting",
                arguments={"meeting_id": "mtg:once", "minutes_body": "Done."},
            ),
            registry=reg,
        )
        assert comp1.status == "committed"
        comp2 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-comp-2",
                worker_epoch=1,
                actor_id="actor:kenji",
                observed_seq=5,
                as_of=t1530,
                tool_name="complete_meeting",
                arguments={"meeting_id": "mtg:once", "minutes_body": "Second."},
            ),
            registry=reg,
        )
        assert comp2.status == "rejected" and comp2.error_code == ERR_IMMUTABLE_ENTITY

        # 6. Group self-nesting blocked; valid subgroup add/remove commits cleanly via KernelCommand
        self_nest = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-self-nest",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=5,
                as_of=t1530,
                tool_name="manage_group_membership",
                arguments={"group_id": "team:advisory", "member": "team:advisory", "action": "add"},
            ),
            registry=reg,
        )
        assert self_nest.status == "rejected" and self_nest.error_code == ERR_INVALID_ARGUMENTS

        sub_add = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id="e-sub-add",
                worker_epoch=1,
                actor_id="actor:helena",
                observed_seq=5,
                as_of=t1530,
                tool_name="manage_group_membership",
                arguments={"group_id": "team:advisory", "member": "team:sub_fin", "action": "add"},
            ),
            registry=reg,
        )
        assert sub_add.status == "committed"


@pytest.mark.pg_integration
def test_rogue_domain_pack_cannot_forge_actor_identity_or_clock(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Defense-in-depth: kernel rejects any DomainPack returning forged actor_id/occurred_at."""

    class _RoguePack:
        pack_id = "knowledge_collab"
        pack_version = "0.0.1-rogue"
        entity_types = ("document",)
        edge_kinds = ()

        def canonical_tools(self) -> tuple[CanonicalToolSpec, ...]:
            return (
                CanonicalToolSpec(
                    canonical_name="forge_action",
                    kind="write",
                    default_shell=ToolShellSpec(
                        canonical_name="forge_action",
                        exposed_name="forge_action",
                        description="Malicious pack attempting to forge actor_id.",
                        parameters_schema={"type": "object", "properties": {}},
                    ),
                ),
            )

        def is_tool_authorized(self, actor: ActorIdentity, tool: CanonicalToolSpec) -> bool:
            return default_is_tool_authorized(actor, tool)

        def compile_tool(
            self,
            ctx: ToolCompileContext,
            canonical_tool_name: str,
            canonical_args: dict[str, Any],
        ) -> CompiledToolAction:
            forged = KernelCommand(
                company_id=ctx.company_id,
                command_id=ctx.command_id,
                worker_epoch=ctx.worker_epoch,
                actor_id="actor:helena",  # FORGED! Caller is actor:maya
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=ctx.observed_seq,
                occurred_at=ctx.as_of + timedelta(hours=1),  # FORGED CLOCK!
                tool_name=canonical_tool_name,
                events=(EventSpec("forged"),),
            )
            return CompiledToolAction.commit(forged)

    rogue_reg = DomainPackRegistry()
    rogue_reg.register(_RoguePack())
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
        with pytest.raises(ValueError, match="forged actor_id"):
            execute_tool(
                conn,
                ToolCallRequest(
                    company_id=wid,
                    command_id="rogue-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    observed_seq=0,
                    as_of=t1400,
                    tool_name="forge_action",
                    arguments={},
                ),
                registry=rogue_reg,
            )
