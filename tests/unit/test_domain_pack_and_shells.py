"""Offline unit tests for DomainPack registry, layered tool shells, CRUD bans, and contracts."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from pgcompany.contracts.kernel import (
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    ScheduledEventWrite,
)
from pgcompany.contracts.tools import (
    SPOOFABLE_SYSTEM_ARG_KEYS,
    ActorIdentity,
    CanonicalToolSpec,
    CompiledToolAction,
    ToolCompileContext,
    ToolShellProfile,
    ToolShellSpec,
    is_forbidden_crud_tool_name,
)
from pgcompany.domains import KnowledgeCollabPack, build_default_registry
from pgcompany.kernel.domain_pack import (
    DomainPackNotFoundError,
    DomainPackRegistrationError,
    DomainPackRegistry,
    default_is_tool_authorized,
)


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "sql",
        "raw_sql",
        "execute_sql",
        "run_sql",
        "query_sql",
        "db_insert",
        "db_update",
        "db_delete",
        "db_upsert",
        "insert_row",
        "update_record",
        "delete_entity",
        "upsert_entity",
        "raw_create",
        "raw_delete",
        "crud_write",
        "table_update",
        "write_entity_version",
    ],
)
def test_forbidden_crud_tool_names_are_blocked(bad_name: str) -> None:
    assert is_forbidden_crud_tool_name(bad_name) is True


@pytest.mark.parametrize(
    "good_name",
    [
        "read_record",
        "send_message",
        "publish_document",
        "update_document_acl",
        "schedule_meeting",
        "complete_meeting",
        "approve_request",
        "manage_group_membership",
        "submit_code_review",
        "issue_purchase_order",
    ],
)
def test_business_semantic_tool_names_are_allowed(good_name: str) -> None:
    assert is_forbidden_crud_tool_name(good_name) is False


def test_tool_shell_spec_forbids_crud_names_and_spoofable_schema_params() -> None:
    with pytest.raises(ValueError, match="Forbidden raw CRUD"):
        ToolShellSpec(
            canonical_name="execute_sql",
            exposed_name="execute_sql",
            description="bad",
            parameters_schema={"type": "object", "properties": {}},
        )

    with pytest.raises(ValueError, match="spoofable system parameters"):
        ToolShellSpec(
            canonical_name="send_message",
            exposed_name="send_message",
            description="bad",
            parameters_schema={
                "type": "object",
                "properties": {"sender": {"type": "string"}, "body": {"type": "string"}},
            },
        )

    with pytest.raises(ValueError, match="spoofable key"):
        ToolShellSpec(
            canonical_name="send_message",
            exposed_name="send_message",
            description="bad",
            parameters_schema={"type": "object", "properties": {"body": {"type": "string"}}},
            arg_map={"sender": "body"},
        )


def test_tool_shell_profile_translates_aliases_and_strips_all_spoofable_fields() -> None:
    shell = ToolShellSpec(
        canonical_name="publish_document",
        exposed_name="postWikiArticle",
        description="Randomized wiki publish shell",
        parameters_schema={
            "type": "object",
            "properties": {
                "docId": {"type": "string"},
                "headline": {"type": "string"},
                "contentBody": {"type": "string"},
            },
            "required": ["docId", "headline", "contentBody"],
        },
        arg_map={
            "docId": "entity_id",
            "headline": "title",
            "contentBody": "body",
        },
    )
    raw: dict[str, Any] = {
        "docId": "doc:plan",
        "headline": "Plan v2",
        "contentBody": "2026-09-28",
    }
    for spoof_key in SPOOFABLE_SYSTEM_ARG_KEYS:
        raw[spoof_key] = "forged-value"

    clean, ignored = ToolShellProfile.translate_arguments(shell, raw)
    assert clean == {
        "entity_id": "doc:plan",
        "title": "Plan v2",
        "body": "2026-09-28",
    }
    assert set(ignored) == SPOOFABLE_SYSTEM_ARG_KEYS


def test_registry_enforces_uniqueness_no_crud_and_role_filtered_stable_tool_lists() -> None:
    reg = build_default_registry()
    assert reg.list_packs() == ("knowledge_collab", "software_eng", "supply_chain")

    with pytest.raises(DomainPackRegistrationError, match="already registered"):
        reg.register(KnowledgeCollabPack())

    with pytest.raises(DomainPackNotFoundError, match="not registered"):
        reg.get("nonexistent_pack")

    wid = uuid.uuid4()
    maya = ActorIdentity(wid, "actor:maya", "internal", "Maya Patel", "Project Analyst", "UTC", {})
    helena = ActorIdentity(
        wid,
        "actor:helena",
        "internal",
        "Helena Lindqvist",
        "Project Director",
        "UTC",
        {"capabilities": ["budget_approver", "group_admin"]},
    )
    ext_claire = ActorIdentity(
        wid, "actor:ext_claire", "external", "Claire Bennett", "Client", "UTC", {}
    )
    inactive = ActorIdentity(
        wid, "actor:former", "internal", "Former Staff", "Analyst", "UTC", {}, is_active=False
    )

    maya_tools = [s.exposed_name for s in reg.list_visible_tools("knowledge_collab", maya)]
    helena_tools = [s.exposed_name for s in reg.list_visible_tools("knowledge_collab", helena)]
    claire_tools = [s.exposed_name for s in reg.list_visible_tools("knowledge_collab", ext_claire)]
    inactive_tools = [s.exposed_name for s in reg.list_visible_tools("knowledge_collab", inactive)]

    assert maya_tools == [
        "cancel_meeting",
        "comment_on_document",
        "complete_meeting",
        "delete_document_comment",
        "publish_document",
        "publish_meeting_transcript",
        "read_record",
        "record_venue_action",
        "rename_document",
        "schedule_meeting",
        "send_message",
        "update_document_acl",
    ]
    assert "approve_request" not in maya_tools
    assert "manage_group_membership" not in maya_tools
    assert helena_tools == sorted([*maya_tools, "approve_request", "manage_group_membership"])
    assert claire_tools == ["read_record", "send_message"]
    assert inactive_tools == []

    # Prefix-Cache stability: repeated calls yield identical deterministic order
    assert [s.exposed_name for s in reg.list_visible_tools("knowledge_collab", helena)] == (
        helena_tools
    )

    # Custom shell profile with duplicate exposed name must fail closed
    dup_shell = ToolShellProfile(
        profile_id="bad-dup",
        overrides={
            "send_message": ToolShellSpec(
                canonical_name="send_message",
                exposed_name="read_record",
                description="collides with read_record",
                parameters_schema={"type": "object", "properties": {}},
            )
        },
    )
    with pytest.raises(DomainPackRegistrationError, match="duplicate exposed tool"):
        reg.list_visible_tools("knowledge_collab", maya, shell_profile=dup_shell)


def test_registry_rejects_empty_or_duplicate_tool_packs() -> None:
    class _EmptyPack:
        pack_id = "empty_pack"
        pack_version = "0.1.0"
        entity_types = ()
        edge_kinds = ()

        def canonical_tools(self) -> tuple[CanonicalToolSpec, ...]:
            return ()

        def is_tool_authorized(self, actor: ActorIdentity, tool: CanonicalToolSpec) -> bool:
            return default_is_tool_authorized(actor, tool)

        def compile_tool(
            self,
            ctx: ToolCompileContext,
            canonical_tool_name: str,
            canonical_args: dict[str, Any],
        ) -> CompiledToolAction:
            return CompiledToolAction.reject("UNKNOWN_TOOL", "none")

    reg = DomainPackRegistry()
    with pytest.raises(DomainPackRegistrationError, match="at least one canonical tool"):
        reg.register(_EmptyPack())


def test_group_membership_and_scheduled_event_writes_validate_and_affect_digest() -> None:
    wid = uuid.uuid4()
    ts = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    naive = datetime(2026, 9, 15, 14, 30)  # noqa: DTZ001

    with pytest.raises(ValueError, match="timezone-aware"):
        GroupMembershipWrite("channel:a", "actor:maya", "actor", True, naive)
    with pytest.raises(ValueError, match="non-negative integer"):
        ScheduledEventWrite(ts, -1, "meeting_completed", "tok-1")

    base = KernelCommand(
        company_id=wid,
        command_id="c1",
        worker_epoch=1,
        actor_id="actor:helena",
        actor_kind="internal",
        origin_kind="actor",
        observed_seq=1,
        occurred_at=ts,
        tool_name="manage_group_membership",
        events=(EventSpec("group_membership_changed"),),
    )
    with_gmw = KernelCommand(
        company_id=wid,
        command_id="c1",
        worker_epoch=1,
        actor_id="actor:helena",
        actor_kind="internal",
        origin_kind="actor",
        observed_seq=1,
        occurred_at=ts,
        tool_name="manage_group_membership",
        group_membership_writes=(
            GroupMembershipWrite("channel:a", "actor:lucas", "actor", True, ts),
        ),
        events=(EventSpec("group_membership_changed"),),
    )
    with_sev = KernelCommand(
        company_id=wid,
        command_id="c1",
        worker_epoch=1,
        actor_id="actor:helena",
        actor_kind="internal",
        origin_kind="actor",
        observed_seq=1,
        occurred_at=ts,
        tool_name="manage_group_membership",
        scheduled_events=(ScheduledEventWrite(ts, 0, "meeting_completed", "tok-1"),),
        events=(EventSpec("group_membership_changed"),),
    )
    assert base.payload_sha256() != with_gmw.payload_sha256()
    assert base.payload_sha256() != with_sev.payload_sha256()
