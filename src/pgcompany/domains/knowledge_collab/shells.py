"""Layered canonical tool specs and default Agent-facing shells for ``knowledge_collab``.

Strictly separates canonical tool semantics from exposed tool names/schemas so future
``ToolShellRandomizer`` profiles (TC-P3) can swap naming and parameter conventions without
modifying any ``knowledge_collab`` business rules.
"""

from __future__ import annotations

from pgcompany.contracts.tools import CanonicalToolSpec, ToolShellSpec

CANONICAL_TOOLS: tuple[CanonicalToolSpec, ...] = (
    CanonicalToolSpec(
        canonical_name="read_record",
        kind="read",
        allowed_actor_kinds=("internal", "external"),
        default_shell=ToolShellSpec(
            canonical_name="read_record",
            exposed_name="read_record",
            description="Read a single business entity visible to the current actor.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string", "minLength": 1},
                },
                "required": ["entity_id"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="send_message",
        kind="write",
        allowed_actor_kinds=("internal", "external"),
        default_shell=ToolShellSpec(
            canonical_name="send_message",
            exposed_name="send_message",
            description=(
                "Send an immutable email or channel message to resolved actors, mail groups "
                "(frozen send-time snapshot), or dynamic channels."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "recipients": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "channel_id": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string", "minLength": 1},
                    "message_kind": {"type": "string", "enum": ["email", "chat"]},
                    "attachments": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "reply_to_entity_id": {"type": "string"},
                    "message_id": {"type": "string"},
                    "delegated_obligation": {"type": "object"},
                },
                "required": ["body"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="publish_document",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="publish_document",
            exposed_name="publish_document",
            description=(
                "Create or publish a new content revision of a collaborative document "
                "(rejects empty edits and case-insensitive path collisions)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string", "minLength": 1},
                    "title": {"type": "string", "minLength": 1},
                    "body": {"type": "string", "minLength": 1},
                    "path": {"type": "string"},
                    "space_id": {"type": "string"},
                    "expected_version": {"type": "integer", "minimum": 0},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "container", "custom"],
                    },
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "attachments": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "close_obligation_id": {"type": "string"},
                    "metadata": {"type": "object"},
                },
                "required": ["entity_id", "title", "body"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="update_document_acl",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="update_document_acl",
            exposed_name="update_document_acl",
            description=(
                "Share or revoke document access permissions without altering document body "
                "(never falsely rejected as an empty edit)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string", "minLength": 1},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "container", "custom"],
                    },
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "space_id": {"type": "string"},
                    "expected_version": {"type": "integer", "minimum": 1},
                },
                "required": ["entity_id", "visibility"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="schedule_meeting",
        kind="long_action",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="schedule_meeting",
            exposed_name="schedule_meeting",
            description=(
                "Reserve half-open [start_at, end_at) intervals for attendees and optional room "
                "and enqueue a completion event (returns status='scheduled')."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "attendees": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                    },
                    "start_at": {"type": "string", "minLength": 1},
                    "end_at": {"type": "string", "minLength": 1},
                    "room_id": {"type": "string"},
                    "agenda": {"type": "string"},
                    "meeting_id": {"type": "string"},
                },
                "required": ["title", "attendees", "start_at", "end_at"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="complete_meeting",
        kind="write",
        allowed_actor_kinds=("internal", "system"),
        default_shell=ToolShellSpec(
            canonical_name="complete_meeting",
            exposed_name="complete_meeting",
            description=(
                "Deliver completion and minutes for a due scheduled meeting "
                "(transitions scheduled -> committed)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "meeting_id": {"type": "string", "minLength": 1},
                    "minutes_body": {"type": "string", "minLength": 1},
                    "minutes_title": {"type": "string"},
                    "minutes_available_at": {"type": "string"},
                    "minutes_entity_id": {"type": "string"},
                },
                "required": ["meeting_id", "minutes_body"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="approve_request",
        kind="write",
        allowed_actor_kinds=("internal",),
        required_capabilities=("budget_approver",),
        default_shell=ToolShellSpec(
            canonical_name="approve_request",
            exposed_name="approve_request",
            description=(
                "Approve or reject a pending structured approval request (requires explicit "
                "approval authority; self-approval is forbidden)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "request_entity_id": {"type": "string", "minLength": 1},
                    "decision": {"type": "string", "enum": ["approved", "rejected"]},
                    "note": {"type": "string"},
                    "expected_version": {"type": "integer", "minimum": 1},
                },
                "required": ["request_entity_id", "decision"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="manage_group_membership",
        kind="write",
        allowed_actor_kinds=("internal",),
        required_capabilities=("group_admin",),
        default_shell=ToolShellSpec(
            canonical_name="manage_group_membership",
            exposed_name="manage_group_membership",
            description=(
                "Add or remove an actor or subgroup in an organizational group/channel via a "
                "fenced KernelCommand."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "group_id": {"type": "string", "minLength": 1},
                    "member": {"type": "string", "minLength": 1},
                    "action": {"type": "string", "enum": ["add", "remove"]},
                    "role_in_group": {"type": "string"},
                },
                "required": ["group_id", "member", "action"],
                "additionalProperties": False,
            },
        ),
    ),
)
