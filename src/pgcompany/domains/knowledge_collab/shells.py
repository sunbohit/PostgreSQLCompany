"""Layered canonical tool specs and default Agent-facing shells for ``knowledge_collab``.

Strictly separates canonical tool semantics from exposed tool names/schemas so future
``ToolShellRandomizer`` profiles (TC-P3) can swap naming and parameter conventions without
modifying any ``knowledge_collab`` business rules.
"""

from __future__ import annotations

from pgcompany.contracts.tools import CanonicalToolSpec, ToolShellSpec
from pgcompany.domains._common import make_nullable_canonical_tools

_ATTACHMENT_ITEM_SCHEMA: dict[str, object] = {
    "anyOf": [
        {"type": "string", "minLength": 1},
        {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string", "minLength": 1},
                "version": {"type": "integer", "minimum": 1},
            },
            "required": ["entity_id"],
            "additionalProperties": False,
        },
    ]
}

_RAW_CANONICAL_TOOLS: tuple[CanonicalToolSpec, ...] = (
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
                "Send an immutable email or channel thread message to resolved actors, mail "
                "groups (frozen send-time snapshot), or dynamic channels. Supports version-pinned "
                "attachments, provenance-preserving forwards, and non-granting mentions."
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
                        "items": _ATTACHMENT_ITEM_SCHEMA,
                    },
                    "reply_to_entity_id": {"type": "string"},
                    "forward_of_entity_id": {"type": "string"},
                    "mentions": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "message_id": {"type": "string"},
                    "delegated_obligation": {"type": "object"},
                    "close_obligation_id": {"type": "string"},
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
                "(rejects empty edits, forged ledger metadata, nonexistent CAS hashes, and "
                "case-insensitive path collisions)."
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
                        "items": _ATTACHMENT_ITEM_SCHEMA,
                    },
                    "structured_content": {"type": "object"},
                    "binary_sha256": {"type": "string", "minLength": 64, "maxLength": 64},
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
                "or incrementing content edit count."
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
        canonical_name="rename_document",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="rename_document",
            exposed_name="rename_document",
            description=(
                "Rename a document's title and/or path while keeping entity_id and "
                "content_edit_count unchanged."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "entity_id": {"type": "string", "minLength": 1},
                    "new_title": {"type": "string", "minLength": 1},
                    "new_path": {"type": "string", "minLength": 1},
                    "expected_version": {"type": "integer", "minimum": 1},
                },
                "required": ["entity_id"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="comment_on_document",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="comment_on_document",
            exposed_name="comment_on_document",
            description=(
                "Post an append-only comment on an authorized document. Mentioning (@) a "
                "colleague records a mention edge ONLY and NEVER grants document read access."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "target_entity_id": {"type": "string", "minLength": 1},
                    "body": {"type": "string", "minLength": 1},
                    "comment_id": {"type": "string", "minLength": 1},
                    "anchor": {"type": "object"},
                    "reply_to_comment_id": {"type": "string"},
                    "mentions": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                },
                "required": ["target_entity_id", "body"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="delete_document_comment",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="delete_document_comment",
            exposed_name="delete_document_comment",
            description=(
                "Positionally soft-delete a document comment (author or acl_admin only; "
                "never alters historical comment text in place)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "comment_id": {"type": "string", "minLength": 1},
                },
                "required": ["comment_id"],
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
                    "attachments": {
                        "type": "array",
                        "items": _ATTACHMENT_ITEM_SCHEMA,
                    },
                    "meeting_id": {"type": "string"},
                },
                "required": ["title", "attendees", "start_at", "end_at"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="cancel_meeting",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="cancel_meeting",
            exposed_name="cancel_meeting",
            description=(
                "Cancel a future scheduled meeting and atomically release its resource "
                "reservations while preserving historical audit records."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "meeting_id": {"type": "string", "minLength": 1},
                    "reason": {"type": "string"},
                },
                "required": ["meeting_id"],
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
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["meeting_id", "minutes_body"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="publish_meeting_transcript",
        kind="write",
        allowed_actor_kinds=("internal", "system"),
        default_shell=ToolShellSpec(
            canonical_name="publish_meeting_transcript",
            exposed_name="publish_meeting_transcript",
            description=(
                "Publish an independent Stage-3 immutable meeting transcript (available_at "
                "strictly >= meeting end_at; enforces attendee speakers and physical speech rate)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "meeting_id": {"type": "string", "minLength": 1},
                    "transcript_body": {"type": "string", "minLength": 1},
                    "turns": {"type": "array", "items": {"type": "object"}},
                    "transcript_title": {"type": "string"},
                    "transcript_available_at": {"type": "string"},
                    "transcript_entity_id": {"type": "string"},
                    "generation_mode": {
                        "type": "string",
                        "enum": ["single_batch", "stepwise"],
                    },
                },
                "required": ["meeting_id"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="record_venue_action",
        kind="long_action",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="record_venue_action",
            exposed_name="record_venue_action",
            description=(
                "Execute a controlled non-digital venue action (phone call, in-person meeting, "
                "site visit, or field inspection): enforces eligibility and [start_at, end_at) "
                "reservations, leaving a participant-only audit receipt (never a public message)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "venue_kind": {
                        "type": "string",
                        "enum": ["phone_call", "in_person", "site_visit", "field_inspection"],
                    },
                    "location": {"type": "string", "minLength": 1},
                    "location_resource_id": {"type": "string"},
                    "participants": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "start_at": {"type": "string", "minLength": 1},
                    "end_at": {"type": "string", "minLength": 1},
                    "outcome_summary": {"type": "string", "minLength": 1},
                    "title": {"type": "string"},
                    "referenced_entity_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "venue_receipt_id": {"type": "string"},
                },
                "required": ["venue_kind", "location", "start_at", "end_at", "outcome_summary"],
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
                    "close_obligation_id": {"type": "string"},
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
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["group_id", "member", "action"],
                "additionalProperties": False,
            },
        ),
    ),
)

CANONICAL_TOOLS: tuple[CanonicalToolSpec, ...] = make_nullable_canonical_tools(_RAW_CANONICAL_TOOLS)
