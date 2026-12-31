"""Layered canonical tool specs and default Agent-facing shells for ``software_eng`` (TC-17).

Completely independent from ``knowledge_collab``: demonstrates zero kernel coupling and full
``ToolShellProfile`` / ``ToolShellRandomizer`` readiness.
"""

from __future__ import annotations

from pgcompany.contracts.tools import CanonicalToolSpec, ToolShellSpec
from pgcompany.domains._common import make_nullable_canonical_tools

_RAW_CANONICAL_TOOLS: tuple[CanonicalToolSpec, ...] = (
    CanonicalToolSpec(
        canonical_name="read_record",
        kind="read",
        allowed_actor_kinds=("internal", "external"),
        default_shell=ToolShellSpec(
            canonical_name="read_record",
            exposed_name="read_record",
            description="Read a single engineering record visible to the current actor.",
            parameters_schema={
                "type": "object",
                "properties": {"entity_id": {"type": "string", "minLength": 1}},
                "required": ["entity_id"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="create_issue",
        kind="write",
        allowed_actor_kinds=("internal", "external"),
        default_shell=ToolShellSpec(
            canonical_name="create_issue",
            exposed_name="create_issue",
            description=(
                "Create a tracked engineering issue or embargoed security vulnerability report "
                "(external reporters can file restricted reports without gaining @internal ACL)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "issue_id": {"type": "string"},
                    "title": {"type": "string", "minLength": 1},
                    "body": {"type": "string", "minLength": 1},
                    "severity": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                    },
                    "is_security": {"type": "boolean"},
                    "space_id": {"type": "string"},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "container", "custom"],
                    },
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "assignee": {"type": "string"},
                    "obligation_id": {"type": "string"},
                    "due_at": {"type": "string"},
                    "create_obligation": {"type": "boolean"},
                },
                "required": ["title", "body"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="disclose_issue",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="disclose_issue",
            exposed_name="disclose_issue",
            description=(
                "Update ACL visibility on an issue (e.g. disclose an embargoed SecOps "
                "vulnerability or re-restrict access) without modifying issue body."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "issue_id": {"type": "string", "minLength": 1},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "container", "custom"],
                    },
                    "space_id": {"type": "string"},
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "expected_version": {"type": "integer", "minimum": 1},
                },
                "required": ["issue_id", "visibility"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="open_pull_request",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="open_pull_request",
            exposed_name="open_pull_request",
            description=(
                "Open or update a pull request with optimistic locking; pushing a new head_sha "
                "invalidates prior approvals and rejects empty edits."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "pr_id": {"type": "string", "minLength": 1},
                    "title": {"type": "string", "minLength": 1},
                    "body": {"type": "string", "minLength": 1},
                    "source_branch": {"type": "string", "minLength": 1},
                    "target_branch": {"type": "string", "minLength": 1},
                    "head_sha": {"type": "string", "minLength": 1},
                    "linked_issue_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "required_approvals": {"type": "integer", "minimum": 1},
                    "space_id": {"type": "string"},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "container", "custom"],
                    },
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "expected_version": {"type": "integer", "minimum": 0},
                },
                "required": ["pr_id", "title", "body", "source_branch", "head_sha"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="submit_code_review",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="submit_code_review",
            exposed_name="submit_code_review",
            description=(
                "Submit an immutable code review for an open pull request "
                "(PR authors are strictly forbidden from reviewing or self-approving their own PR)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "pr_id": {"type": "string", "minLength": 1},
                    "decision": {
                        "type": "string",
                        "enum": ["approved", "changes_requested", "commented"],
                    },
                    "body": {"type": "string", "minLength": 1},
                    "review_id": {"type": "string"},
                    "expected_pr_version": {"type": "integer", "minimum": 1},
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["pr_id", "decision", "body"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="merge_pull_request",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="merge_pull_request",
            exposed_name="merge_pull_request",
            description=(
                "Atomically merge an approved pull request and close its linked open issues "
                "(requires non-author approval)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "pr_id": {"type": "string", "minLength": 1},
                    "merge_note": {"type": "string"},
                    "expected_pr_version": {"type": "integer", "minimum": 1},
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["pr_id"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="create_release",
        kind="write",
        allowed_actor_kinds=("internal",),
        required_capabilities=("release_manager",),
        default_shell=ToolShellSpec(
            canonical_name="create_release",
            exposed_name="create_release",
            description=(
                "Publish a release referencing approved & merged pull requests, optionally "
                "reserving an exclusive [deploy_start_at, deploy_end_at) environment window."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "release_id": {"type": "string", "minLength": 1},
                    "release_tag": {"type": "string", "minLength": 1},
                    "environment": {
                        "type": "string",
                        "enum": ["staging", "production"],
                    },
                    "pr_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "minItems": 1,
                    },
                    "notes": {"type": "string"},
                    "deploy_start_at": {"type": "string"},
                    "deploy_end_at": {"type": "string"},
                    "binary_sha256": {"type": "string"},
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["release_id", "release_tag", "pr_ids"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="schedule_oncall_shift",
        kind="long_action",
        allowed_actor_kinds=("internal",),
        required_capabilities=("oncall_scheduler",),
        default_shell=ToolShellSpec(
            canonical_name="schedule_oncall_shift",
            exposed_name="schedule_oncall_shift",
            description=(
                "Reserve an exclusive half-open [start_at, end_at) on-call shift for an internal "
                "engineer and rotation (returns status='scheduled')."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "shift_id": {"type": "string"},
                    "rotation_id": {"type": "string", "minLength": 1},
                    "assignee": {"type": "string", "minLength": 1},
                    "start_at": {"type": "string", "minLength": 1},
                    "end_at": {"type": "string", "minLength": 1},
                    "handoff_notes": {"type": "string"},
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["rotation_id", "assignee", "start_at", "end_at"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="cancel_oncall_shift",
        kind="write",
        allowed_actor_kinds=("internal",),
        required_capabilities=("oncall_scheduler",),
        default_shell=ToolShellSpec(
            canonical_name="cancel_oncall_shift",
            exposed_name="cancel_oncall_shift",
            description=(
                "Cancel a future scheduled on-call shift and release its [start_at, end_at) "
                "reservations so the window can be re-assigned."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "shift_id": {"type": "string", "minLength": 1},
                    "reason": {"type": "string"},
                },
                "required": ["shift_id"],
                "additionalProperties": False,
            },
        ),
    ),
)

CANONICAL_TOOLS: tuple[CanonicalToolSpec, ...] = make_nullable_canonical_tools(_RAW_CANONICAL_TOOLS)
