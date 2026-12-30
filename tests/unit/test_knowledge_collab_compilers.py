"""Fast offline unit tests exercising all 8 knowledge_collab compilers via FakeCompileContext."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from pgcompany.contracts.kernel import OriginKind
from pgcompany.contracts.observation import (
    NEUTRAL_UNAVAILABLE_MESSAGE,
    ObservedAttachment,
    ObservedRecord,
)
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_EMPTY_EDIT_REFUSED,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_NO_ACL_CHANGE,
    ERR_PATH_CASE_CONFLICT,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ERR_UNKNOWN_TOOL,
    ActorIdentity,
    AuthorizedEntityHead,
    GroupInfo,
    ObligationSnapshot,
    RecipientCandidate,
    RecipientResolution,
)
from pgcompany.domains.knowledge_collab import KnowledgeCollabPack

T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
T1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
T1530 = datetime(2026, 9, 15, 15, 30, tzinfo=UTC)


@dataclass
class FakeCompileContext:
    """Pure in-memory implementation of ``ToolCompileContext`` for fast deterministic unit tests."""

    actor: ActorIdentity
    company_id: uuid.UUID = field(default_factory=uuid.uuid4)
    command_id: str = "unit-cmd-1"
    worker_epoch: int = 1
    observed_seq: int = 5
    as_of: datetime = T1400
    origin_kind: OriginKind = "actor"
    recipients: dict[str, RecipientResolution] = field(default_factory=dict)
    readable_records: dict[str, ObservedRecord] = field(default_factory=dict)
    heads: dict[str, AuthorizedEntityHead] = field(default_factory=dict)
    existing_ids: set[str] = field(default_factory=set)
    path_conflicts: set[tuple[str | None, str]] = field(default_factory=set)
    groups: dict[str, GroupInfo] = field(default_factory=dict)
    memberships: set[tuple[str, str]] = field(default_factory=set)
    actor_tokens: dict[str, int] = field(default_factory=dict)
    internal_token: int | None = 1
    mail_group_tokens: dict[str, tuple[int, ...]] = field(default_factory=dict)
    obligations: dict[str, ObligationSnapshot] = field(default_factory=dict)
    existing_blobs: set[str] = field(default_factory=set)
    actor_identities: dict[str, ActorIdentity] = field(default_factory=dict)

    def resolve_recipient(self, ref: str) -> RecipientResolution:
        return self.recipients.get(ref, RecipientResolution(status="not_found", query=ref))

    def read_authorized_entity(self, entity_id: str) -> ObservedRecord | None:
        return self.readable_records.get(entity_id)

    def fetch_authorized_entity_head(self, entity_id: str) -> AuthorizedEntityHead | None:
        return self.heads.get(entity_id)

    def entity_exists_any_version(self, entity_id: str) -> bool:
        return entity_id in self.existing_ids or entity_id in self.heads

    def has_case_insensitive_path_conflict(
        self,
        path: str,
        *,
        exclude_entity_id: str | None = None,
        parent_entity_id: str | None = None,
    ) -> bool:
        _ = exclude_entity_id
        return (parent_entity_id, path.lower()) in self.path_conflicts

    def get_group_info(self, group_id: str) -> GroupInfo | None:
        return self.groups.get(group_id)

    def is_actor_in_group(self, actor_id: str, group_id: str) -> bool:
        return (actor_id, group_id) in self.memberships

    def get_actor_token(self, actor_id: str) -> int | None:
        return self.actor_tokens.get(actor_id)

    def get_internal_token(self) -> int | None:
        return self.internal_token

    def freeze_mail_group_tokens(self, group_id: str) -> tuple[int, ...]:
        return self.mail_group_tokens.get(group_id, ())

    def fetch_obligation(self, obligation_id: str) -> ObligationSnapshot | None:
        return self.obligations.get(obligation_id)

    def blob_exists(self, binary_sha256: str) -> bool:
        return binary_sha256 in self.existing_blobs

    def fetch_actor_identity(self, actor_id: str) -> ActorIdentity | None:
        if actor_id == self.actor.actor_id:
            return self.actor
        return self.actor_identities.get(actor_id)

    def list_child_entity_heads(
        self,
        parent_entity_id: str,
        *,
        entity_types: Sequence[str] | None = None,
    ) -> tuple[AuthorizedEntityHead, ...]:
        allowed = set(entity_types) if entity_types is not None else None
        return tuple(
            h
            for h in sorted(self.heads.values(), key=lambda x: x.entity_id)
            if h.parent_entity_id == parent_entity_id
            and (allowed is None or h.entity_type in allowed)
        )


def _base_ctx(
    *,
    actor_id: str = "actor:maya",
    actor_kind: Any = "internal",
    profile: dict[str, Any] | None = None,
    as_of: datetime = T1400,
) -> FakeCompileContext:
    wid = uuid.uuid4()
    actor = ActorIdentity(
        company_id=wid,
        actor_id=actor_id,
        actor_kind=actor_kind,
        display_name="Test Actor",
        role_title="Role",
        timezone="UTC",
        profile=profile or {},
    )
    space = GroupInfo(wid, "space:meridian", "space", "Project Meridian", 10, {})
    ext_grp = GroupInfo(
        wid, "channel:partner", "channel", "Partner Room", 11, {"allow_external": True}
    )
    mail_grp = GroupInfo(wid, "mail:team", "mail_group", "Team List", None, {})
    return FakeCompileContext(
        company_id=wid,
        actor=actor,
        as_of=as_of,
        actor_tokens={"actor:maya": 2, "actor:daniel": 3, "actor:helena": 4, "actor:system": 5},
        groups={
            "space:meridian": space,
            "channel:partner": ext_grp,
            "mail:team": mail_grp,
        },
        memberships={("actor:maya", "space:meridian")},
        mail_group_tokens={"mail:team": (2, 3)},
        recipients={
            "actor:daniel": RecipientResolution(
                "resolved",
                "actor:daniel",
                RecipientCandidate("actor:daniel", "actor", "Daniel", "internal"),
            ),
            "actor:ext_claire": RecipientResolution(
                "resolved",
                "actor:ext_claire",
                RecipientCandidate("actor:ext_claire", "actor", "Claire", "external"),
            ),
            "space:meridian": RecipientResolution(
                "resolved",
                "space:meridian",
                RecipientCandidate("space:meridian", "space", "Project Meridian"),
            ),
            "mail:team": RecipientResolution(
                "resolved", "mail:team", RecipientCandidate("mail:team", "mail_group", "Team List")
            ),
            "Alex": RecipientResolution("ambiguous", "Alex", ambiguous_count=2),
        },
    )


def test_unknown_tool_and_read_record_branches() -> None:
    pack = KnowledgeCollabPack()
    ctx = _base_ctx()

    assert pack.compile_tool(ctx, "no_such_tool", {}).error_code == ERR_UNKNOWN_TOOL
    assert (
        pack.compile_tool(ctx, "read_record", {"entity_id": "  "}).error_code
        == ERR_INVALID_ARGUMENTS
    )

    denied = pack.compile_tool(ctx, "read_record", {"entity_id": "doc:secret"})
    assert denied.kind == "rejected"
    assert denied.error_code == ERR_RESOURCE_UNAVAILABLE
    assert denied.error_message == NEUTRAL_UNAVAILABLE_MESSAGE
    assert denied.is_measurable_act is False

    ctx.readable_records["doc:1"] = ObservedRecord(
        entity_id="doc:1",
        version=2,
        entity_type="document",
        title="Plan",
        body_text="Body",
        summary_snippet="Body",
        parent_entity_id="space:meridian",
        parent_title="Project Meridian",
        occurred_at=T1400,
        available_at=T1400,
        effective_time=T1500,
        commit_seq=4,
        actor_id="actor:maya",
        binary_sha256=None,
        metadata={"path": "/Plan.md"},
        attachments=(
            ObservedAttachment(
                entity_id="doc:att",
                version=1,
                entity_type="document",
                title="Att",
                binary_sha256=None,
            ),
        ),
    )
    ok = pack.compile_tool(ctx, "read_record", {"entity_id": "doc:1"})
    assert ok.kind == "read_result" and ok.read_result is not None
    assert ok.read_result["effective_time"] == T1500.isoformat()
    assert ok.read_result["attachments"][0]["entity_id"] == "doc:att"


def test_send_message_argument_delegation_and_oracle_branches() -> None:
    pack = KnowledgeCollabPack()
    ctx = _base_ctx()

    assert pack.compile_tool(ctx, "send_message", {"body": ""}).error_code == ERR_INVALID_ARGUMENTS
    assert (
        pack.compile_tool(ctx, "send_message", {"body": "hi", "subject": 123}).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(ctx, "send_message", {"body": "hi", "message_kind": "sms"}).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx, "send_message", {"body": "hi", "recipients": "actor:daniel"}
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(ctx, "send_message", {"body": "hi"}).error_code == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx, "send_message", {"body": "hi", "recipients": ["actor:daniel"], "message_id": " "}
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Private existing message_id -> neutral RESOURCE_UNAVAILABLE (NO existence oracle!)
    ctx.existing_ids.add("msg:private_other")
    priv_collision = pack.compile_tool(
        ctx,
        "send_message",
        {"body": "hi", "recipients": ["actor:daniel"], "message_id": "msg:private_other"},
    )
    assert priv_collision.error_code == ERR_RESOURCE_UNAVAILABLE
    assert priv_collision.error_message == NEUTRAL_UNAVAILABLE_MESSAGE

    # Delegated obligation error branches + valid aware due_at
    for bad_deleg, code in [
        ("not-a-dict", ERR_INVALID_ARGUMENTS),
        ({"obligation_id": "ob:1"}, ERR_INVALID_ARGUMENTS),
        ({"obligation_id": "ob:1", "owner_id": "Alex"}, ERR_AMBIGUOUS_RECIPIENT),
        ({"obligation_id": "ob:1", "owner_id": "mail:team"}, ERR_RECIPIENT_NOT_FOUND),
        (
            {"obligation_id": "ob:1", "owner_id": "actor:daniel", "due_at": "2026-09-15T15:00:00"},
            ERR_INVALID_ARGUMENTS,
        ),
    ]:
        res = pack.compile_tool(
            ctx,
            "send_message",
            {
                "body": "Please handle",
                "recipients": ["actor:daniel"],
                "delegated_obligation": bad_deleg,
            },
        )
        assert res.error_code == code

    # Dynamic container as recipient + valid delegated_obligation with aware due_at
    good = pack.compile_tool(
        ctx,
        "send_message",
        {
            "body": "Posted in space",
            "recipients": ["space:meridian"],
            "delegated_obligation": {
                "obligation_id": "ob:2",
                "owner_id": "actor:daniel",
                "due_at": T1500.isoformat(),
                "required_artifact": "doc:plan",
            },
        },
    )
    assert good.kind == "command" and good.command is not None
    assert good.command.entity_writes[0].parent_entity_id == "space:meridian"
    assert good.command.entity_writes[0].parent_title == "Project Meridian"
    assert len(good.command.obligation_writes) == 1


def test_publish_document_visibility_metadata_sanitization_and_parent_title_preservation() -> None:
    pack = KnowledgeCollabPack()
    ctx = _base_ctx()

    # Container visibility without space_id, unknown container, non-member, invalid visibility
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {"entity_id": "doc:c1", "title": "T", "body": "B", "visibility": "container"},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {
                "entity_id": "doc:c1",
                "title": "T",
                "body": "B",
                "visibility": "container",
                "space_id": "channel:partner",  # Maya not a member
            },
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {"entity_id": "doc:c1", "title": "T", "body": "B", "visibility": "custom"},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {"entity_id": "doc:c1", "title": "T", "body": "B", "visibility": "public_internet"},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    # bool expected_version must fail (Python bool is subclass of int!)
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {"entity_id": "doc:c1", "title": "T", "body": "B", "expected_version": True},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    # Bad metadata / empty path / missing attachment / path conflict
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {"entity_id": "doc:c1", "title": "T", "body": "B", "metadata": "bad"},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {"entity_id": "doc:c1", "title": "T", "body": "B", "path": "   "},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {"entity_id": "doc:c1", "title": "T", "body": "B", "attachments": ["doc:missing"]},
        ).error_code
        == ERR_ATTACHMENT_UNAVAILABLE
    )

    ctx.path_conflicts.add(("space:meridian", "/plan.md"))
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {
                "entity_id": "doc:c1",
                "title": "T",
                "body": "B",
                "space_id": "space:meridian",
                "path": "/Plan.md",
            },
        ).error_code
        == ERR_PATH_CASE_CONFLICT
    )

    # Valid container create strips spoofable keys inside metadata & sets parent_title
    ctx.readable_records["doc:ref"] = ObservedRecord(
        "doc:ref",
        1,
        "document",
        "Ref",
        "R",
        "R",
        None,
        "",
        T1400,
        T1400,
        None,
        1,
        "actor:maya",
        None,
        {},
        (),
    )
    created = pack.compile_tool(
        ctx,
        "publish_document",
        {
            "entity_id": "doc:c2",
            "title": "T",
            "body": "B",
            "space_id": "space:meridian",
            "visibility": "container",
            "attachments": ["doc:ref"],
            "metadata": {"tag": "q3", "actor_id": "actor:helena", "origin_kind": "system"},
        },
    )
    assert created.kind == "command" and created.command is not None
    ew = created.command.entity_writes[0]
    assert ew.parent_title == "Project Meridian"
    assert ew.metadata["custom_metadata"] == {"tag": "q3"}
    assert "actor_id" not in ew.metadata and "origin_kind" not in ew.metadata
    assert ew.metadata["revision_kind"] == "create"
    assert ew.metadata["content_edit_count"] == 1
    assert ew.metadata["attachment_refs"][0]["entity_id"] == "doc:ref"
    assert ew.metadata["attachment_refs"][0]["version"] == 1
    assert len(created.command.edge_writes) == 1

    # Editing existing doc without visibility preserves head.parent_title!
    ctx.heads["doc:c2"] = AuthorizedEntityHead(
        entity_id="doc:c2",
        version=1,
        entity_type="document",
        parent_entity_id="space:meridian",
        parent_title="Project Meridian",
        title="T",
        body_text="B",
        metadata=dict(ew.metadata),
        acl_tokens=(2, 10),
        content_sha256=ew.content_sha256(),
        available_at=T1400,
        binary_sha256=None,
        actor_id="actor:maya",
    )
    assert (
        pack.compile_tool(
            ctx, "publish_document", {"entity_id": "doc:c2", "title": "T", "body": "B"}
        ).error_code
        == ERR_EMPTY_EDIT_REFUSED
    )
    edited = pack.compile_tool(
        ctx, "publish_document", {"entity_id": "doc:c2", "title": "T", "body": "B v2"}
    )
    assert edited.kind == "command" and edited.command is not None
    assert edited.command.entity_writes[0].parent_title == "Project Meridian"

    # Closing an already-done obligation -> ERR_INVALID_ARGUMENTS
    ctx.obligations["ob:done"] = ObligationSnapshot(
        "ob:done", "actor:maya", "actor:daniel", "msg:1", "task", "done", None, None, 2, None
    )
    assert (
        pack.compile_tool(
            ctx,
            "publish_document",
            {"entity_id": "doc:c2", "title": "T", "body": "B v3", "close_obligation_id": "ob:done"},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Pure ACL update preserves parent_title and rejects unchanged tokens with NO_ACL_CHANGE
    acl_noop = pack.compile_tool(
        ctx,
        "update_document_acl",
        {"entity_id": "doc:c2", "visibility": "container", "space_id": "space:meridian"},
    )
    assert acl_noop.error_code == ERR_NO_ACL_CHANGE

    acl_ok = pack.compile_tool(
        ctx,
        "update_document_acl",
        {"entity_id": "doc:c2", "visibility": "private"},
    )
    assert acl_ok.kind == "command" and acl_ok.command is not None
    assert acl_ok.command.entity_writes[0].parent_title == "Project Meridian"


def test_meeting_approval_and_group_compiler_edge_branches() -> None:
    pack = KnowledgeCollabPack()
    ctx = _base_ctx(
        actor_id="actor:helena", profile={"capabilities": ["budget_approver", "group_admin"]}
    )

    # schedule_meeting: naive ISO, non-actor attendee, private meeting_id neutral denial
    assert (
        pack.compile_tool(
            ctx,
            "schedule_meeting",
            {
                "title": "M",
                "attendees": ["actor:daniel"],
                "start_at": "2026-09-15T15:00:00",
                "end_at": T1530.isoformat(),
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx,
            "schedule_meeting",
            {
                "title": "M",
                "attendees": ["mail:team"],
                "start_at": T1500.isoformat(),
                "end_at": T1530.isoformat(),
            },
        ).error_code
        == ERR_RECIPIENT_NOT_FOUND
    )
    ctx.existing_ids.add("mtg:secret")
    mtg_priv = pack.compile_tool(
        ctx,
        "schedule_meeting",
        {
            "meeting_id": "mtg:secret",
            "title": "M",
            "attendees": ["actor:daniel"],
            "start_at": T1500.isoformat(),
            "end_at": T1530.isoformat(),
        },
    )
    assert mtg_priv.error_code == ERR_RESOURCE_UNAVAILABLE
    assert mtg_priv.error_message == NEUTRAL_UNAVAILABLE_MESSAGE

    # complete_meeting by actor_kind='system' + minutes_available_at < as_of rejection
    sys_ctx = _base_ctx(actor_id="actor:system", actor_kind="system", as_of=T1530)
    sys_ctx.heads["mtg:1"] = AuthorizedEntityHead(
        "mtg:1",
        1,
        "meeting",
        None,
        "",
        "Review",
        "Agenda",
        {"status": "scheduled", "end_at": T1530.isoformat()},
        (2, 4),
        "0" * 64,
        T1400,
        None,
        "actor:kenji",
    )
    assert (
        pack.compile_tool(
            sys_ctx,
            "complete_meeting",
            {
                "meeting_id": "mtg:1",
                "minutes_body": "Notes",
                "minutes_available_at": (T1530 - timedelta(minutes=5)).isoformat(),
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    sys_ok = pack.compile_tool(
        sys_ctx, "complete_meeting", {"meeting_id": "mtg:1", "minutes_body": "System notes."}
    )
    assert sys_ok.kind == "command" and sys_ok.command is not None
    assert sys_ok.command.actor_kind == "system"

    # approve_request: decision='rejected', non-approval entity, requester_id anti-self-approval
    ctx.heads["doc:not_req"] = AuthorizedEntityHead(
        "doc:not_req",
        1,
        "document",
        None,
        "",
        "D",
        "B",
        {},
        (1,),
        "0" * 64,
        T1400,
        None,
        "actor:maya",
    )
    assert (
        pack.compile_tool(
            ctx,
            "approve_request",
            {"request_entity_id": "doc:not_req", "decision": "approved"},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    # Request authored by Helena originally (requester_id='actor:helena'), revised v2 by Priya!
    ctx.heads["req:reworked"] = AuthorizedEntityHead(
        "req:reworked",
        2,
        "approval_request",
        None,
        "",
        "Travel",
        "$2,000",
        {"status": "pending", "requester_id": "actor:helena"},
        (1,),
        "0" * 64,
        T1400,
        None,
        "actor:priya",
    )
    assert (
        pack.compile_tool(
            ctx,
            "approve_request",
            {"request_entity_id": "req:reworked", "decision": "approved"},
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    # Valid decision='rejected' path
    ctx.heads["req:reject_me"] = AuthorizedEntityHead(
        "req:reject_me",
        1,
        "approval_request",
        None,
        "",
        "Over-cap",
        "$300,000",
        {"status": "pending", "requester_id": "actor:priya"},
        (1,),
        "0" * 64,
        T1400,
        None,
        "actor:priya",
    )
    rej_ok = pack.compile_tool(
        ctx,
        "approve_request",
        {"request_entity_id": "req:reject_me", "decision": "rejected", "note": "Exceeds cap"},
    )
    assert rej_ok.kind == "command" and rej_ok.extra_result["decision"] == "rejected"

    # manage_group_membership: external allowed when group.rules['allow_external'] is True
    ext_ok = pack.compile_tool(
        ctx,
        "manage_group_membership",
        {"group_id": "channel:partner", "member": "actor:ext_claire", "action": "add"},
    )
    assert ext_ok.kind == "command" and ext_ok.command is not None
    assert ext_ok.command.group_membership_writes[0].member_id == "actor:ext_claire"
    assert (
        pack.compile_tool(
            ctx,
            "manage_group_membership",
            {"group_id": "space:meridian", "member": "actor:ext_claire", "action": "add"},
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    assert (
        pack.compile_tool(
            ctx,
            "manage_group_membership",
            {"group_id": "space:meridian", "member": "actor:daniel", "action": "promote"},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Readable existing message_id still returns IMMUTABLE_ENTITY (not hidden)
    ctx.existing_ids.add("msg:known")
    ctx.readable_records["msg:known"] = ObservedRecord(
        "msg:known",
        1,
        "message",
        "S",
        "B",
        "B",
        None,
        "",
        T1400,
        T1400,
        None,
        1,
        "actor:helena",
        None,
        {},
        (),
    )
    assert (
        pack.compile_tool(
            ctx,
            "send_message",
            {"message_id": "msg:known", "recipients": ["actor:daniel"], "body": "dup"},
        ).error_code
        == ERR_IMMUTABLE_ENTITY
    )
