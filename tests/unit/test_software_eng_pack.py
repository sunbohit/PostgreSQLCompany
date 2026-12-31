"""Offline unit tests for TC-17 ``software_eng`` DomainPack (all 9 compilers & invariants)."""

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
from pgcompany.domains import SoftwareEngPack, build_default_registry

T0800 = datetime(2026, 10, 1, 8, 0, tzinfo=UTC)
T1000 = datetime(2026, 10, 1, 10, 0, tzinfo=UTC)
T1600 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)


@dataclass
class _FakeEngCtx:
    actor: ActorIdentity
    company_id: uuid.UUID = field(default_factory=uuid.uuid4)
    command_id: str = "eng-cmd-1"
    worker_epoch: int = 1
    observed_seq: int = 3
    as_of: datetime = T0800
    origin_kind: OriginKind = "actor"
    recipients: dict[str, RecipientResolution] = field(default_factory=dict)
    readable_records: dict[str, ObservedRecord] = field(default_factory=dict)
    heads: dict[str, AuthorizedEntityHead] = field(default_factory=dict)
    existing_ids: set[str] = field(default_factory=set)
    groups: dict[str, GroupInfo] = field(default_factory=dict)
    memberships: set[tuple[str, str]] = field(default_factory=set)
    actor_tokens: dict[str, int] = field(default_factory=dict)
    internal_token: int | None = 1
    obligations: dict[str, ObligationSnapshot] = field(default_factory=dict)
    blobs: set[str] = field(default_factory=set)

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
        _ = (path, exclude_entity_id, parent_entity_id)
        return False

    def get_group_info(self, group_id: str) -> GroupInfo | None:
        return self.groups.get(group_id)

    def is_actor_in_group(self, actor_id: str, group_id: str) -> bool:
        return (actor_id, group_id) in self.memberships

    def get_actor_token(self, actor_id: str) -> int | None:
        return self.actor_tokens.get(actor_id)

    def get_internal_token(self) -> int | None:
        return self.internal_token

    def freeze_mail_group_tokens(self, group_id: str) -> tuple[int, ...]:
        _ = group_id
        return ()

    def fetch_obligation(self, obligation_id: str) -> ObligationSnapshot | None:
        return self.obligations.get(obligation_id)

    def blob_exists(self, binary_sha256: str) -> bool:
        return binary_sha256 in self.blobs

    def fetch_actor_identity(self, actor_id: str) -> ActorIdentity | None:
        if actor_id == self.actor.actor_id:
            return self.actor
        return None

    def list_child_entity_heads(
        self,
        parent_entity_id: str,
        *,
        entity_types: Sequence[str] | None = None,
    ) -> tuple[AuthorizedEntityHead, ...]:
        _ = parent_entity_id, entity_types
        return ()


def _ctx(
    actor_id: str = "actor:alice",
    actor_kind: Any = "internal",
    caps: list[str] | None = None,
    as_of: datetime = T0800,
) -> _FakeEngCtx:
    wid = uuid.uuid4()
    actor = ActorIdentity(
        wid,
        actor_id,
        actor_kind,
        actor_id,
        "Engineer",
        "UTC",
        {"capabilities": caps or []},
    )
    secops = GroupInfo(wid, "space:secops", "space", "SecOps", 20, {"allow_external_reports": True})
    core = GroupInfo(wid, "team:core", "team", "Core Eng", 21, {})
    return _FakeEngCtx(
        company_id=wid,
        actor=actor,
        as_of=as_of,
        actor_tokens={
            "actor:alice": 2,
            "actor:bob": 3,
            "actor:carol": 4,
            "actor:ext_researcher": 5,
        },
        groups={"space:secops": secops, "team:core": core},
        memberships={("actor:alice", "team:core"), ("actor:carol", "space:secops")},
        recipients={
            "actor:alice": RecipientResolution(
                "resolved",
                "actor:alice",
                RecipientCandidate("actor:alice", "actor", "Alice", "internal"),
            ),
            "actor:bob": RecipientResolution(
                "resolved", "actor:bob", RecipientCandidate("actor:bob", "actor", "Bob", "internal")
            ),
            "actor:ext_researcher": RecipientResolution(
                "resolved",
                "actor:ext_researcher",
                RecipientCandidate("actor:ext_researcher", "actor", "Ext", "external"),
            ),
            "Sam": RecipientResolution("ambiguous", "Sam", ambiguous_count=2),
        },
    )


def test_software_eng_visible_tools_per_role_and_unknown_tool() -> None:
    reg = build_default_registry()
    wid = uuid.uuid4()
    dev = ActorIdentity(wid, "actor:alice", "internal", "Alice", "SWE", "UTC", {})
    rel_mgr = ActorIdentity(
        wid,
        "actor:carol",
        "internal",
        "Carol",
        "Release Manager",
        "UTC",
        {"capabilities": ["release_manager", "oncall_scheduler"]},
    )
    ext = ActorIdentity(wid, "actor:ext", "external", "Researcher", "External", "UTC", {})

    dev_tools = [s.exposed_name for s in reg.list_visible_tools("software_eng", dev)]
    mgr_tools = [s.exposed_name for s in reg.list_visible_tools("software_eng", rel_mgr)]
    ext_tools = [s.exposed_name for s in reg.list_visible_tools("software_eng", ext)]

    assert dev_tools == [
        "create_issue",
        "disclose_issue",
        "merge_pull_request",
        "open_pull_request",
        "read_record",
        "submit_code_review",
    ]
    assert set(mgr_tools) == set(dev_tools) | {
        "create_release",
        "schedule_oncall_shift",
        "cancel_oncall_shift",
    }
    assert ext_tools == ["create_issue", "read_record"]

    pack = SoftwareEngPack()
    assert pack.compile_tool(_ctx(), "not_a_tool", {}).error_code == ERR_UNKNOWN_TOOL


def test_issue_external_secops_filing_and_disclosure_rules() -> None:
    pack = SoftwareEngPack()

    # External security researcher cannot file @internal, CAN file into space:secops
    ext_ctx = _ctx("actor:ext_researcher", actor_kind="external")
    assert (
        pack.compile_tool(
            ext_ctx,
            "create_issue",
            {"issue_id": "issue:cve-1", "title": "XSS", "body": "PoC", "visibility": "internal"},
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    filed = pack.compile_tool(
        ext_ctx,
        "create_issue",
        {
            "issue_id": "issue:cve-1",
            "title": "Auth Bypass",
            "body": "Embargoed PoC",
            "severity": "critical",
            "is_security": True,
            "space_id": "space:secops",
            "visibility": "container",
            "assignee": "actor:bob",
        },
    )
    assert filed.kind == "command" and filed.command is not None
    ew = filed.command.entity_writes[0]
    assert ew.acl_tokens == (5, 20)  # researcher + space:secops, NO @internal (1)!
    assert len(filed.command.obligation_writes) == 1

    # Ambiguous assignee & invalid severity rejected
    assert (
        pack.compile_tool(
            _ctx(), "create_issue", {"title": "Bug", "body": "B", "assignee": "Sam"}
        ).error_code
        == ERR_AMBIGUOUS_RECIPIENT
    )
    assert (
        pack.compile_tool(
            _ctx(), "create_issue", {"title": "Bug", "body": "B", "severity": "p0"}
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Disclose issue: unauthorized non-secops fails; secops_admin succeeds & skips empty-edit check
    bob_ctx = _ctx("actor:bob")
    cve_head = AuthorizedEntityHead(
        "issue:cve-1",
        1,
        "issue",
        "space:secops",
        "SecOps",
        "Auth Bypass",
        "Embargoed PoC",
        {"status": "open", "reporter_id": "actor:ext_researcher", "is_security": True},
        (5, 20),
        ew.content_sha256(),
        T0800,
        None,
        "actor:ext_researcher",
    )
    bob_ctx.heads["issue:cve-1"] = cve_head
    assert (
        pack.compile_tool(
            bob_ctx, "disclose_issue", {"issue_id": "issue:cve-1", "visibility": "internal"}
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )

    carol_ctx = _ctx("actor:carol", caps=["secops_admin"])
    carol_ctx.heads["issue:cve-1"] = cve_head
    disclosed = pack.compile_tool(
        carol_ctx, "disclose_issue", {"issue_id": "issue:cve-1", "visibility": "internal"}
    )
    assert disclosed.kind == "command" and disclosed.command is not None
    assert 1 in disclosed.command.entity_writes[0].acl_tokens
    assert (
        pack.compile_tool(
            carol_ctx,
            "disclose_issue",
            {"issue_id": "issue:cve-1", "visibility": "custom", "shared_with": ["actor:bob"]},
        ).kind
        == "command"
    )
    # Identical ACL rejected with NO_ACL_CHANGE
    carol_ctx.heads["issue:cve-1"] = AuthorizedEntityHead(
        **{**cve_head.__dict__, "acl_tokens": (1, 4)}
    )
    assert (
        pack.compile_tool(
            carol_ctx, "disclose_issue", {"issue_id": "issue:cve-1", "visibility": "internal"}
        ).error_code
        == ERR_NO_ACL_CHANGE
    )


def test_pr_anti_self_approval_stale_head_sha_and_atomic_merge_closes_issues() -> None:
    pack = SoftwareEngPack()
    alice = _ctx("actor:alice")
    issue_head = AuthorizedEntityHead(
        "issue:42",
        1,
        "issue",
        None,
        "",
        "Fix race",
        "Details",
        {"status": "open"},
        (1, 2),
        "0" * 64,
        T0800,
        None,
        "actor:bob",
    )
    alice.heads["issue:42"] = issue_head

    # Same source/target branch refused
    assert (
        pack.compile_tool(
            alice,
            "open_pull_request",
            {
                "pr_id": "pr:42",
                "title": "Fix",
                "body": "Body",
                "source_branch": "main",
                "target_branch": "main",
                "head_sha": "abc123",
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    opened = pack.compile_tool(
        alice,
        "open_pull_request",
        {
            "pr_id": "pr:42",
            "title": "Fix race",
            "body": "Locks rows",
            "source_branch": "fix/race",
            "head_sha": "sha-v1",
            "linked_issue_ids": ["issue:42"],
        },
    )
    assert opened.kind == "command" and opened.command is not None
    pr_ew = opened.command.entity_writes[0]
    pr_v1 = AuthorizedEntityHead(
        "pr:42",
        1,
        "pull_request",
        None,
        "",
        pr_ew.title,
        pr_ew.body_text,
        pr_ew.metadata,
        pr_ew.acl_tokens,
        pr_ew.content_sha256(),
        T0800,
        None,
        "actor:alice",
    )
    alice.heads["pr:42"] = pr_v1

    # Empty PR edit refused
    assert (
        pack.compile_tool(
            alice,
            "open_pull_request",
            {
                "pr_id": "pr:42",
                "title": "Fix race",
                "body": "Locks rows",
                "source_branch": "fix/race",
                "head_sha": "sha-v1",
                "linked_issue_ids": ["issue:42"],
            },
        ).error_code
        == ERR_EMPTY_EDIT_REFUSED
    )

    # HARD INVARIANT: PR author Alice CANNOT self-approve (even if Bob pushed a co-author commit!)
    assert (
        pack.compile_tool(
            alice,
            "submit_code_review",
            {"pr_id": "pr:42", "decision": "approved", "body": "LGTM myself"},
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    # Co-author pushed v2 (actor_id='actor:bob'), but metadata.author_id stays 'actor:alice'!
    alice.heads["pr:42"] = AuthorizedEntityHead(
        **{**pr_v1.__dict__, "version": 2, "actor_id": "actor:bob"}
    )
    assert (
        pack.compile_tool(
            alice,
            "submit_code_review",
            {"pr_id": "pr:42", "decision": "approved", "body": "Sneaky self-approve"},
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )

    # Unapproved PR cannot be merged
    assert (
        pack.compile_tool(alice, "merge_pull_request", {"pr_id": "pr:42"}).error_code
        == ERR_UNAUTHORIZED_ACTION
    )

    # Peer Bob approves -> PR becomes approved atomically with immutable code_review
    bob = _ctx("actor:bob")
    bob.heads["pr:42"] = pr_v1
    bob.heads["issue:42"] = issue_head
    rev = pack.compile_tool(
        bob,
        "submit_code_review",
        {"pr_id": "pr:42", "review_id": "rev:1", "decision": "approved", "body": "LGTM"},
    )
    assert rev.kind == "command" and rev.command is not None
    assert rev.extra_result["pr_status"] == "approved"
    assert set(rev.command.expected_versions) == {"rev:1", "pr:42"}

    # Pushing a new head_sha invalidates Bob's prior approval
    approved_pr_ew = rev.command.entity_writes[1]
    approved_head = AuthorizedEntityHead(
        "pr:42",
        2,
        "pull_request",
        None,
        "",
        approved_pr_ew.title,
        approved_pr_ew.body_text,
        approved_pr_ew.metadata,
        approved_pr_ew.acl_tokens,
        approved_pr_ew.content_sha256(),
        T0800,
        None,
        "actor:bob",
    )
    alice.heads["pr:42"] = approved_head
    pushed = pack.compile_tool(
        alice,
        "open_pull_request",
        {
            "pr_id": "pr:42",
            "title": "Fix race",
            "body": "Locks rows + extra commit",
            "source_branch": "fix/race",
            "head_sha": "sha-v2",
            "linked_issue_ids": ["issue:42"],
        },
    )
    assert pushed.kind == "command" and pushed.command is not None
    assert pushed.command.entity_writes[0].metadata["status"] == "open"
    assert pushed.command.entity_writes[0].metadata["approvals"] == []

    # Merging approved PR atomically locks & updates BOTH pr:42 AND linked issue:42!
    merged = pack.compile_tool(alice, "merge_pull_request", {"pr_id": "pr:42"})
    assert merged.kind == "command" and merged.command is not None
    assert merged.command.expected_versions == {"pr:42": 2, "issue:42": 1}
    assert merged.extra_result["closed_issue_ids"] == ["issue:42"]

    # Hardening: PR required_approvals downgrade blocked; visibility/space change blocked;
    # approver Bob editing title/body becomes contributor -> prunes Bob's approval & flips open!
    bob_edit = _ctx("actor:bob")
    bob_edit.heads["pr:42"] = AuthorizedEntityHead(
        **{
            **approved_head.__dict__,
            "metadata": {**approved_head.metadata, "required_approvals": 2},
        }
    )
    assert (
        pack.compile_tool(
            bob_edit,
            "open_pull_request",
            {
                "pr_id": "pr:42",
                "title": "Fix race",
                "body": "Lower bar",
                "source_branch": "fix/race",
                "head_sha": "sha-v1",
                "required_approvals": 1,
            },
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    assert (
        pack.compile_tool(
            bob_edit,
            "open_pull_request",
            {
                "pr_id": "pr:42",
                "title": "Fix race",
                "body": "Change vis",
                "source_branch": "fix/race",
                "head_sha": "sha-v1",
                "visibility": "private",
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    bob_edit.heads["pr:42"] = approved_head
    bob_pushed_title = pack.compile_tool(
        bob_edit,
        "open_pull_request",
        {
            "pr_id": "pr:42",
            "title": "Fix race (Bob tweaked title)",
            "body": approved_head.body_text,
            "source_branch": "fix/race",
            "head_sha": "sha-v1",  # same SHA, but Bob is now a contributor!
        },
    )
    assert bob_pushed_title.kind == "command" and bob_pushed_title.command is not None
    new_meta = bob_pushed_title.command.entity_writes[0].metadata
    assert "actor:bob" in new_meta["contributors"]
    assert new_meta["approvals"] == []
    assert new_meta["status"] == "open"

    # Raising required_approvals (1 -> 2) on approved PR also flips status back to open
    alice.heads["pr:42"] = approved_head
    raised = pack.compile_tool(
        alice,
        "open_pull_request",
        {
            "pr_id": "pr:42",
            "title": approved_head.title,
            "body": approved_head.body_text,
            "source_branch": "fix/race",
            "head_sha": "sha-v1",
            "required_approvals": 2,
        },
    )
    assert raised.kind == "command" and raised.command is not None
    assert raised.command.entity_writes[0].metadata["status"] == "open"


def test_release_gate_and_oncall_shift_schedule_cancel_rules() -> None:
    pack = SoftwareEngPack()
    carol = _ctx("actor:carol", caps=["release_manager", "oncall_scheduler"])

    # Unmerged PR blocks release
    carol.heads["pr:unmerged"] = AuthorizedEntityHead(
        "pr:unmerged",
        1,
        "pull_request",
        None,
        "",
        "PR",
        "B",
        {"status": "approved", "author_id": "actor:alice", "approvals": ["actor:bob"]},
        (1,),
        "0" * 64,
        T0800,
        None,
        "actor:alice",
    )
    assert (
        pack.compile_tool(
            carol,
            "create_release",
            {"release_id": "rel:1.0", "release_tag": "v1.0.0", "pr_ids": ["pr:unmerged"]},
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )

    # Merged PR with insufficient approvals (1 < required_approvals=2) blocks release
    carol.heads["pr:under_approved"] = AuthorizedEntityHead(
        "pr:under_approved",
        3,
        "pull_request",
        None,
        "",
        "PR",
        "B",
        {
            "status": "merged",
            "author_id": "actor:alice",
            "contributors": ["actor:alice"],
            "approvals": ["actor:bob"],
            "required_approvals": 2,
        },
        (1,),
        "0" * 64,
        T0800,
        None,
        "actor:alice",
    )
    assert (
        pack.compile_tool(
            carol,
            "create_release",
            {"release_id": "rel:bad", "release_tag": "v0.9.0", "pr_ids": ["pr:under_approved"]},
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )

    # Merged PR with valid approval + deploy window + binary_sha256 succeeds
    carol.heads["pr:merged"] = AuthorizedEntityHead(
        "pr:merged",
        3,
        "pull_request",
        None,
        "",
        "PR",
        "B",
        {"status": "merged", "author_id": "actor:alice", "approvals": ["actor:bob"]},
        (1,),
        "0" * 64,
        T0800,
        None,
        "actor:alice",
    )
    assert (
        pack.compile_tool(
            carol,
            "create_release",
            {
                "release_id": "rel:1.0",
                "release_tag": "v1.0.0",
                "pr_ids": ["pr:merged"],
                "binary_sha256": "not-hex",
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    # D2 regression: valid 64-hex binary_sha256 absent from CAS MUST fail ERR_ATTACHMENT_UNAVAILABLE
    assert (
        pack.compile_tool(
            carol,
            "create_release",
            {
                "release_id": "rel:1.0",
                "release_tag": "v1.0.0",
                "pr_ids": ["pr:merged"],
                "binary_sha256": "a" * 64,
            },
        ).error_code
        == ERR_ATTACHMENT_UNAVAILABLE
    )
    carol.blobs.add("a" * 64)
    rel = pack.compile_tool(
        carol,
        "create_release",
        {
            "release_id": "rel:1.0",
            "release_tag": "v1.0.0",
            "environment": "production",
            "pr_ids": ["pr:merged"],
            "deploy_start_at": T1000.isoformat(),
            "deploy_end_at": T1600.isoformat(),
            "binary_sha256": "a" * 64,
        },
    )
    assert rel.kind == "command" and rel.command is not None
    assert rel.command.reservations[0].resource_id == "env:production"
    assert rel.command.entity_writes[0].binary_sha256 == "a" * 64

    # On-call shift: external rejected; private shift_id collision neutral; valid -> scheduled
    assert (
        pack.compile_tool(
            carol,
            "schedule_oncall_shift",
            {
                "rotation_id": "primary",
                "assignee": "actor:ext_researcher",
                "start_at": T1000.isoformat(),
                "end_at": T1600.isoformat(),
            },
        ).error_code
        == ERR_RECIPIENT_NOT_FOUND
    )
    carol.existing_ids.add("oncall:secret")
    priv = pack.compile_tool(
        carol,
        "schedule_oncall_shift",
        {
            "shift_id": "oncall:secret",
            "rotation_id": "primary",
            "assignee": "actor:alice",
            "start_at": T1000.isoformat(),
            "end_at": T1600.isoformat(),
        },
    )
    assert priv.error_code == ERR_RESOURCE_UNAVAILABLE
    assert priv.error_message == NEUTRAL_UNAVAILABLE_MESSAGE

    shift = pack.compile_tool(
        carol,
        "schedule_oncall_shift",
        {
            "shift_id": "oncall:s1",
            "rotation_id": "primary",
            "assignee": "actor:alice",
            "start_at": T1000.isoformat(),
            "end_at": T1600.isoformat(),
        },
    )
    assert shift.kind == "command" and shift.command is not None
    assert shift.command.status == "scheduled"
    assert len(shift.command.reservations) == 2

    # Cancel future shift releases both reservations; started shift cannot be cancelled
    s_ew = shift.command.entity_writes[0]
    carol.heads["oncall:s1"] = AuthorizedEntityHead(
        "oncall:s1",
        1,
        "oncall_shift",
        None,
        "",
        s_ew.title,
        s_ew.body_text,
        s_ew.metadata,
        s_ew.acl_tokens,
        s_ew.content_sha256(),
        T0800,
        None,
        "actor:carol",
    )
    cancelled = pack.compile_tool(carol, "cancel_oncall_shift", {"shift_id": "oncall:s1"})
    assert cancelled.kind == "command" and cancelled.command is not None
    assert len(cancelled.command.cancel_reservation_ids) == 2

    late_carol = _ctx("actor:carol", caps=["oncall_scheduler"], as_of=T1000 + timedelta(minutes=1))
    late_carol.heads["oncall:s1"] = carol.heads["oncall:s1"]
    assert (
        pack.compile_tool(late_carol, "cancel_oncall_shift", {"shift_id": "oncall:s1"}).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Already-cancelled shift rejected as IMMUTABLE_ENTITY
    carol.heads["oncall:s1"] = AuthorizedEntityHead(
        **{
            **carol.heads["oncall:s1"].__dict__,
            "metadata": {**s_ew.metadata, "status": "cancelled"},
        }
    )
    assert (
        pack.compile_tool(carol, "cancel_oncall_shift", {"shift_id": "oncall:s1"}).error_code
        == ERR_IMMUTABLE_ENTITY
    )


def test_software_eng_read_record_returns_effective_time_and_attachments_symmetry() -> None:
    """Cover software_eng compile_read_record including effective_time and attachments fields."""
    pack = SoftwareEngPack()
    alice = _ctx("actor:alice")

    # Empty / missing entity_id -> INVALID_ARGUMENTS
    assert pack.compile_tool(alice, "read_record", {}).error_code == ERR_INVALID_ARGUMENTS
    assert (
        pack.compile_tool(alice, "read_record", {"entity_id": "  "}).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Unauthorized or missing -> neutral RESOURCE_UNAVAILABLE and non-measurable
    missing = pack.compile_tool(alice, "read_record", {"entity_id": "issue:secret"})
    assert missing.error_code == ERR_RESOURCE_UNAVAILABLE
    assert missing.error_message == NEUTRAL_UNAVAILABLE_MESSAGE
    assert missing.is_measurable_act is False

    # Authorized record returns symmetric effective_time & attachments matching knowledge_collab
    alice.readable_records["issue:42"] = ObservedRecord(
        entity_id="issue:42",
        version=1,
        entity_type="issue",
        title="Race condition",
        body_text="Details",
        summary_snippet="Details",
        parent_entity_id="team:core",
        parent_title="Core Eng",
        occurred_at=T0800,
        available_at=T0800,
        effective_time=T1000,
        commit_seq=3,
        actor_id="actor:bob",
        binary_sha256=None,
        metadata={"severity": "high"},
        attachments=(
            ObservedAttachment(
                entity_id="att:trace",
                version=1,
                entity_type="attachment",
                title="stacktrace.log",
                binary_sha256="b" * 64,
            ),
        ),
    )
    hit = pack.compile_tool(alice, "read_record", {"entity_id": "issue:42"})
    assert hit.kind == "read_result" and hit.read_result is not None
    assert hit.read_result["effective_time"] == T1000.isoformat()
    assert hit.read_result["attachments"] == [
        {
            "entity_id": "att:trace",
            "title": "stacktrace.log",
            "entity_type": "attachment",
            "binary_sha256": "b" * 64,
        }
    ]
