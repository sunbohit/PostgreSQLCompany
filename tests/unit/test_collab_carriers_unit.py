"""Offline unit tests for TC-16 collaboration carrier data structures, hard rules & venues."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError
from tests.unit.test_knowledge_collab_compilers import FakeCompileContext

from pgcompany.contracts.observation import (
    NEUTRAL_UNAVAILABLE_MESSAGE,
    ObservedRecord,
)
from pgcompany.contracts.tools import (
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_EMPTY_EDIT_REFUSED,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ERR_VERSION_CONFLICT,
    ActorIdentity,
    AuthorizedEntityHead,
    GroupInfo,
    ObligationSnapshot,
    RecipientCandidate,
    RecipientResolution,
)
from pgcompany.domains.knowledge_collab import (
    DocumentCommentMetadata,
    DocumentMetadata,
    HeuristicSemanticChecker,
    KnowledgeCollabPack,
    MeetingMetadata,
    MessageMetadata,
    SemanticCheckRecord,
    SemanticWriteDraft,
    StructuredDocumentContent,
    TranscriptMetadata,
    VenueReceiptMetadata,
    VersionedAttachmentRef,
    derive_document_action_ledger,
    group_thread_messages,
)

T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
T1420 = datetime(2026, 9, 15, 14, 20, tzinfo=UTC)
T1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
T1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
T1530 = datetime(2026, 9, 15, 15, 30, tzinfo=UTC)
T1545 = datetime(2026, 9, 15, 15, 45, tzinfo=UTC)


def _mk_ctx(
    *,
    actor_id: str = "actor:maya",
    actor_kind: Any = "internal",
    profile: dict[str, Any] | None = None,
    as_of: datetime = T1400,
) -> FakeCompileContext:
    cid = uuid.uuid4()
    actor = ActorIdentity(
        company_id=cid,
        actor_id=actor_id,
        actor_kind=actor_kind,
        display_name=actor_id,
        role_title="Staff",
        timezone="UTC",
        profile=profile or {},
    )
    return FakeCompileContext(
        actor=actor,
        company_id=cid,
        as_of=as_of,
        actor_tokens={
            "actor:maya": 2,
            "actor:daniel": 3,
            "actor:priya": 4,
            "actor:helena": 5,
            "actor:ext_claire": 6,
        },
        recipients={
            "actor:maya": RecipientResolution(
                "resolved", "actor:maya", RecipientCandidate("actor:maya", "actor", "Maya")
            ),
            "actor:daniel": RecipientResolution(
                "resolved", "actor:daniel", RecipientCandidate("actor:daniel", "actor", "Daniel")
            ),
            "actor:priya": RecipientResolution(
                "resolved", "actor:priya", RecipientCandidate("actor:priya", "actor", "Priya")
            ),
            "actor:helena": RecipientResolution(
                "resolved", "actor:helena", RecipientCandidate("actor:helena", "actor", "Helena")
            ),
            "actor:ext_claire": RecipientResolution(
                "resolved",
                "actor:ext_claire",
                RecipientCandidate("actor:ext_claire", "actor", "Claire", "external"),
            ),
        },
        groups={
            "chan:priv_fin": GroupInfo(cid, "chan:priv_fin", "channel", "Private Finance", 20),
            "chan:pub_all": GroupInfo(cid, "chan:pub_all", "channel", "Public All", 21),
            "space:fin": GroupInfo(cid, "space:fin", "space", "Finance Space", 22),
        },
        memberships={
            ("actor:maya", "chan:pub_all"),
            ("actor:priya", "chan:priv_fin"),
            ("actor:priya", "chan:pub_all"),
            ("actor:priya", "space:fin"),
        },
    )


def _obs_msg(
    eid: str,
    *,
    actor_id: str,
    at: datetime,
    seq: int,
    parent_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> ObservedRecord:
    return ObservedRecord(
        entity_id=eid,
        version=1,
        entity_type="message",
        title="Msg",
        body_text="Body",
        summary_snippet="Body",
        parent_entity_id=parent_id,
        parent_title="",
        occurred_at=at,
        available_at=at,
        effective_time=None,
        commit_seq=seq,
        actor_id=actor_id,
        binary_sha256=None,
        metadata=meta or {},
    )


def test_strict_carrier_models_thread_grouping_and_derived_document_ledger() -> None:
    # Strict extra="forbid" rejects bogus fields on carrier models
    with pytest.raises(ValidationError):
        VersionedAttachmentRef.model_validate(
            {
                "entity_id": "doc:1",
                "version": 1,
                "entity_type": "document",
                "content_sha256": "a" * 64,
                "unknown_key": True,
            }
        )

    # VenueReceiptMetadata permanently pins is_written_publication=False
    vmeta = VenueReceiptMetadata(
        venue_kind="phone_call",
        location="phone",
        participants=("actor:daniel", "actor:ext_claire"),
        start_at=T1400,
        end_at=T1430,
        duration_minutes=30.0,
        outcome_summary="Confirmed delivery slot.",
    )
    assert vmeta.is_written_publication is False

    # group_thread_messages aggregates strictly by thread_root_id in chronological causal order
    r_root = _obs_msg(
        "msg:root",
        actor_id="actor:priya",
        at=T1400,
        seq=1,
        parent_id="chan:priv_fin",
        meta={"channel_id": "chan:priv_fin", "thread_root_id": "msg:root"},
    )
    r_rep2 = _obs_msg(
        "msg:rep2",
        actor_id="actor:helena",
        at=T1430,
        seq=3,
        parent_id="msg:root",
        meta={
            "channel_id": "chan:priv_fin",
            "reply_to_entity_id": "msg:rep1",
            "thread_root_id": "msg:root",
        },
    )
    r_rep1 = _obs_msg(
        "msg:rep1",
        actor_id="actor:priya",
        at=T1420,
        seq=2,
        parent_id="msg:root",
        meta={
            "channel_id": "chan:priv_fin",
            "reply_to_entity_id": "msg:root",
            "thread_root_id": "msg:root",
        },
    )
    threads = group_thread_messages((r_rep2, r_root, r_rep1))
    assert len(threads) == 1
    assert threads[0].thread_root_id == "msg:root"
    assert threads[0].channel_id == "chan:priv_fin"
    assert [m.entity_id for m in threads[0].messages] == ["msg:root", "msg:rep1", "msg:rep2"]

    # Derived document operation ledger NEVER counts acl_change, rename, view, or comments as edits
    ledger = derive_document_action_ledger(
        entity_id="doc:plan",
        version_rows=[
            (1, 2, T1400, "actor:maya", "Plan v1", {"revision_kind": "create"}),
            (2, 3, T1420, "actor:maya", "Plan v1", {"revision_kind": "acl_change"}),
            (3, 4, T1430, "actor:maya", "Plan Final", {"revision_kind": "rename", "path": "/f.md"}),
            (4, 6, T1500, "actor:daniel", "Plan Final", {"revision_kind": "content_edit"}),
        ],
        shown_rows=[("actor:helena", 3, T1430, 5)],
        event_rows=[
            (
                "document_comment_added",
                7,
                T1530,
                "actor:helena",
                {"comment_id": "comment:1", "target_version": 4},
            ),
            ("document_comment_deleted", 8, T1545, "actor:helena", {"comment_id": "comment:1"}),
        ],
    )
    assert ledger.current_version == 4
    assert ledger.content_edit_count == 2  # ONLY v1 (create) and v4 (content_edit)!
    assert [a.action_kind for a in ledger.actions] == [
        "create",
        "acl_change",
        "rename",
        "view",
        "edit",
        "comment",
        "comment_delete",
    ]


def test_multihop_forwarding_versioned_attachments_obligation_guard_and_thread_isolation() -> None:
    pack = KnowledgeCollabPack()
    ctx = _mk_ctx(actor_id="actor:priya", as_of=T1420)

    # Seed doc:budget at v2 + msg:gu_1 (originally by actor:daniel) + msg:lin_fwd (1st hop)
    ctx.readable_records["doc:budget"] = ObservedRecord(
        entity_id="doc:budget",
        version=2,
        entity_type="document",
        title="Budget",
        body_text="v2 body",
        summary_snippet="v2 body",
        parent_entity_id="space:fin",
        parent_title="Finance Space",
        occurred_at=T1400,
        available_at=T1400,
        effective_time=None,
        commit_seq=2,
        actor_id="actor:priya",
        binary_sha256="b" * 64,
        metadata={},
    )
    ctx.readable_records["msg:gu_1"] = _obs_msg(
        "msg:gu_1",
        actor_id="actor:daniel",
        at=T1400,
        seq=1,
        meta={"delegated_obligation_ids": ["ob:gu_commit"]},
    )
    ctx.obligations["ob:gu_commit"] = ObligationSnapshot(
        "ob:gu_commit",
        "actor:daniel",
        "actor:helena",
        "msg:gu_1",
        "task",
        "open",
        None,
        "Deliver report",
        None,
        None,
    )

    # 1. Explicit attachment version mismatch -> ERR_VERSION_CONFLICT!
    bad_att = pack.compile_tool(
        ctx,
        "send_message",
        {
            "recipients": ["actor:helena"],
            "body": "Sending v1",
            "attachments": [{"entity_id": "doc:budget", "version": 1}],
        },
    )
    assert bad_att.error_code == ERR_VERSION_CONFLICT

    # 2. Overwriting an existing obligation via delegated_obligation -> ERR_IMMUTABLE_ENTITY
    hijack = pack.compile_tool(
        ctx,
        "send_message",
        {
            "recipients": ["actor:helena"],
            "body": "Forwarding",
            "forward_of_entity_id": "msg:gu_1",
            "delegated_obligation": {"obligation_id": "ob:gu_commit", "owner_id": "actor:priya"},
        },
    )
    assert hijack.error_code == ERR_IMMUTABLE_ENTITY

    # 3. 1st-hop forward preserves original author & version-pinned attachment without touching obs
    fwd1 = pack.compile_tool(
        ctx,
        "send_message",
        {
            "recipients": ["actor:helena"],
            "body": "FYI from Daniel",
            "forward_of_entity_id": "msg:gu_1",
            "attachments": [{"entity_id": "doc:budget", "version": 2}],
            "message_id": "msg:fwd1",
        },
    )
    assert fwd1.kind == "command" and fwd1.command is not None
    assert fwd1.command.obligation_writes == ()
    fwd_meta = fwd1.command.entity_writes[0].metadata["forward_ref"]
    assert fwd_meta["original_author_id"] == "actor:daniel"
    assert fwd_meta["original_entity_id"] == "msg:gu_1"
    assert fwd_meta["source_sender_id"] == "actor:daniel"
    assert fwd_meta["preserved_obligation_ids"] == ["ob:gu_commit"]
    att_edge = next(e for e in fwd1.command.edge_writes if e.edge_kind == "attaches")
    assert att_edge.metadata["pinned_version"] == 2
    assert att_edge.metadata["binary_sha256"] == "b" * 64

    # 4. 2nd-hop forward preserves ROOT author actor:daniel across multi-hop chain!
    ctx_helena = _mk_ctx(actor_id="actor:helena", as_of=T1430)
    ctx_helena.readable_records["msg:fwd1"] = _obs_msg(
        "msg:fwd1",
        actor_id="actor:priya",
        at=T1420,
        seq=3,
        meta={"forward_ref": fwd_meta},
    )
    fwd2 = pack.compile_tool(
        ctx_helena,
        "send_message",
        {
            "recipients": ["actor:maya"],
            "body": "Looping Maya in",
            "forward_of_entity_id": "msg:fwd1",
        },
    )
    assert fwd2.kind == "command" and fwd2.command is not None
    fwd2_meta = fwd2.command.entity_writes[0].metadata["forward_ref"]
    assert fwd2_meta["original_author_id"] == "actor:daniel"  # Root author preserved!
    assert fwd2_meta["source_sender_id"] == "actor:priya"  # Immediate hop preserved!

    # 5. Cross-container thread isolation: private channel -> public channel REJECTED!
    ctx.readable_records["msg:priv_root"] = _obs_msg(
        "msg:priv_root",
        actor_id="actor:priya",
        at=T1400,
        seq=1,
        parent_id="chan:priv_fin",
        meta={"channel_id": "chan:priv_fin", "thread_root_id": "msg:priv_root"},
    )
    leak_ch = pack.compile_tool(
        ctx,
        "send_message",
        {
            "message_kind": "chat",
            "channel_id": "chan:pub_all",
            "reply_to_entity_id": "msg:priv_root",
            "body": "Leaking to public",
        },
    )
    assert leak_ch.error_code == ERR_UNAUTHORIZED_ACTION

    # Private DM -> public channel REJECTED!
    leak_dm = pack.compile_tool(
        ctx,
        "send_message",
        {
            "message_kind": "chat",
            "channel_id": "chan:pub_all",
            "reply_to_entity_id": "msg:gu_1",
            "body": "Bridging DM to public",
        },
    )
    assert leak_dm.error_code == ERR_UNAUTHORIZED_ACTION


def test_document_spoof_guard_cas_check_rename_and_non_granting_comments() -> None:
    pack = KnowledgeCollabPack()
    ctx = _mk_ctx(actor_id="actor:priya", as_of=T1400)
    real_sha = "c" * 64
    ctx.existing_blobs.add(real_sha)

    # Fabricated binary_sha256 rejected with ERR_ATTACHMENT_UNAVAILABLE!
    fake_blob = pack.compile_tool(
        ctx,
        "publish_document",
        {
            "entity_id": "doc:spec",
            "title": "Spec",
            "body": "Body",
            "binary_sha256": "d" * 64,
        },
    )
    assert fake_blob.error_code == ERR_ATTACHMENT_UNAVAILABLE

    # Spoofed ledger metadata stripped; real CAS binary_sha256 & structured_content accepted!
    created = pack.compile_tool(
        ctx,
        "publish_document",
        {
            "entity_id": "doc:spec",
            "title": "Spec",
            "body": "Body",
            "space_id": "space:fin",
            "visibility": "container",
            "binary_sha256": real_sha,
            "structured_content": StructuredDocumentContent(format="spec", summary="S").model_dump(
                mode="json"
            ),
            "metadata": {
                "tag": "ok",
                "content_edit_count": 999,
                "view_history": ["fake"],
                "read_by": ["actor:maya"],
                "action_ledger": ["forged"],
            },
        },
    )
    assert created.kind == "command" and created.command is not None
    ew = created.command.entity_writes[0]
    assert ew.binary_sha256 == real_sha
    assert ew.metadata["content_edit_count"] == 1
    assert ew.metadata["revision_kind"] == "create"
    assert "view_history" not in ew.metadata and "read_by" not in ew.metadata
    assert "action_ledger" not in ew.metadata

    # Rename preserves entity_id and content_edit_count (and blocks no-op rename!)
    ctx.heads["doc:spec"] = AuthorizedEntityHead(
        entity_id="doc:spec",
        version=1,
        entity_type="document",
        parent_entity_id="space:fin",
        parent_title="Finance Space",
        title="Spec",
        body_text="Body",
        metadata=dict(ew.metadata),
        acl_tokens=(4, 22),
        content_sha256=ew.content_sha256(),
        available_at=T1400,
        binary_sha256=real_sha,
        actor_id="actor:priya",
    )
    assert (
        pack.compile_tool(
            ctx, "rename_document", {"entity_id": "doc:spec", "new_title": "Spec"}
        ).error_code
        == ERR_EMPTY_EDIT_REFUSED
    )
    ren = pack.compile_tool(
        ctx,
        "rename_document",
        {"entity_id": "doc:spec", "new_title": "Spec Final", "new_path": "/SpecFinal.md"},
    )
    assert ren.kind == "command" and ren.command is not None
    ren_ew = ren.command.entity_writes[0]
    assert ren_ew.metadata["revision_kind"] == "rename"
    assert ren_ew.metadata["content_edit_count"] == 1  # UNCHANGED!

    # Comment @mentioning unauthorized actor:maya NEVER adds actor:maya's token (2) to acl_tokens!
    cmt = pack.compile_tool(
        ctx,
        "comment_on_document",
        {
            "target_entity_id": "doc:spec",
            "body": "Looping in @actor:maya for thoughts",
            "mentions": ["actor:maya"],
            "comment_id": "comment:c1",
        },
    )
    assert cmt.kind == "command" and cmt.command is not None
    cmt_ew = cmt.command.entity_writes[0]
    assert cmt_ew.acl_tokens == (4, 22)  # Strictly head.acl_tokens — token 2 (maya) NOT added!
    assert any(
        e.edge_kind == "mentions" and e.dst_entity_id == "actor:maya"
        for e in cmt.command.edge_writes
    )

    # Non-author cannot delete Priya's comment
    ctx_daniel = _mk_ctx(actor_id="actor:daniel", as_of=T1420)
    ctx_daniel.heads["comment:c1"] = AuthorizedEntityHead(
        entity_id="comment:c1",
        version=1,
        entity_type="doc_comment",
        parent_entity_id="doc:spec",
        parent_title="Spec",
        title="Comment on Spec",
        body_text="hi",
        metadata={"target_entity_id": "doc:spec"},
        acl_tokens=(4, 22),
        content_sha256="e" * 64,
        available_at=T1400,
        binary_sha256=None,
        actor_id="actor:priya",
    )
    assert (
        pack.compile_tool(
            ctx_daniel, "delete_document_comment", {"comment_id": "comment:c1"}
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )


def test_transcript_physics_venue_eligibility_and_fail_honest_semantic_checker() -> None:
    # 1. Transcript physics guards
    pack = KnowledgeCollabPack()
    ctx = _mk_ctx(actor_id="actor:helena", as_of=T1530)
    ctx.heads["mtg:standup"] = AuthorizedEntityHead(
        entity_id="mtg:standup",
        version=1,
        entity_type="meeting",
        parent_entity_id=None,
        parent_title="",
        title="15-Min Standup",
        body_text="Daily sync",
        metadata={
            "status": "scheduled",
            "start_at": T1500.isoformat(),
            "end_at": (T1500 + timedelta(minutes=15)).isoformat(),
            "attendees": ["actor:daniel", "actor:helena"],
            "organizer_id": "actor:helena",
            "completion_dedup_token": "meeting_complete:mtg:standup",
        },
        acl_tokens=(3, 5),
        content_sha256="f" * 64,
        available_at=T1420,
        binary_sha256=None,
        actor_id="actor:helena",
    )

    # Rejects transcript before meeting end_at
    early_ctx = _mk_ctx(actor_id="actor:helena", as_of=T1500 + timedelta(minutes=5))
    early_ctx.heads["mtg:standup"] = ctx.heads["mtg:standup"]
    assert (
        pack.compile_tool(
            early_ctx,
            "publish_meeting_transcript",
            {"meeting_id": "mtg:standup", "transcript_body": "Early leak"},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Rejects non-attendee speaker
    assert (
        pack.compile_tool(
            ctx,
            "publish_meeting_transcript",
            {
                "meeting_id": "mtg:standup",
                "turns": [
                    {"speaker_id": "actor:priya", "text": "I wasn't there", "offset_seconds": 10}
                ],
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Rejects impossible 10,000-word essay stuffed into a 15-minute standup!
    essay = " ".join(["word"] * 10_000)
    assert (
        pack.compile_tool(
            ctx,
            "publish_meeting_transcript",
            {"meeting_id": "mtg:standup", "transcript_body": essay},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # 2. Non-digital venue action eligibility
    remote_ctx = _mk_ctx(actor_id="actor:maya", profile={"remote_only": True}, as_of=T1400)
    assert (
        pack.compile_tool(
            remote_ctx,
            "record_venue_action",
            {
                "venue_kind": "site_visit",
                "location": "Client HQ",
                "participants": ["actor:ext_claire"],
                "start_at": T1400.isoformat(),
                "end_at": T1430.isoformat(),
                "outcome_summary": "Reviewed hardware.",
            },
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    # Remote actor CAN make a phone call!
    phone_ok = pack.compile_tool(
        remote_ctx,
        "record_venue_action",
        {
            "venue_kind": "phone_call",
            "location": "phone",
            "participants": ["actor:ext_claire"],
            "start_at": T1400.isoformat(),
            "end_at": T1430.isoformat(),
            "outcome_summary": "Aligned delivery date by phone.",
        },
    )
    assert phone_ok.kind == "command" and phone_ok.command is not None
    v_ew = phone_ok.command.entity_writes[0]
    assert v_ew.entity_type == "venue_receipt"
    assert v_ew.acl_tokens == (2, 6)  # Strictly maya + ext_claire (NO internal token 1!)
    assert v_ew.available_at == T1430
    assert v_ew.metadata["is_written_publication"] is False

    # field_inspection requires field_access/site_inspector/acl_admin capability
    plain_ctx = _mk_ctx(actor_id="actor:daniel", as_of=T1400)
    assert (
        pack.compile_tool(
            plain_ctx,
            "record_venue_action",
            {
                "venue_kind": "field_inspection",
                "location": "Plant Floor 2",
                "start_at": T1400.isoformat(),
                "end_at": T1430.isoformat(),
                "outcome_summary": "Inspected line.",
            },
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )

    # 3. Optional Semantic Checker: Heuristic flags soft warning; broken dep marks 'unverified'!
    heur_pack = KnowledgeCollabPack(semantic_checker=HeuristicSemanticChecker())
    flagged = heur_pack.compile_tool(
        plain_ctx,
        "send_message",
        {"recipients": ["actor:helena"], "body": "Please see attached report for review."},
    )
    assert flagged.kind == "command" and flagged.command is not None
    sem_f = flagged.command.entity_writes[0].metadata["semantic_check"]
    assert sem_f["status"] == "flagged"
    assert "body_claims_attachment_but_attachment_refs_empty" in sem_f["findings"]

    class _DownChecker:
        @property
        def checker_id(self) -> str:
            return "remote_llm_checker"

        def check(self, draft: SemanticWriteDraft) -> SemanticCheckRecord:
            _ = draft
            raise TimeoutError("semantic service timed out")

    down_pack = KnowledgeCollabPack(semantic_checker=_DownChecker())
    unver = down_pack.compile_tool(
        plain_ctx,
        "send_message",
        {"recipients": ["actor:helena"], "body": "Status update without issues."},
    )
    assert unver.kind == "command" and unver.command is not None
    sem_u = unver.command.entity_writes[0].metadata["semantic_check"]
    assert sem_u["status"] == "unverified"  # NEVER faked as 'passed'!
    assert sem_u["checker_id"] == "remote_llm_checker"
    assert sem_u["error_kind"] == "TimeoutError"

    # Neutral denial on unauthorized entity read still intact
    assert (
        down_pack.compile_tool(plain_ctx, "read_record", {"entity_id": "doc:nope"}).error_message
        == NEUTRAL_UNAVAILABLE_MESSAGE
    )
    assert (
        down_pack.compile_tool(plain_ctx, "read_record", {"entity_id": "doc:nope"}).error_code
        == ERR_RESOURCE_UNAVAILABLE
    )


def test_harden_tc16_pydantic_roundtrip_for_all_six_carriers() -> None:
    """P1-2 regression: EVERY carrier compiler emits JSONB passing its strict Pydantic model."""
    pack = KnowledgeCollabPack(semantic_checker=HeuristicSemanticChecker())
    ctx = _mk_ctx(actor_id="actor:helena", as_of=T1420)
    ctx.memberships.add(("actor:helena", "space:fin"))

    # 1. MessageMetadata round-trip (with delegated_obligation_ids + semantic_check)
    m_act = pack.compile_tool(
        ctx,
        "send_message",
        {
            "recipients": ["actor:daniel"],
            "subject": "Check",
            "body": "Please see attached report.",
            "delegated_obligation": {"obligation_id": "ob:rt_1", "owner_id": "actor:daniel"},
        },
    )
    assert m_act.kind == "command" and m_act.command is not None
    m_meta = MessageMetadata.model_validate(m_act.command.entity_writes[0].metadata)
    assert m_meta.delegated_obligation_ids == ("ob:rt_1",)
    assert m_meta.semantic_check is not None and m_meta.semantic_check.status == "flagged"

    # 2. DocumentMetadata round-trip (custom user keys cleanly isolated under custom_metadata)
    d_act = pack.compile_tool(
        ctx,
        "publish_document",
        {
            "entity_id": "doc:rt",
            "title": "RT Doc",
            "body": "Body",
            "metadata": {"custom_tag": "v1"},
        },
    )
    assert d_act.kind == "command" and d_act.command is not None
    d_meta = DocumentMetadata.model_validate(d_act.command.entity_writes[0].metadata)
    assert d_meta.custom_metadata == {"custom_tag": "v1"}

    # 3. DocumentCommentMetadata round-trip
    ctx.heads["doc:rt"] = AuthorizedEntityHead(
        "doc:rt",
        1,
        "document",
        None,
        "",
        "RT Doc",
        "Body",
        dict(d_act.command.entity_writes[0].metadata),
        (1, 5),
        "a" * 64,
        T1420,
        None,
        "actor:helena",
    )
    c_act = pack.compile_tool(
        ctx,
        "comment_on_document",
        {"target_entity_id": "doc:rt", "body": "Looks good", "mentions": ["actor:daniel"]},
    )
    assert c_act.kind == "command" and c_act.command is not None
    DocumentCommentMetadata.model_validate(c_act.command.entity_writes[0].metadata)

    # 4. MeetingMetadata (scheduled + cancelled with cancel_reason) & TranscriptMetadata
    s_act = pack.compile_tool(
        ctx,
        "schedule_meeting",
        {
            "meeting_id": "mtg:rt",
            "title": "RT Sync",
            "attendees": ["actor:helena", "actor:daniel"],
            "start_at": T1500.isoformat(),
            "end_at": T1530.isoformat(),
        },
    )
    assert s_act.kind == "command" and s_act.command is not None
    s_meta = MeetingMetadata.model_validate(s_act.command.entity_writes[0].metadata)
    assert s_meta.status == "scheduled"

    ctx.heads["mtg:rt"] = AuthorizedEntityHead(
        "mtg:rt",
        1,
        "meeting",
        None,
        "",
        "RT Sync",
        "",
        dict(s_act.command.entity_writes[0].metadata),
        (3, 5),
        "b" * 64,
        T1420,
        None,
        "actor:helena",
    )
    x_act = pack.compile_tool(
        ctx, "cancel_meeting", {"meeting_id": "mtg:rt", "reason": "Moved to next week"}
    )
    assert x_act.kind == "command" and x_act.command is not None
    x_meta = MeetingMetadata.model_validate(x_act.command.entity_writes[0].metadata)
    assert x_meta.cancel_reason == "Moved to next week"

    ctx_end = _mk_ctx(actor_id="actor:helena", as_of=T1530)
    ctx_end.heads["mtg:rt"] = ctx.heads["mtg:rt"]
    t_act = pack.compile_tool(
        ctx_end,
        "publish_meeting_transcript",
        {"meeting_id": "mtg:rt", "transcript_body": "Helena: Approved."},
    )
    assert t_act.kind == "command" and t_act.command is not None
    MeetingMetadata.model_validate(t_act.command.entity_writes[0].metadata)
    TranscriptMetadata.model_validate(t_act.command.entity_writes[1].metadata)

    # 5. VenueReceiptMetadata round-trip
    v_act = pack.compile_tool(
        ctx,
        "record_venue_action",
        {
            "venue_kind": "phone_call",
            "location": "phone",
            "participants": ["actor:daniel"],
            "start_at": T1420.isoformat(),
            "end_at": T1430.isoformat(),
            "outcome_summary": "Aligned scope.",
        },
    )
    assert v_act.kind == "command" and v_act.command is not None
    VenueReceiptMetadata.model_validate(v_act.command.entity_writes[0].metadata)


def test_harden_tc16_thread_recipients_bypass_doc_acl_hijack_and_comment_cascade() -> None:
    """P1-1, P1-4 & P1-5 regressions."""
    pack = KnowledgeCollabPack()
    ctx = _mk_ctx(actor_id="actor:priya", as_of=T1420)
    ctx.recipients["chan:pub_all"] = RecipientResolution(
        "resolved", "chan:pub_all", RecipientCandidate("chan:pub_all", "channel", "Public All")
    )
    ctx.recipients["mail:team"] = RecipientResolution(
        "resolved", "mail:team", RecipientCandidate("mail:team", "mail_group", "Team Mail")
    )
    ctx.mail_group_tokens["mail:team"] = (2, 3, 4, 5)
    ctx.readable_records["msg:priv_t"] = _obs_msg(
        "msg:priv_t",
        actor_id="actor:priya",
        at=T1400,
        seq=1,
        parent_id="chan:priv_fin",
        meta={"channel_id": "chan:priv_fin", "thread_root_id": "msg:priv_t"},
    )
    ctx.readable_records["msg:dm_chat"] = _obs_msg(
        "msg:dm_chat",
        actor_id="actor:priya",
        at=T1400,
        seq=2,
        meta={"message_kind": "chat", "thread_root_id": "msg:dm_chat"},
    )

    # P1-4: Private channel reply via recipients[] to public channel, non-member, external, mail!
    for bad_rcpt in ("chan:pub_all", "actor:maya", "actor:ext_claire", "mail:team"):
        blocked = pack.compile_tool(
            ctx,
            "send_message",
            {
                "message_kind": "chat",
                "reply_to_entity_id": "msg:priv_t",
                "recipients": [bad_rcpt],
                "body": "Trying to bypass via recipients[]",
            },
        )
        assert blocked.error_code == ERR_UNAUTHORIZED_ACTION, f"Failed to block {bad_rcpt}"

    # P1-4: Private chat DM reply via recipients[] to public channel or mail group blocked!
    for bad_dm_rcpt in ("chan:pub_all", "mail:team"):
        blocked_dm = pack.compile_tool(
            ctx,
            "send_message",
            {
                "message_kind": "chat",
                "reply_to_entity_id": "msg:dm_chat",
                "recipients": [bad_dm_rcpt],
                "body": "Bridging private DM via recipients[]",
            },
        )
        assert blocked_dm.error_code == ERR_UNAUTHORIZED_ACTION

    # P1-5: Non-author Daniel CANNOT hijack Priya's document via publish_document(visibility=...)!
    ctx_daniel = _mk_ctx(actor_id="actor:daniel", as_of=T1420)
    ctx_daniel.heads["doc:priya_doc"] = AuthorizedEntityHead(
        "doc:priya_doc",
        1,
        "document",
        None,
        "",
        "Priya Doc",
        "Original",
        {"revision_kind": "create", "content_edit_count": 1},
        (1, 4),
        "a" * 64,
        T1400,
        None,
        "actor:priya",
    )
    hijack = pack.compile_tool(
        ctx_daniel,
        "publish_document",
        {
            "entity_id": "doc:priya_doc",
            "title": "Priya Doc",
            "body": "Original.",
            "visibility": "private",
        },
    )
    assert hijack.error_code == ERR_UNAUTHORIZED_ACTION

    # P1-1: Author revoking document ACL atomically cascades new acl_tokens to child doc_comment!
    ctx.heads["doc:priya_doc"] = ctx_daniel.heads["doc:priya_doc"]
    ctx.heads["comment:q1"] = AuthorizedEntityHead(
        "comment:q1",
        1,
        "doc_comment",
        "doc:priya_doc",
        "Priya Doc",
        "Comment on Priya Doc",
        "Margin floor 42%",
        {"target_entity_id": "doc:priya_doc", "target_version": 1},
        (1, 4),
        "b" * 64,
        T1400,
        None,
        "actor:priya",
    )
    rev = pack.compile_tool(
        ctx, "update_document_acl", {"entity_id": "doc:priya_doc", "visibility": "private"}
    )
    assert rev.kind == "command" and rev.command is not None
    by_eid = {w.entity_id: w for w in rev.command.entity_writes}
    assert set(by_eid.keys()) == {"doc:priya_doc", "comment:q1"}
    assert by_eid["doc:priya_doc"].acl_tokens == (4,)
    assert by_eid["comment:q1"].acl_tokens == (4,)
    assert rev.command.expected_versions == {"doc:priya_doc": 1, "comment:q1": 1}


def test_harden_tc16_meeting_stage3_both_orders_wpm_combined_and_remote_participant() -> None:
    """P1-6 regressions: bidirectional transcript<->minutes, combined WPM, remote participant."""
    pack = KnowledgeCollabPack()
    ctx = _mk_ctx(actor_id="actor:helena", as_of=T1530)
    ctx.actor_identities["actor:maya"] = ActorIdentity(
        ctx.company_id,
        "actor:maya",
        "internal",
        "Maya",
        "Remote Analyst",
        "UTC",
        {"remote_only": True},
    )
    mtg_meta = {
        "status": "scheduled",
        "start_at": T1500.isoformat(),
        "end_at": (T1500 + timedelta(minutes=15)).isoformat(),
        "attendees": ["actor:daniel", "actor:helena"],
        "organizer_id": "actor:helena",
        "completion_dedup_token": "meeting_complete:mtg:s3",
    }
    ctx.heads["mtg:s3"] = AuthorizedEntityHead(
        "mtg:s3",
        1,
        "meeting",
        None,
        "",
        "Standup",
        "Sync",
        mtg_meta,
        (3, 5),
        "c" * 64,
        T1420,
        None,
        "actor:helena",
    )

    # P1-6b: 1-word turns + 10,000-word transcript_body MUST be rejected by MAX_TRANSCRIPT_WPM!
    bypass = pack.compile_tool(
        ctx,
        "publish_meeting_transcript",
        {
            "meeting_id": "mtg:s3",
            "transcript_body": " ".join(["word"] * 10_000),
            "turns": [{"speaker_id": "actor:helena", "text": "Hi", "offset_seconds": 5}],
        },
    )
    assert bypass.error_code == ERR_INVALID_ARGUMENTS

    # P1-6a: Transcript FIRST -> meeting becomes 'completed' -> complete_meeting STILL succeeds!
    tr_ok = pack.compile_tool(
        ctx,
        "publish_meeting_transcript",
        {"meeting_id": "mtg:s3", "transcript_body": "Helena: Confirmed Q4 launch."},
    )
    assert tr_ok.kind == "command" and tr_ok.command is not None
    ctx.heads["mtg:s3"] = AuthorizedEntityHead(
        "mtg:s3",
        2,
        "meeting",
        None,
        "",
        "Standup",
        "Sync",
        dict(tr_ok.command.entity_writes[0].metadata),
        (3, 5),
        "d" * 64,
        T1530,
        None,
        "actor:helena",
    )
    min_after_tr = pack.compile_tool(
        ctx,
        "complete_meeting",
        {"meeting_id": "mtg:s3", "minutes_body": "Summary of confirmed Q4 launch."},
    )
    assert min_after_tr.kind == "command" and min_after_tr.command is not None
    assert min_after_tr.command.complete_scheduled_dedup_tokens == ()

    # Duplicate transcript on same meeting with new entity_id -> ERR_IMMUTABLE_ENTITY!
    dup_tr = pack.compile_tool(
        ctx,
        "publish_meeting_transcript",
        {
            "meeting_id": "mtg:s3",
            "transcript_entity_id": "transcript:mtg:s3:v2",
            "transcript_body": "Second copy",
        },
    )
    assert dup_tr.error_code == ERR_IMMUTABLE_ENTITY

    # P1-6c: Non-remote organizer Helena inviting remote_only Maya to physical site_visit REJECTED!
    ctx_now = _mk_ctx(actor_id="actor:helena", as_of=T1400)
    ctx_now.actor_identities["actor:maya"] = ctx.actor_identities["actor:maya"]
    bad_part = pack.compile_tool(
        ctx_now,
        "record_venue_action",
        {
            "venue_kind": "site_visit",
            "location": "Client HQ",
            "participants": ["actor:maya"],
            "start_at": T1400.isoformat(),
            "end_at": T1430.isoformat(),
            "outcome_summary": "Physical tour",
        },
    )
    assert bad_part.error_code == ERR_UNAUTHORIZED_ACTION
