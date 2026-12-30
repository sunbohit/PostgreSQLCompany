"""Typed cross-carrier collaboration data structures & pure derivations (TC-16 / Chapter 10).

Defines strict, immutable Pydantic models for all five collaboration carriers inside
``knowledge_collab`` without leaking any office-specific concepts into the generic PostgreSQL
kernel schema:
1. **Messages / Email**: immutable history, multi-hop ``ForwardReference`` provenance (never
   reassigning original commitments to forwarders), and version-pinned ``VersionedAttachmentRef``;
2. **Short-Message Threads**: ``ThreadContext`` grouped strictly by ``parent_entity_id`` /
   ``thread_root_id`` over ACL-authorized observations (zero cross-container leakage);
3. **Documents / Files & Comments**: ``DocumentMetadata`` (distinguishing ``content_edit`` from
   ``acl_change`` and ``rename``), ``StructuredDocumentContent``, ``DocumentCommentMetadata``
   (non-granting ``@mentions``), and derived ``DocumentActionLedger`` (never model-spoofable);
4. **Meetings (3-stage lifecycle)**: ``MeetingMetadata`` (Stage 1 event + Stage 2 occupancy)
   strictly separated from Stage 3 ``TranscriptMetadata`` (``available_at >= end_at``);
5. **Non-Digital Venue Actions**: ``VenueReceiptMetadata`` with ``is_written_publication=False``
   (participant-only audit receipt, never impersonating a public written message).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pgcompany.contracts.observation import ObservedRecord

MessageKind = Literal["email", "chat"]
DocumentFormat = Literal["markdown", "spreadsheet", "slide_deck", "memo", "spec"]
DocumentRevisionKind = Literal["create", "content_edit", "acl_change", "rename"]
DocumentActionKind = Literal[
    "create",
    "edit",
    "acl_change",
    "rename",
    "view",
    "comment",
    "comment_delete",
]
MeetingStatus = Literal["scheduled", "completed", "cancelled"]
TranscriptGenerationMode = Literal["single_batch", "stepwise"]
VenueKind = Literal["phone_call", "in_person", "site_visit", "field_inspection"]
SemanticCheckStatus = Literal["passed", "flagged", "unverified", "skipped"]

KNOWLEDGE_COLLAB_ENTITY_TYPES: tuple[str, ...] = (
    "message",
    "document",
    "doc_comment",
    "meeting",
    "meeting_minutes",
    "transcript",
    "approval_request",
    "venue_receipt",
)

KNOWLEDGE_COLLAB_EDGE_KINDS: tuple[str, ...] = (
    "attaches",
    "replies_to",
    "forwards",
    "thread_member_of",
    "mentions",
    "comments_on",
    "reports_to",
    "minutes_of",
    "transcript_of",
    "references",
)

# Metadata keys owned strictly by the deterministic compiler / derived ledger.
# Untrusted model calls may NEVER forge or overwrite these via ``metadata`` arguments.
PROTECTED_DOCUMENT_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "revision_kind",
        "content_edit_count",
        "action_ledger",
        "view_history",
        "read_by",
        "edit_history",
        "attachment_refs",
        "semantic_check",
    }
)


def _require_aware(dt: datetime, label: str) -> datetime:
    if dt.tzinfo is None:
        raise ValueError(f"{label} must be timezone-aware")
    return dt


class _StrictCarrierModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Cross-carrier reference & consistency primitives
# ---------------------------------------------------------------------------


class VersionedAttachmentRef(_StrictCarrierModel):
    """Exact version-pinned attachment pointer stored on both entity metadata and ``attaches``."""

    entity_id: str = Field(min_length=2)
    version: int = Field(ge=1)
    entity_type: str = Field(min_length=2)
    title: str = Field(default="")
    content_sha256: str = Field(min_length=64, max_length=64)
    binary_sha256: str | None = Field(default=None, min_length=64, max_length=64)


class ForwardReference(_StrictCarrierModel):
    """Immutable provenance record preserving root authorship across single/multi-hop forwards."""

    source_entity_id: str = Field(min_length=2)
    source_version: int = Field(ge=1)
    source_sender_id: str = Field(min_length=2)
    original_author_id: str = Field(min_length=2)
    original_entity_id: str = Field(min_length=2)
    original_occurred_at: datetime
    preserved_obligation_ids: tuple[str, ...] = Field(default=())

    @field_validator("original_occurred_at")
    @classmethod
    def _check_orig_time(cls, v: datetime) -> datetime:
        return _require_aware(v, "ForwardReference.original_occurred_at")


class SemanticCheckRecord(_StrictCarrierModel):
    """Audit record for optional pre-write semantic check (never fakes ``passed`` on failure)."""

    status: SemanticCheckStatus
    checker_id: str = Field(min_length=1)
    findings: tuple[str, ...] = Field(default=())
    error_kind: str | None = None


# ---------------------------------------------------------------------------
# Carrier 1 & 2: Messages (Email) & Short-Message Threads (Chat)
# ---------------------------------------------------------------------------


class MessageMetadata(_StrictCarrierModel):
    """Structured metadata for immutable ``entity_type='message'`` records."""

    message_kind: MessageKind = "email"
    recipients: tuple[str, ...] = Field(default=())
    channel_id: str | None = None
    reply_to_entity_id: str | None = None
    thread_root_id: str | None = None
    forward_ref: ForwardReference | None = None
    attachment_refs: tuple[VersionedAttachmentRef, ...] = Field(default=())
    mentioned_actor_ids: tuple[str, ...] = Field(default=())
    delegated_obligation_ids: tuple[str, ...] = Field(default=())
    semantic_check: SemanticCheckRecord | None = None


@dataclass(frozen=True)
class ThreadContext:
    """Chronologically ordered short-message thread aggregated from ACL-authorized records."""

    thread_root_id: str
    channel_id: str | None
    root_record: ObservedRecord | None
    messages: tuple[ObservedRecord, ...]


def group_thread_messages(records: Sequence[ObservedRecord]) -> tuple[ThreadContext, ...]:
    """Aggregate ACL-authorized message observations into deterministic ``ThreadContext`` groups.

    Strictly operates over already-authorized ``ObservedRecord``s from ``observe()`` so private
    container messages can NEVER cross into public channel thread bundles.
    """
    msg_records = [r for r in records if r.entity_type == "message"]
    buckets: dict[str, list[ObservedRecord]] = {}
    channels: dict[str, str | None] = {}

    for rec in msg_records:
        raw_root = rec.metadata.get("thread_root_id")
        if isinstance(raw_root, str) and raw_root.strip():
            root_id = raw_root.strip()
        elif rec.metadata.get("reply_to_entity_id") and rec.parent_entity_id:
            root_id = rec.parent_entity_id
        else:
            root_id = rec.entity_id

        buckets.setdefault(root_id, []).append(rec)
        raw_ch = rec.metadata.get("channel_id")
        if root_id not in channels:
            channels[root_id] = str(raw_ch) if isinstance(raw_ch, str) and raw_ch.strip() else None

    threads: list[ThreadContext] = []
    for root_id, items in buckets.items():
        ordered = tuple(sorted(items, key=lambda r: (r.available_at, r.commit_seq, r.entity_id)))
        root_rec = next((r for r in ordered if r.entity_id == root_id), None)
        threads.append(
            ThreadContext(
                thread_root_id=root_id,
                channel_id=channels.get(root_id),
                root_record=root_rec,
                messages=ordered,
            )
        )
    threads.sort(
        key=lambda t: (
            t.messages[0].available_at,
            t.messages[0].commit_seq,
            t.thread_root_id,
        )
    )
    return tuple(threads)


# ---------------------------------------------------------------------------
# Carrier 3: Documents / Files, Comments & Derived Operation Ledger
# ---------------------------------------------------------------------------


class DocumentSection(_StrictCarrierModel):
    heading: str = Field(min_length=1)
    content: str = Field(default="")


class StructuredDocumentContent(_StrictCarrierModel):
    """Typed structured content layer alongside plain-text body & optional CAS binary hash."""

    format: DocumentFormat = "markdown"
    sections: tuple[DocumentSection, ...] = Field(default=())
    summary: str = Field(default="")


class DocumentMetadata(_StrictCarrierModel):
    """Canonical structured metadata for mutable multi-version ``document`` entities."""

    path: str | None = None
    revision_kind: DocumentRevisionKind = "create"
    content_edit_count: int = Field(default=1, ge=1)
    structured_content: StructuredDocumentContent | None = None
    attachment_refs: tuple[VersionedAttachmentRef, ...] = Field(default=())
    custom_metadata: dict[str, Any] = Field(default_factory=dict)
    semantic_check: SemanticCheckRecord | None = None


class CommentAnchor(_StrictCarrierModel):
    section: str | None = None
    quote: str | None = None
    line_number: int | None = Field(default=None, ge=1)


class DocumentCommentMetadata(_StrictCarrierModel):
    """Append-only document comment metadata (``@mentions`` NEVER expand document ACL!)."""

    target_entity_id: str = Field(min_length=2)
    target_version: int = Field(ge=1)
    anchor: CommentAnchor | None = None
    mentioned_actor_ids: tuple[str, ...] = Field(default=())
    reply_to_comment_id: str | None = None


@dataclass(frozen=True)
class DocumentActionEntry:
    """One authoritative derived action in a document's non-spoofable operation ledger."""

    action_kind: DocumentActionKind
    actor_id: str
    at_time: datetime
    commit_seq: int
    version: int | None = None
    detail: str = ""


@dataclass(frozen=True)
class DocumentActionLedger:
    """Tamper-proof document operation ledger derived from versions, receipts & events."""

    entity_id: str
    current_version: int
    content_edit_count: int
    actions: tuple[DocumentActionEntry, ...]


def derive_document_action_ledger(
    *,
    entity_id: str,
    version_rows: Sequence[tuple[int, int, datetime, str, str, Mapping[str, Any]]],
    shown_rows: Sequence[tuple[str, int, datetime, int]] = (),
    event_rows: Sequence[tuple[str, int, datetime, str, Mapping[str, Any]]] = (),
) -> DocumentActionLedger:
    """Derive a document's true operation ledger strictly from authoritative kernel rows.

    - ``version_rows``: ``(version, commit_seq, occurred_at, actor_id, title, metadata_json)``
    - ``shown_rows``: ``(principal_id, version, at_sim_time, commit_seq)`` from
      ``visibility_receipts(receipt_kind='shown')``
    - ``event_rows``: ``(event_type, commit_seq, occurred_at, actor_id, payload_json)``
      (used for ``document_comment_added`` / ``document_comment_deleted`` entries).

    Guarantees: pure ACL updates (``revision_kind='acl_change'``) and pure renames
    (``revision_kind='rename'``), views, and comments NEVER increment ``content_edit_count``.
    """
    actions: list[DocumentActionEntry] = []
    content_edits = 0
    latest_ver = 0

    for ver, cseq, occ_at, actor_id, title, meta in version_rows:
        latest_ver = max(latest_ver, ver)
        raw_kind = meta.get("revision_kind")
        if raw_kind == "acl_change":
            act_kind: DocumentActionKind = "acl_change"
            detail = "acl_updated"
        elif raw_kind == "rename":
            act_kind = "rename"
            path_val = meta.get("path")
            detail = f"title={title!r}" + (f" path={path_val!r}" if path_val else "")
        elif raw_kind == "create" or (raw_kind is None and ver == 1):
            act_kind = "create"
            content_edits += 1
            detail = f"title={title!r}"
        else:
            act_kind = "edit"
            content_edits += 1
            detail = f"title={title!r}"
        actions.append(
            DocumentActionEntry(
                action_kind=act_kind,
                actor_id=actor_id,
                at_time=occ_at,
                commit_seq=cseq,
                version=ver,
                detail=detail,
            )
        )

    for principal_id, ver, at_sim_time, cseq in shown_rows:
        actions.append(
            DocumentActionEntry(
                action_kind="view",
                actor_id=principal_id,
                at_time=at_sim_time,
                commit_seq=cseq,
                version=ver,
                detail="shown",
            )
        )

    for ev_type, cseq, occ_at, actor_id, payload in event_rows:
        if ev_type == "document_comment_added":
            cid = str(payload.get("comment_id") or "")
            actions.append(
                DocumentActionEntry(
                    action_kind="comment",
                    actor_id=actor_id,
                    at_time=occ_at,
                    commit_seq=cseq,
                    version=int(payload["target_version"])
                    if isinstance(payload.get("target_version"), int)
                    else None,
                    detail=cid,
                )
            )
        elif ev_type == "document_comment_deleted":
            cid = str(payload.get("comment_id") or "")
            actions.append(
                DocumentActionEntry(
                    action_kind="comment_delete",
                    actor_id=actor_id,
                    at_time=occ_at,
                    commit_seq=cseq,
                    version=None,
                    detail=cid,
                )
            )

    actions.sort(key=lambda a: (a.at_time, a.commit_seq, a.action_kind, a.actor_id))
    return DocumentActionLedger(
        entity_id=entity_id,
        current_version=latest_ver,
        content_edit_count=content_edits,
        actions=tuple(actions),
    )


# ---------------------------------------------------------------------------
# Carrier 4: Three-Stage Meetings (Event -> Occupancy -> Transcript/Minutes)
# ---------------------------------------------------------------------------


class MeetingMetadata(_StrictCarrierModel):
    status: MeetingStatus = "scheduled"
    start_at: datetime
    end_at: datetime
    attendees: tuple[str, ...] = Field(min_length=1)
    room_id: str | None = None
    organizer_id: str = Field(min_length=2)
    completion_dedup_token: str = Field(min_length=1)
    reservation_ids: tuple[str, ...] = Field(default=())
    attachment_refs: tuple[VersionedAttachmentRef, ...] = Field(default=())
    completed_at: datetime | None = None
    cancelled_at: datetime | None = None
    cancel_reason: str | None = None
    minutes_entity_id: str | None = None
    transcript_entity_id: str | None = None

    @field_validator("start_at", "end_at")
    @classmethod
    def _check_meeting_bounds(cls, v: datetime, info: Any) -> datetime:
        return _require_aware(v, f"MeetingMetadata.{info.field_name}")


class TranscriptTurn(_StrictCarrierModel):
    speaker_id: str = Field(min_length=2)
    text: str = Field(min_length=1)
    offset_seconds: float = Field(ge=0.0)


class TranscriptMetadata(_StrictCarrierModel):
    """Stage-3 post-meeting transcript strictly gated to ``available_at >= meeting_end_at``."""

    meeting_id: str = Field(min_length=2)
    meeting_start_at: datetime
    meeting_end_at: datetime
    published_at: datetime
    participants: tuple[str, ...] = Field(min_length=1)
    generation_mode: TranscriptGenerationMode = "single_batch"
    turns: tuple[TranscriptTurn, ...] = Field(default=())
    word_count: int = Field(ge=1)
    words_per_minute: float = Field(ge=0.0)
    semantic_check: SemanticCheckRecord | None = None

    @field_validator("meeting_start_at", "meeting_end_at", "published_at")
    @classmethod
    def _check_tr_times(cls, v: datetime, info: Any) -> datetime:
        return _require_aware(v, f"TranscriptMetadata.{info.field_name}")


# ---------------------------------------------------------------------------
# Carrier 5: Non-Digital Venue Actions (Phone / In-Person / Site Visit / Field)
# ---------------------------------------------------------------------------


class VenueReceiptMetadata(_StrictCarrierModel):
    """Participant-only audit receipt for non-digital venue actions (never a public email)."""

    venue_kind: VenueKind
    location: str = Field(min_length=1)
    location_resource_id: str | None = None
    participants: tuple[str, ...] = Field(min_length=1)
    start_at: datetime
    end_at: datetime
    duration_minutes: float = Field(gt=0.0)
    outcome_summary: str = Field(min_length=1)
    referenced_entity_ids: tuple[str, ...] = Field(default=())
    reservation_ids: tuple[str, ...] = Field(default=())
    is_written_publication: Literal[False] = False
    semantic_check: SemanticCheckRecord | None = None

    @field_validator("start_at", "end_at")
    @classmethod
    def _check_venue_times(cls, v: datetime, info: Any) -> datetime:
        return _require_aware(v, f"VenueReceiptMetadata.{info.field_name}")


__all__ = [
    "KNOWLEDGE_COLLAB_EDGE_KINDS",
    "KNOWLEDGE_COLLAB_ENTITY_TYPES",
    "PROTECTED_DOCUMENT_METADATA_KEYS",
    "CommentAnchor",
    "DocumentActionEntry",
    "DocumentActionKind",
    "DocumentActionLedger",
    "DocumentCommentMetadata",
    "DocumentFormat",
    "DocumentMetadata",
    "DocumentRevisionKind",
    "DocumentSection",
    "ForwardReference",
    "MeetingMetadata",
    "MeetingStatus",
    "MessageKind",
    "MessageMetadata",
    "SemanticCheckRecord",
    "SemanticCheckStatus",
    "StructuredDocumentContent",
    "ThreadContext",
    "TranscriptGenerationMode",
    "TranscriptMetadata",
    "TranscriptTurn",
    "VenueKind",
    "VenueReceiptMetadata",
    "VersionedAttachmentRef",
    "derive_document_action_ledger",
    "group_thread_messages",
]
