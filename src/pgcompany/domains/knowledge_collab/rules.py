"""Deterministic hard carrier rules & optional fail-honest semantic write checker (TC-16).

Strictly separates:
1. **Deterministic Hard Checks** (zero false positives, ALWAYS fail-closed & rollback):
   - Version-pinned attachments (``entity_id``, ``version``, ``content_sha256``, ``binary_sha256``);
   - Cross-container thread isolation (private DM/channel replies NEVER bridge to public channels);
   - Multi-hop forward provenance preserving root author & original commitments;
   - Meeting transcript temporal (``available_at >= end_at``), speaker, and speech-rate physics;
   - Non-granting ``@mentions`` (never mutates ``acl_tokens``).
2. **Optional Semantic Write Check** (soft warnings, NEVER hard-blocks on service fault):
   - If the optional checker dependency raises/times out, records ``status="unverified"`` with
     ``error_kind`` instead of faking ``"passed"`` or breaking valid business commits.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import EdgeWrite
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE, ObservedRecord
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_INVALID_ARGUMENTS,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ERR_VERSION_CONFLICT,
    AuthorizedEntityHead,
    CompiledToolAction,
    RecipientCandidate,
    ToolCompileContext,
)
from pgcompany.domains.knowledge_collab._helpers import non_empty_str, parse_aware_iso
from pgcompany.domains.knowledge_collab.entities import (
    ForwardReference,
    SemanticCheckRecord,
    TranscriptTurn,
    VersionedAttachmentRef,
)

# Physical speaking-rate upper bound for meeting transcripts (Chapter 10):
# prevents a 15-minute standup from generating a 20,000-word essay while allowing short clips.
MAX_TRANSCRIPT_WPM: float = 300.0
MIN_TRANSCRIPT_WORD_ALLOWANCE: int = 300

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
_ATTACHMENT_CLAIM_RE = re.compile(
    r"(\bsee attached\b|\battached (?:file|doc|document|report|spreadsheet|deck)\b|"
    r"\bfind attached\b|见附件|已附(?:上)?附件)",
    flags=re.IGNORECASE,
)


def is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and _SHA256_HEX_RE.match(val) is not None


def count_speech_words(text: str) -> int:
    """Count spoken word units cleanly across both English/Latin words and CJK characters."""
    cjk_cnt = len(_CJK_CHAR_RE.findall(text))
    latin_cnt = len(_LATIN_WORD_RE.findall(text))
    return cjk_cnt + latin_cnt


# ---------------------------------------------------------------------------
# Hard Deterministic Rule 1: Version-Pinned Attachments
# ---------------------------------------------------------------------------


def validate_versioned_attachments(
    ctx: ToolCompileContext,
    src_entity_id: str,
    raw_attachments: Any,
) -> tuple[list[EdgeWrite], tuple[VersionedAttachmentRef, ...], CompiledToolAction | None]:
    """Validate & pin attachments to exact authorized ``(entity_id, version, hashes)``.

    Accepts either:
    - plain string ``"doc:budget"`` (auto-pinned to authorized version at ``(observed_seq, as_of)``)
    - explicit dict ``{"entity_id": "doc:budget", "version": 2}`` (hard-checked against authorized
      slice version; mismatch rejects with ``ERR_VERSION_CONFLICT``).
    """
    if raw_attachments is None:
        return [], (), None
    if not isinstance(raw_attachments, list):
        return (
            [],
            (),
            CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "attachments must be a list of entity IDs or {entity_id, version}",
            ),
        )

    parsed_requests: list[tuple[str, int | None]] = []
    seen_ids: set[str] = set()
    for item in raw_attachments:
        if isinstance(item, str):
            aid = non_empty_str(item)
            if aid is None:
                return (
                    [],
                    (),
                    CompiledToolAction.reject(
                        ERR_INVALID_ARGUMENTS, "attachment entity_id must be non-empty"
                    ),
                )
            req_ver: int | None = None
        elif isinstance(item, dict):
            aid = non_empty_str(item.get("entity_id"))
            raw_v = item.get("version")
            if aid is None:
                return (
                    [],
                    (),
                    CompiledToolAction.reject(
                        ERR_INVALID_ARGUMENTS, "attachment object requires non-empty entity_id"
                    ),
                )
            if raw_v is not None and (type(raw_v) is not int or raw_v < 1):
                return (
                    [],
                    (),
                    CompiledToolAction.reject(
                        ERR_INVALID_ARGUMENTS,
                        f"attachment {aid!r} version must be a positive integer",
                    ),
                )
            req_ver = raw_v
        else:
            return (
                [],
                (),
                CompiledToolAction.reject(
                    ERR_INVALID_ARGUMENTS,
                    "each attachment must be a string entity_id or {entity_id, version} object",
                ),
            )
        if aid not in seen_ids:
            seen_ids.add(aid)
            parsed_requests.append((aid, req_ver))

    parsed_requests.sort(key=lambda pair: pair[0])
    edges: list[EdgeWrite] = []
    refs: list[VersionedAttachmentRef] = []

    for att_id, req_ver in parsed_requests:
        rec = ctx.read_authorized_entity(att_id)
        if rec is None:
            return (
                [],
                (),
                CompiledToolAction.reject(ERR_ATTACHMENT_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE),
            )
        if req_ver is not None and rec.version != req_ver:
            return (
                [],
                (),
                CompiledToolAction.reject(
                    ERR_VERSION_CONFLICT,
                    f"Attachment {att_id!r} requested version {req_ver}, "
                    f"but authorized slice is version {rec.version}",
                ),
            )
        head = ctx.fetch_authorized_entity_head(att_id)
        csha = (
            head.content_sha256
            if head is not None and len(head.content_sha256) == 64
            else canonical_sha256(
                {
                    "entity_id": rec.entity_id,
                    "version": rec.version,
                    "title": rec.title,
                    "body_text": rec.body_text,
                    "binary_sha256": rec.binary_sha256,
                }
            )
        )
        ref = VersionedAttachmentRef(
            entity_id=rec.entity_id,
            version=rec.version,
            entity_type=rec.entity_type,
            title=rec.title,
            content_sha256=csha,
            binary_sha256=rec.binary_sha256,
        )
        refs.append(ref)
        edges.append(
            EdgeWrite(
                src_entity_id=src_entity_id,
                edge_kind="attaches",
                dst_entity_id=rec.entity_id,
                available_at=ctx.as_of,
                metadata={
                    "pinned_version": rec.version,
                    "content_sha256": csha,
                    "binary_sha256": rec.binary_sha256,
                },
            )
        )

    return edges, tuple(refs), None


# ---------------------------------------------------------------------------
# Hard Deterministic Rule 2: Cross-Container Thread Isolation
# ---------------------------------------------------------------------------


def validate_thread_container_boundary(
    ctx: ToolCompileContext,
    *,
    parent_rec: ObservedRecord,
    requested_channel_id: str | None,
) -> tuple[str | None, str, CompiledToolAction | None]:
    """Enforce strict container boundary on replies & compute canonical ``thread_root_id``.

    Returns ``(effective_channel_id, thread_root_id, rejection)``.
    Blocks:
    - Replying to a message inside container ``A`` while targeting a different container ``B``;
    - Bridging a private direct message (``channel_id is None``) into any shared channel!
    """
    raw_root = parent_rec.metadata.get("thread_root_id")
    thread_root_id = (
        raw_root.strip() if isinstance(raw_root, str) and raw_root.strip() else parent_rec.entity_id
    )
    raw_pch = parent_rec.metadata.get("channel_id")
    parent_channel_id = raw_pch.strip() if isinstance(raw_pch, str) and raw_pch.strip() else None

    if parent_rec.entity_type == "message":
        if parent_channel_id is not None:
            if requested_channel_id is not None and requested_channel_id != parent_channel_id:
                return (
                    None,
                    thread_root_id,
                    CompiledToolAction.reject(
                        ERR_UNAUTHORIZED_ACTION,
                        "Cannot reply across different channels/containers; "
                        "cross-container thread leak refused",
                    ),
                )
            if not ctx.is_actor_in_group(ctx.actor.actor_id, parent_channel_id):
                return (
                    None,
                    thread_root_id,
                    CompiledToolAction.reject(
                        ERR_UNAUTHORIZED_ACTION,
                        "Actor is not an active member of the thread's container",
                    ),
                )
            return parent_channel_id, thread_root_id, None

        # Parent message is a private DM/email (no shared channel): refuse bridging into a channel!
        if requested_channel_id is not None:
            return (
                None,
                thread_root_id,
                CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION,
                    "Cannot reply to a private message into a shared/public channel",
                ),
            )

    return requested_channel_id, thread_root_id, None


def validate_thread_recipient_boundary(
    ctx: ToolCompileContext,
    *,
    parent_rec: ObservedRecord,
    parent_channel_id: str | None,
    candidate: RecipientCandidate,
) -> CompiledToolAction | None:
    """Block cross-container thread leakage via ``recipients[]`` on replies (P1-4).

    - Container threads (``parent_channel_id is not None``): reject mail groups, any other
      channel/space/group, and any actor (internal or external) who is NOT an active member of
      ``parent_channel_id``;
    - Private DM/email threads (``parent_channel_id is None``): reject bridging into any shared
      dynamic container (``channel``/``space``/``team``/``org_unit``), and for chat DMs also
      reject ``mail_group`` broadcasts.
    """
    if parent_rec.entity_type != "message":
        return None

    if parent_channel_id is not None:
        if candidate.target_kind == "mail_group":
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION,
                "Cannot broadcast a container thread reply to a mail group",
            )
        if candidate.target_kind == "actor":
            if not ctx.is_actor_in_group(candidate.target_id, parent_channel_id):
                return CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION,
                    f"Cannot add non-member {candidate.target_id!r} to replies in "
                    f"container {parent_channel_id!r}",
                )
            return None
        if candidate.target_id != parent_channel_id:
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION,
                f"Cannot bridge container thread from {parent_channel_id!r} into "
                f"{candidate.target_id!r}",
            )
        return None

    # Private DM / email thread (parent_channel_id is None)
    if candidate.target_kind not in ("actor", "mail_group"):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            f"Cannot bridge private message reply into shared container {candidate.target_id!r}",
        )
    if candidate.target_kind == "mail_group" and parent_rec.metadata.get("message_kind") == "chat":
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            "Cannot broadcast a private chat DM reply to a mail group",
        )
    return None


# ---------------------------------------------------------------------------
# Hard Deterministic Rule 3: Multi-Hop Forward Provenance (Zero Commitment Transfer)
# ---------------------------------------------------------------------------


def validate_forward_source(
    ctx: ToolCompileContext,
    forward_of_entity_id: str,
) -> tuple[ObservedRecord | None, ForwardReference | None, CompiledToolAction | None]:
    """Validate forward target and preserve root author provenance across multi-hop chains."""
    orig = ctx.read_authorized_entity(forward_of_entity_id)
    if orig is None:
        return (
            None,
            None,
            CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE),
        )
    if orig.entity_type != "message":
        return (
            None,
            None,
            CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                f"Only message entities can be forwarded; {forward_of_entity_id!r} "
                f"has type {orig.entity_type!r}",
            ),
        )

    prior_fwd = orig.metadata.get("forward_ref")
    if isinstance(prior_fwd, dict):
        root_author = str(prior_fwd.get("original_author_id") or orig.actor_id)
        root_entity = str(prior_fwd.get("original_entity_id") or orig.entity_id)
        parsed_orig_at = parse_aware_iso(prior_fwd.get("original_occurred_at"))
        root_occurred = parsed_orig_at if parsed_orig_at is not None else orig.occurred_at
        raw_obs = prior_fwd.get("preserved_obligation_ids", ())
        preserved_obs = tuple(str(x) for x in raw_obs) if isinstance(raw_obs, (list, tuple)) else ()
    else:
        root_author = orig.actor_id
        root_entity = orig.entity_id
        root_occurred = orig.occurred_at
        raw_src_obs = orig.metadata.get("delegated_obligation_ids", ())
        preserved_obs = (
            tuple(str(x) for x in raw_src_obs) if isinstance(raw_src_obs, (list, tuple)) else ()
        )

    fwd_ref = ForwardReference(
        source_entity_id=orig.entity_id,
        source_version=orig.version,
        source_sender_id=orig.actor_id,
        original_author_id=root_author,
        original_entity_id=root_entity,
        original_occurred_at=root_occurred,
        preserved_obligation_ids=preserved_obs,
    )
    return orig, fwd_ref, None


# ---------------------------------------------------------------------------
# Hard Deterministic Rule 4: Non-Granting @Mentions
# ---------------------------------------------------------------------------


def resolve_non_granting_mentions(
    ctx: ToolCompileContext,
    src_entity_id: str,
    raw_mentions: Any,
) -> tuple[tuple[str, ...], list[EdgeWrite], CompiledToolAction | None]:
    """Resolve ``mentions`` refs into ``mentions`` edges WITHOUT EVER expanding ``acl_tokens``."""
    if raw_mentions is None:
        return (), [], None
    if not isinstance(raw_mentions, list):
        return (
            (),
            [],
            CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "mentions must be a list of actor refs"
            ),
        )
    mentioned_ids: list[str] = []
    seen: set[str] = set()
    for item in raw_mentions:
        ref = non_empty_str(item)
        if ref is None:
            return (
                (),
                [],
                CompiledToolAction.reject(
                    ERR_INVALID_ARGUMENTS, "mentions entries must be non-empty strings"
                ),
            )
        res = ctx.resolve_recipient(ref)
        if res.status == "ambiguous":
            return (
                (),
                [],
                CompiledToolAction.reject(
                    ERR_AMBIGUOUS_RECIPIENT,
                    f"Mention {ref!r} matches {res.ambiguous_count} principals; use explicit ID",
                ),
            )
        if (
            res.status != "resolved"
            or res.candidate is None
            or res.candidate.target_kind != "actor"
        ):
            return (
                (),
                [],
                CompiledToolAction.reject(
                    ERR_RECIPIENT_NOT_FOUND, f"Mentioned actor {ref!r} not found"
                ),
            )
        aid = res.candidate.target_id
        if aid not in seen:
            seen.add(aid)
            mentioned_ids.append(aid)

    mentioned_ids.sort()
    edges = [
        EdgeWrite(
            src_entity_id=src_entity_id,
            edge_kind="mentions",
            dst_entity_id=aid,
            available_at=ctx.as_of,
            metadata={"grants_access": False},
        )
        for aid in mentioned_ids
    ]
    return tuple(mentioned_ids), edges, None


# ---------------------------------------------------------------------------
# Hard Deterministic Rule 5: Meeting Transcript Temporal & Speech-Rate Physics
# ---------------------------------------------------------------------------


def validate_transcript_physics(
    *,
    meeting_head: AuthorizedEntityHead,
    transcript_body: str,
    raw_turns: Any,
    transcript_available_at: datetime,
    as_of: datetime,
) -> tuple[tuple[TranscriptTurn, ...], int, float, CompiledToolAction | None]:
    """Validate Stage-3 transcript timing, attendee speakers, and physical word-rate bounds."""
    status = meeting_head.metadata.get("status")
    if status == "cancelled":
        return (
            (),
            0,
            0.0,
            CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                f"Cannot publish transcript for cancelled meeting {meeting_head.entity_id!r}",
            ),
        )
    start_at = parse_aware_iso(meeting_head.metadata.get("start_at"))
    end_at = parse_aware_iso(meeting_head.metadata.get("end_at"))
    if start_at is None or end_at is None or not (start_at < end_at):
        return (
            (),
            0,
            0.0,
            CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                f"Meeting {meeting_head.entity_id!r} lacks valid start_at < end_at metadata",
            ),
        )
    if as_of < end_at:
        return (
            (),
            0,
            0.0,
            CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "Cannot publish meeting transcript before meeting end_at timestamp",
            ),
        )
    if transcript_available_at < end_at or transcript_available_at < as_of:
        return (
            (),
            0,
            0.0,
            CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "transcript_available_at must be >= meeting end_at and >= as_of",
            ),
        )

    duration_sec = (end_at - start_at).total_seconds()
    duration_min = max(duration_sec / 60.0, 0.01)

    allowed_speakers: set[str] = set()
    raw_att = meeting_head.metadata.get("attendees")
    if isinstance(raw_att, list):
        allowed_speakers.update(str(a) for a in raw_att)
    org_id = meeting_head.metadata.get("organizer_id")
    if isinstance(org_id, str) and org_id:
        allowed_speakers.add(org_id)

    parsed_turns: list[TranscriptTurn] = []
    if raw_turns is not None:
        if not isinstance(raw_turns, list):
            return (
                (),
                0,
                0.0,
                CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "turns must be a list of objects"),
            )
        for idx, item in enumerate(raw_turns):
            if not isinstance(item, dict):
                return (
                    (),
                    0,
                    0.0,
                    CompiledToolAction.reject(
                        ERR_INVALID_ARGUMENTS, f"turns[{idx}] must be an object"
                    ),
                )
            spk = non_empty_str(item.get("speaker_id"))
            txt = non_empty_str(item.get("text"))
            off = item.get("offset_seconds", 0.0)
            if (
                spk is None
                or txt is None
                or not isinstance(off, (int, float))
                or isinstance(off, bool)
            ):
                return (
                    (),
                    0,
                    0.0,
                    CompiledToolAction.reject(
                        ERR_INVALID_ARGUMENTS,
                        f"turns[{idx}] requires speaker_id, text, and numeric offset_seconds",
                    ),
                )
            if allowed_speakers and spk not in allowed_speakers:
                return (
                    (),
                    0,
                    0.0,
                    CompiledToolAction.reject(
                        ERR_INVALID_ARGUMENTS,
                        f"Transcript speaker {spk!r} was not a participant of "
                        f"meeting {meeting_head.entity_id!r}",
                    ),
                )
            if float(off) < 0.0 or float(off) > duration_sec:
                return (
                    (),
                    0,
                    0.0,
                    CompiledToolAction.reject(
                        ERR_INVALID_ARGUMENTS,
                        f"turns[{idx}].offset_seconds={off} outside meeting duration "
                        f"[0, {duration_sec:.1f}]",
                    ),
                )
            parsed_turns.append(TranscriptTurn(speaker_id=spk, text=txt, offset_seconds=float(off)))

    turns_words = count_speech_words(" ".join(t.text for t in parsed_turns)) if parsed_turns else 0
    body_words = count_speech_words(transcript_body) if transcript_body.strip() else 0
    word_count = max(1, turns_words, body_words)
    max_allowed_words = max(MIN_TRANSCRIPT_WORD_ALLOWANCE, int(duration_min * MAX_TRANSCRIPT_WPM))
    if word_count > max_allowed_words:
        return (
            (),
            word_count,
            round(word_count / duration_min, 2),
            CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                f"Transcript word_count={word_count} exceeds physical limit "
                f"{max_allowed_words} for a {duration_min:.1f}-minute meeting",
            ),
        )
    wpm = round(word_count / duration_min, 2)
    return tuple(parsed_turns), word_count, wpm, None


# ---------------------------------------------------------------------------
# Optional Semantic Write Checker (Fail-Honest -> status='unverified')
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticWriteDraft:
    """Carrier draft passed to an optional ``SemanticWriteChecker`` before commit."""

    carrier_kind: str
    actor_id: str
    title: str
    body_text: str
    attachment_refs: tuple[VersionedAttachmentRef, ...]
    as_of: datetime
    effective_time: datetime | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class SemanticWriteChecker(Protocol):
    """Optional soft semantic consistency checker (NEVER hard-blocks on infra faults)."""

    @property
    def checker_id(self) -> str: ...

    def check(self, draft: SemanticWriteDraft) -> SemanticCheckRecord: ...


class HeuristicSemanticChecker:
    """Zero-LLM lightweight semantic soft-check flagging obvious body-vs-attachment mismatches."""

    @property
    def checker_id(self) -> str:
        return "heuristic_v1"

    def check(self, draft: SemanticWriteDraft) -> SemanticCheckRecord:
        findings: list[str] = []
        if not draft.attachment_refs and _ATTACHMENT_CLAIM_RE.search(draft.body_text):
            findings.append("body_claims_attachment_but_attachment_refs_empty")
        if findings:
            return SemanticCheckRecord(
                status="flagged",
                checker_id=self.checker_id,
                findings=tuple(findings),
            )
        return SemanticCheckRecord(status="passed", checker_id=self.checker_id)


def run_optional_semantic_check(
    checker: SemanticWriteChecker | None,
    draft: SemanticWriteDraft,
) -> SemanticCheckRecord:
    """Execute optional semantic check; on ANY dependency error record ``status='unverified'``."""
    if checker is None:
        return SemanticCheckRecord(status="skipped", checker_id="none")
    cid = getattr(checker, "checker_id", type(checker).__name__)
    try:
        return checker.check(draft)
    except Exception as exc:  # noqa: BLE001 — fail-honest soft-check boundary!
        return SemanticCheckRecord(
            status="unverified",
            checker_id=str(cid),
            findings=(),
            error_kind=type(exc).__name__,
        )


__all__ = [
    "MAX_TRANSCRIPT_WPM",
    "MIN_TRANSCRIPT_WORD_ALLOWANCE",
    "HeuristicSemanticChecker",
    "SemanticWriteChecker",
    "SemanticWriteDraft",
    "count_speech_words",
    "is_valid_sha256_hex",
    "resolve_non_granting_mentions",
    "run_optional_semantic_check",
    "validate_forward_source",
    "validate_thread_container_boundary",
    "validate_thread_recipient_boundary",
    "validate_transcript_physics",
    "validate_versioned_attachments",
]
