"""Pure data contracts for unified read-only observation projections and ACL errors (TC-07)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pgcompany.contracts.hashing import canonical_sha256

NEUTRAL_UNAVAILABLE_MESSAGE: str = "Resource unavailable"

# Domain-neutral <namespace>:<slug> entity reference extractor (supports arbitrary DomainPacks
# such as po:2026_01, quote:alpha_1, rel:1.0, minutes:mtg:review while excluding URI/label keys).
_GENERIC_ENTITY_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_:/.-])"
    r"([a-z][a-z_]{1,15}:[a-z0-9](?:[a-z0-9_-]|[:.][a-z0-9])*)"
    r"(?![A-Za-z0-9_-]|[:.][a-z0-9])",
    flags=re.IGNORECASE,
)
_NON_ENTITY_REF_PREFIXES: frozenset[str] = frozenset(
    {
        "http",
        "https",
        "ftp",
        "mailto",
        "tel",
        "file",
        "data",
        "urn",
        "actor",
        "incomplete",
        "status",
        "error",
        "note",
        "owner",
        "requester",
        "source",
        "kind",
        "due",
        "artifact",
        "refs",
        "conf",
        "result",
        "message",
    }
)


def extract_entity_id_refs(text: str) -> set[str]:
    """Extract normalized lowercase ``<namespace>:<slug>`` entity references from free text."""
    if not text:
        return set()
    found: set[str] = set()
    for match in _GENERIC_ENTITY_ID_RE.finditer(text):
        token = match.group(1).lower()
        prefix = token.split(":", 1)[0]
        if prefix in _NON_ENTITY_REF_PREFIXES:
            continue
        found.add(token)
    return found


VisibilityReceiptKind = Literal["delivered", "shown", "import_preserved"]
MemoryRevocationMode = Literal["strict_revoke", "human_like"]
MemoryKind = Literal["episodic", "belief", "procedural", "summary"]


class AccessDeniedError(PermissionError):
    """Role-facing access denial that NEVER leaks private object titles, paths, or values."""

    def __init__(self, *, audit_reason: str) -> None:
        self.public_message: str = NEUTRAL_UNAVAILABLE_MESSAGE
        self.audit_reason: str = audit_reason
        super().__init__(NEUTRAL_UNAVAILABLE_MESSAGE)


class AuthorizationUnavailableError(RuntimeError):
    """Fail-Closed error raised when authorization resolution fails or times out."""

    def __init__(self, *, audit_reason: str) -> None:
        self.public_message: str = NEUTRAL_UNAVAILABLE_MESSAGE
        self.audit_reason: str = audit_reason
        super().__init__(NEUTRAL_UNAVAILABLE_MESSAGE)


@dataclass(frozen=True)
class ObservedAttachment:
    entity_id: str
    version: int
    entity_type: str
    title: str
    binary_sha256: str | None = None


@dataclass(frozen=True)
class ObservedRecord:
    """Role-visible entity projection (strictly excludes hidden ``origin_kind``)."""

    entity_id: str
    version: int
    entity_type: str
    title: str
    body_text: str
    summary_snippet: str
    parent_entity_id: str | None
    parent_title: str
    occurred_at: datetime
    available_at: datetime
    effective_time: datetime | None
    commit_seq: int
    actor_id: str
    binary_sha256: str | None
    metadata: dict[str, Any] = field(default_factory=dict)
    attachments: tuple[ObservedAttachment, ...] = ()


@dataclass(frozen=True)
class ObservedMemory:
    """Role-visible subjective memory item from Layer 3 (``actor_memories``)."""

    memory_id: UUID
    memory_kind: str
    content_text: str
    confidence: float | None
    observed_seq: int
    observed_at: datetime
    source_entity_refs: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObservedObligation:
    """Authoritative active/historical obligation ledger snapshot visible to an actor.

    Lives strictly in the kernel ``obligations`` table; subjective summaries in
    ``actor_memories`` can NEVER mutate this state.
    """

    obligation_id: str
    owner_id: str
    requester_id: str
    source_entity_id: str
    obligation_kind: str
    state: str
    due_at: datetime | None
    required_artifact: str | None
    witness_commit_seq: int | None
    cadence: dict[str, Any] | None = None


@dataclass(frozen=True)
class ObservationEnvelope:
    """Unified, deterministically ordered read-only projection returned by ``observe()``.

    Intentionally excludes internal execution flags (such as live vs historical query path)
    so private writes occurring after ``snapshot_seq`` never cause metadata side-channel diffs.
    """

    company_id: UUID
    principal_id: str
    snapshot_seq: int
    as_of: datetime
    policy_version: str
    records: tuple[ObservedRecord, ...]
    memories: tuple[ObservedMemory, ...] = ()
    truncated: bool = False

    def canonical_digest(self) -> str:
        """Return deterministic SHA-256 digest for byte-identical invariance assertions."""
        return canonical_sha256(self)
