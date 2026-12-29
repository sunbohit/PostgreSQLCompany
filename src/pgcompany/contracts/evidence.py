"""Pure data contracts for record pagination, EvidenceBundle, and completeness proofs (TC-20).

Design invariants:
1. ``R1-CONTRACTS-PURE``: depends ONLY on stdlib and sibling ``pgcompany.contracts`` modules.
2. 100% JSON-serializable (with lossless ``to_dict()`` / ``from_dict()``) so ``TC-21``
   seven-element ``TaskContract`` and PostgreSQL ``task_cases.bundle_json`` embed frozen
   ``EvidenceBundle`` and ``ScopeCompletenessReceipt`` directly.
3. Fail-closed completeness invariants enforced in ``__post_init__``: ``exhaustive=True`` is
   structurally impossible when ``truncated=True``, ``watermarks_caught_up=False``,
   ``has_partial_reads=True``, or any ``non_exhaustive_reasons`` exist.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.retrieval import CharSpan

InclusionReason = Literal["seed", "edge_expansion", "attachment", "parent_context"]
ScopeKind = Literal[
    "org_reporting_tree",
    "group_hierarchy",
    "project_graph",
    "entity_scope",
    "keyword_search",
]

_VALID_INCLUSION_REASONS: frozenset[str] = frozenset(
    {"seed", "edge_expansion", "attachment", "parent_context"}
)
_VALID_SCOPE_KINDS: frozenset[str] = frozenset(
    {
        "org_reporting_tree",
        "group_hierarchy",
        "project_graph",
        "entity_scope",
        "keyword_search",
    }
)


class EvidenceError(RuntimeError):
    """Base error for evidence reading, freezing, and completeness proofs."""


class PartialReadProofError(EvidenceError):
    """Raised fail-closed when a negative existence proof relies on a ``partial`` document read."""


class IncompleteScopeProofError(EvidenceError):
    """Raised fail-closed when ``exhaustive=True`` is requested on a non-exhaustive/lagging scan."""


def _parse_aware_dt(raw: str | datetime, field_name: str) -> datetime:
    dt = raw if isinstance(raw, datetime) else datetime.fromisoformat(str(raw))
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return dt


def merge_char_spans(
    spans: Sequence[CharSpan],
    *,
    total_chars: int,
) -> tuple[CharSpan, ...]:
    """Validate, sort, and coalesce overlapping/adjacent character spans in ``[0, total]``."""
    if type(total_chars) is not int or total_chars < 0:
        raise ValueError(f"total_chars must be a non-negative int, got {total_chars!r}")
    if not spans:
        return ()
    for sp in spans:
        if sp.char_end > total_chars:
            raise ValueError(
                f"CharSpan [{sp.char_start}, {sp.char_end}) exceeds total_chars={total_chars}"
            )
    ordered = sorted(spans, key=lambda s: (s.char_start, s.char_end))
    merged: list[CharSpan] = []
    for sp in ordered:
        if not merged:
            merged.append(sp)
            continue
        prev = merged[-1]
        if sp.char_start <= prev.char_end:
            merged[-1] = CharSpan(prev.char_start, max(prev.char_end, sp.char_end))
        else:
            merged.append(sp)
    return tuple(merged)


@dataclass(frozen=True)
class OutlineSection:
    """Navigable structural section landmark inside a record's ``body_text``."""

    heading: str
    level: int
    char_start: int
    char_end: int

    def __post_init__(self) -> None:
        if not self.heading.strip():
            raise ValueError("OutlineSection.heading must be non-empty")
        if type(self.level) is not int or not (1 <= self.level <= 6):
            raise ValueError(f"OutlineSection.level must be in [1, 6], got {self.level!r}")
        if type(self.char_start) is not int or self.char_start < 0:
            raise ValueError(f"OutlineSection.char_start must be >= 0, got {self.char_start!r}")
        if type(self.char_end) is not int or self.char_end < self.char_start:
            raise ValueError(
                f"OutlineSection.char_end ({self.char_end!r}) must be >= "
                f"char_start ({self.char_start!r})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "heading": self.heading,
            "level": self.level,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OutlineSection:
        return cls(
            heading=str(data["heading"]),
            level=int(data["level"]),
            char_start=int(data["char_start"]),
            char_end=int(data["char_end"]),
        )


@dataclass(frozen=True)
class ReadCoverage:
    """Honest, normalized character-span coverage tracker for a single entity version."""

    total_chars: int
    spans: tuple[CharSpan, ...] = ()

    def __post_init__(self) -> None:
        merged = merge_char_spans(self.spans, total_chars=self.total_chars)
        object.__setattr__(self, "spans", merged)

    @property
    def covered_chars(self) -> int:
        return sum(sp.char_end - sp.char_start for sp in self.spans)

    @property
    def is_full(self) -> bool:
        if self.total_chars == 0:
            return True
        return (
            len(self.spans) == 1
            and self.spans[0].char_start == 0
            and self.spans[0].char_end == self.total_chars
        )

    @property
    def coverage_ratio(self) -> float:
        if self.total_chars == 0:
            return 1.0
        return self.covered_chars / self.total_chars

    @property
    def read_scope(self) -> str:
        """Human- and machine-readable coverage tag: ``full`` or ``partial(start..end/total)``."""
        if self.is_full:
            return "full"
        if not self.spans:
            return f"partial(0..0/{self.total_chars})"
        span_desc = ",".join(f"{s.char_start}..{s.char_end}" for s in self.spans)
        return f"partial({span_desc}/{self.total_chars})"

    def union(self, extra_spans: Sequence[CharSpan]) -> ReadCoverage:
        return ReadCoverage(total_chars=self.total_chars, spans=(*self.spans, *extra_spans))

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_chars": self.total_chars,
            "spans": [{"char_start": s.char_start, "char_end": s.char_end} for s in self.spans],
            "read_scope": self.read_scope,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReadCoverage:
        raw_spans = data.get("spans", ())
        spans = tuple(
            CharSpan(char_start=int(s["char_start"]), char_end=int(s["char_end"]))
            for s in raw_spans
        )
        return cls(total_chars=int(data["total_chars"]), spans=spans)


@dataclass(frozen=True)
class RecordPage:
    """Single paginated/positioned read returned by ``read_record_page()``."""

    company_id: UUID
    principal_id: str
    snapshot_seq: int
    as_of: datetime
    entity_id: str
    version: int
    entity_type: str
    title: str
    parent_entity_id: str | None
    parent_title: str
    commit_seq: int
    occurred_at: datetime
    available_at: datetime
    effective_time: datetime | None
    actor_id: str
    content_sha256: str
    binary_sha256: str | None
    metadata: dict[str, Any]
    total_chars: int
    returned_span: CharSpan
    text: str
    outline: tuple[OutlineSection, ...]
    read_scope: str
    has_more: bool
    next_char_start: int | None
    is_long_document: bool


@dataclass(frozen=True)
class EvidenceExcerpt:
    """Exact character-offset text excerpt preserved inside a frozen ``EvidenceRecord``."""

    span: CharSpan
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "char_start": self.span.char_start,
            "char_end": self.span.char_end,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceExcerpt:
        return cls(
            span=CharSpan(char_start=int(data["char_start"]), char_end=int(data["char_end"])),
            text=str(data["text"]),
        )


@dataclass(frozen=True)
class VersionChainEntry:
    """Authorized historical version summary in an entity's evolution chain ``v1 -> v2 -> ...``."""

    version: int
    commit_seq: int
    occurred_at: datetime
    available_at: datetime
    actor_id: str
    title: str
    content_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "commit_seq": self.commit_seq,
            "occurred_at": self.occurred_at.isoformat(),
            "available_at": self.available_at.isoformat(),
            "actor_id": self.actor_id,
            "title": self.title,
            "content_sha256": self.content_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VersionChainEntry:
        return cls(
            version=int(data["version"]),
            commit_seq=int(data["commit_seq"]),
            occurred_at=_parse_aware_dt(data["occurred_at"], "occurred_at"),
            available_at=_parse_aware_dt(data["available_at"], "available_at"),
            actor_id=str(data["actor_id"]),
            title=str(data["title"]),
            content_sha256=str(data["content_sha256"]),
        )


@dataclass(frozen=True)
class EvidenceEdge:
    """Authorized bitemporal relationship edge whose BOTH endpoints are visible in the bundle."""

    src_entity_id: str
    edge_kind: str
    dst_entity_id: str
    commit_seq: int
    available_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_entity_id": self.src_entity_id,
            "edge_kind": self.edge_kind,
            "dst_entity_id": self.dst_entity_id,
            "commit_seq": self.commit_seq,
            "available_at": self.available_at.isoformat(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceEdge:
        return cls(
            src_entity_id=str(data["src_entity_id"]),
            edge_kind=str(data["edge_kind"]),
            dst_entity_id=str(data["dst_entity_id"]),
            commit_seq=int(data["commit_seq"]),
            available_at=_parse_aware_dt(data["available_at"], "available_at"),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(frozen=True)
class EvidenceRecord:
    """Single immutable, hash-bound evidence item inside a frozen ``EvidenceBundle``."""

    entity_id: str
    version: int
    entity_type: str
    title: str
    parent_entity_id: str | None
    parent_title: str
    commit_seq: int
    occurred_at: datetime
    available_at: datetime
    effective_time: datetime | None
    actor_id: str
    content_sha256: str
    binary_sha256: str | None
    coverage: ReadCoverage
    excerpts: tuple[EvidenceExcerpt, ...]
    outline: tuple[OutlineSection, ...] = ()
    version_chain: tuple[VersionChainEntry, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    inclusion_reason: InclusionReason = "seed"
    hop_distance: int = 0

    def __post_init__(self) -> None:
        if not self.entity_id.strip():
            raise ValueError("EvidenceRecord.entity_id must be non-empty")
        if self.inclusion_reason not in _VALID_INCLUSION_REASONS:
            raise ValueError(f"Unsupported inclusion_reason={self.inclusion_reason!r}")
        if type(self.hop_distance) is not int or self.hop_distance < 0:
            raise ValueError(f"hop_distance must be >= 0, got {self.hop_distance!r}")
        if len(self.content_sha256) != 64:
            raise ValueError(f"content_sha256 must be 64 hex chars, got {self.content_sha256!r}")
        # Enforce strictly ascending, non-overlapping excerpts matching coverage.spans (P1 #4)
        prev_end = -1
        for ex in self.excerpts:
            expected_len = ex.span.char_end - ex.span.char_start
            if len(ex.text) != expected_len:
                raise ValueError(
                    f"EvidenceExcerpt text length {len(ex.text)} does not match "
                    f"span [{ex.span.char_start}, {ex.span.char_end})"
                )
            if self.coverage.total_chars > 0 and expected_len == 0:
                raise ValueError(
                    f"Empty EvidenceExcerpt [{ex.span.char_start}, {ex.span.char_end}) "
                    "is forbidden for non-empty documents"
                )
            if ex.span.char_start < prev_end:
                raise ValueError(
                    "EvidenceRecord.excerpts must be strictly ordered and non-overlapping "
                    f"(got [{ex.span.char_start}, {ex.span.char_end}) after {prev_end})"
                )
            prev_end = ex.span.char_end

        excerpt_spans = tuple(ex.span for ex in self.excerpts)
        if self.coverage.total_chars == 0:
            if excerpt_spans not in ((), (CharSpan(0, 0),)):
                raise ValueError(
                    "Empty document EvidenceRecord may only contain empty or [0, 0) excerpt"
                )
        else:
            merged_excerpts = merge_char_spans(excerpt_spans, total_chars=self.coverage.total_chars)
            if merged_excerpts != self.coverage.spans:
                raise ValueError(
                    f"EvidenceRecord.excerpts coverage {merged_excerpts!r} does not match "
                    f"declared coverage.spans {self.coverage.spans!r}"
                )

    @property
    def read_scope(self) -> str:
        return self.coverage.read_scope

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "version": self.version,
            "entity_type": self.entity_type,
            "title": self.title,
            "parent_entity_id": self.parent_entity_id,
            "parent_title": self.parent_title,
            "commit_seq": self.commit_seq,
            "occurred_at": self.occurred_at.isoformat(),
            "available_at": self.available_at.isoformat(),
            "effective_time": self.effective_time.isoformat() if self.effective_time else None,
            "actor_id": self.actor_id,
            "content_sha256": self.content_sha256,
            "binary_sha256": self.binary_sha256,
            "coverage": self.coverage.to_dict(),
            "read_scope": self.read_scope,
            "excerpts": [ex.to_dict() for ex in self.excerpts],
            "outline": [sec.to_dict() for sec in self.outline],
            "version_chain": [vc.to_dict() for vc in self.version_chain],
            "metadata": dict(self.metadata),
            "inclusion_reason": self.inclusion_reason,
            "hop_distance": self.hop_distance,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceRecord:
        eff_raw = data.get("effective_time")
        return cls(
            entity_id=str(data["entity_id"]),
            version=int(data["version"]),
            entity_type=str(data["entity_type"]),
            title=str(data["title"]),
            parent_entity_id=(
                str(data["parent_entity_id"]) if data.get("parent_entity_id") is not None else None
            ),
            parent_title=str(data.get("parent_title", "")),
            commit_seq=int(data["commit_seq"]),
            occurred_at=_parse_aware_dt(data["occurred_at"], "occurred_at"),
            available_at=_parse_aware_dt(data["available_at"], "available_at"),
            effective_time=(
                _parse_aware_dt(eff_raw, "effective_time") if eff_raw is not None else None
            ),
            actor_id=str(data["actor_id"]),
            content_sha256=str(data["content_sha256"]),
            binary_sha256=(
                str(data["binary_sha256"]) if data.get("binary_sha256") is not None else None
            ),
            coverage=ReadCoverage.from_dict(data["coverage"]),
            excerpts=tuple(EvidenceExcerpt.from_dict(ex) for ex in data.get("excerpts", ())),
            outline=tuple(OutlineSection.from_dict(s) for s in data.get("outline", ())),
            version_chain=tuple(
                VersionChainEntry.from_dict(vc) for vc in data.get("version_chain", ())
            ),
            metadata=dict(data.get("metadata", {})),
            inclusion_reason=data.get("inclusion_reason", "seed"),
            hop_distance=int(data.get("hop_distance", 0)),
        )


@dataclass(frozen=True)
class ScannedEntityRef:
    """Audit trace of one entity inspected during a scope completeness scan."""

    entity_id: str
    version: int
    content_sha256: str
    read_scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "version": self.version,
            "content_sha256": self.content_sha256,
            "read_scope": self.read_scope,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScannedEntityRef:
        return cls(
            entity_id=str(data["entity_id"]),
            version=int(data["version"]),
            content_sha256=str(data["content_sha256"]),
            read_scope=str(data["read_scope"]),
        )


@dataclass(frozen=True)
class ScopeCompletenessReceipt:
    """Cryptographically hashed proof of exhaustive vs non-exhaustive scope inspection.

    Fail-closed contract invariant: ``exhaustive=True`` is ONLY constructible when:
    - ``scope_kind != "keyword_search"`` (Top-K keyword search can NEVER prove absence),
    - ``truncated is False``,
    - ``watermarks_caught_up is True``,
    - ``has_partial_reads is False``, and
    - ``non_exhaustive_reasons == ()``.
    """

    company_id: UUID
    principal_id: str
    snapshot_seq: int
    as_of: datetime
    policy_version: str
    scope_kind: ScopeKind
    root_ids: tuple[str, ...]
    edge_kinds: tuple[str, ...]
    time_window_start: datetime | None
    time_window_end: datetime | None
    entity_types: tuple[str, ...] | None
    scanned_scope_ids: tuple[str, ...]
    scanned_entities: tuple[ScannedEntityRef, ...]
    matched_entity_ids: tuple[str, ...]
    predicate_description: str
    bm25_seq: int
    embed_seq: int
    required_entity_seq: int
    watermarks_caught_up: bool
    truncated: bool
    has_partial_reads: bool
    exhaustive: bool
    non_exhaustive_reasons: tuple[str, ...] = ()
    receipt_sha256: str = ""

    def __post_init__(self) -> None:
        if self.scope_kind not in _VALID_SCOPE_KINDS:
            raise ValueError(f"Unsupported scope_kind={self.scope_kind!r}")
        if self.as_of.tzinfo is None:
            raise ValueError("ScopeCompletenessReceipt.as_of must be timezone-aware")
        if self.time_window_start is not None and self.time_window_start.tzinfo is None:
            raise ValueError("time_window_start must be timezone-aware")
        if self.time_window_end is not None and self.time_window_end.tzinfo is None:
            raise ValueError("time_window_end must be timezone-aware")
        if self.exhaustive:
            if self.scope_kind == "keyword_search":
                raise ValueError("Top-K keyword_search receipt can NEVER have exhaustive=True")
            if self.truncated:
                raise ValueError("Truncated scan cannot have exhaustive=True")
            if not self.watermarks_caught_up:
                raise ValueError("Lagging index watermarks cannot have exhaustive=True")
            if self.has_partial_reads:
                raise ValueError("Partial document reads cannot have exhaustive=True")
            if self.non_exhaustive_reasons:
                raise ValueError(
                    "Receipt with non_exhaustive_reasons cannot have exhaustive=True: "
                    f"{self.non_exhaustive_reasons!r}"
                )
        computed = self.compute_sha256()
        if not self.receipt_sha256:
            object.__setattr__(self, "receipt_sha256", computed)
        elif self.receipt_sha256 != computed:
            raise ValueError(
                f"ScopeCompletenessReceipt sha256 mismatch: expected {computed}, "
                f"got {self.receipt_sha256}"
            )

    def _hashable_payload(self) -> dict[str, Any]:
        return {
            "company_id": str(self.company_id),
            "principal_id": self.principal_id,
            "snapshot_seq": self.snapshot_seq,
            "as_of": self.as_of.isoformat(),
            "policy_version": self.policy_version,
            "scope_kind": self.scope_kind,
            "root_ids": list(self.root_ids),
            "edge_kinds": list(self.edge_kinds),
            "time_window_start": (
                self.time_window_start.isoformat() if self.time_window_start else None
            ),
            "time_window_end": self.time_window_end.isoformat() if self.time_window_end else None,
            "entity_types": list(self.entity_types) if self.entity_types is not None else None,
            "scanned_scope_ids": list(self.scanned_scope_ids),
            "scanned_entities": [e.to_dict() for e in self.scanned_entities],
            "matched_entity_ids": list(self.matched_entity_ids),
            "predicate_description": self.predicate_description,
            "bm25_seq": self.bm25_seq,
            "embed_seq": self.embed_seq,
            "required_entity_seq": self.required_entity_seq,
            "watermarks_caught_up": self.watermarks_caught_up,
            "truncated": self.truncated,
            "has_partial_reads": self.has_partial_reads,
            "exhaustive": self.exhaustive,
            "non_exhaustive_reasons": list(self.non_exhaustive_reasons),
        }

    def compute_sha256(self) -> str:
        return canonical_sha256(self._hashable_payload())

    @property
    def proves_absence(self) -> bool:
        """True iff this receipt exhaustively proves ZERO matching records in scope."""
        return self.exhaustive and len(self.matched_entity_ids) == 0

    def to_dict(self) -> dict[str, Any]:
        out = self._hashable_payload()
        out["receipt_sha256"] = self.receipt_sha256
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScopeCompletenessReceipt:
        tws = data.get("time_window_start")
        twe = data.get("time_window_end")
        etypes = data.get("entity_types")
        return cls(
            company_id=UUID(str(data["company_id"])),
            principal_id=str(data["principal_id"]),
            snapshot_seq=int(data["snapshot_seq"]),
            as_of=_parse_aware_dt(data["as_of"], "as_of"),
            policy_version=str(data["policy_version"]),
            scope_kind=data["scope_kind"],
            root_ids=tuple(str(x) for x in data.get("root_ids", ())),
            edge_kinds=tuple(str(x) for x in data.get("edge_kinds", ())),
            time_window_start=_parse_aware_dt(tws, "time_window_start") if tws else None,
            time_window_end=_parse_aware_dt(twe, "time_window_end") if twe else None,
            entity_types=tuple(str(x) for x in etypes) if etypes is not None else None,
            scanned_scope_ids=tuple(str(x) for x in data.get("scanned_scope_ids", ())),
            scanned_entities=tuple(
                ScannedEntityRef.from_dict(e) for e in data.get("scanned_entities", ())
            ),
            matched_entity_ids=tuple(str(x) for x in data.get("matched_entity_ids", ())),
            predicate_description=str(data["predicate_description"]),
            bm25_seq=int(data["bm25_seq"]),
            embed_seq=int(data["embed_seq"]),
            required_entity_seq=int(data["required_entity_seq"]),
            watermarks_caught_up=bool(data["watermarks_caught_up"]),
            truncated=bool(data["truncated"]),
            has_partial_reads=bool(data["has_partial_reads"]),
            exhaustive=bool(data["exhaustive"]),
            non_exhaustive_reasons=tuple(str(x) for x in data.get("non_exhaustive_reasons", ())),
            receipt_sha256=str(data.get("receipt_sha256", "")),
        )


@dataclass(frozen=True)
class EvidenceBundle:
    """Frozen, cryptographically hash-bound evidence snapshot anchored to ``(W, P, S, T, PV)``."""

    company_id: UUID
    principal_id: str
    snapshot_seq: int
    as_of: datetime
    policy_version: str
    bm25_seq: int
    embed_seq: int
    records: tuple[EvidenceRecord, ...]
    edges: tuple[EvidenceEdge, ...] = ()
    completeness_receipts: tuple[ScopeCompletenessReceipt, ...] = ()
    graph_truncated: bool = False
    bundle_sha256: str = ""

    def __post_init__(self) -> None:
        if not self.principal_id.strip():
            raise ValueError("EvidenceBundle.principal_id must be non-empty")
        if type(self.snapshot_seq) is not int or self.snapshot_seq < 0:
            raise ValueError("EvidenceBundle.snapshot_seq must be >= 0")
        if self.as_of.tzinfo is None:
            raise ValueError("EvidenceBundle.as_of must be timezone-aware")
        if not self.policy_version.strip():
            raise ValueError("EvidenceBundle.policy_version must be non-empty")
        # Deterministically canonicalize record & edge ordering on freeze
        sorted_records = tuple(sorted(self.records, key=lambda r: r.entity_id))
        seen_eids = [r.entity_id for r in sorted_records]
        if len(seen_eids) != len(set(seen_eids)):
            raise ValueError("EvidenceBundle.records must not contain duplicate entity_ids")
        sorted_edges = tuple(
            sorted(
                self.edges,
                key=lambda e: (e.src_entity_id, e.edge_kind, e.dst_entity_id, e.commit_seq),
            )
        )
        valid_ids = set(seen_eids)
        for edge in sorted_edges:
            if edge.src_entity_id not in valid_ids or edge.dst_entity_id not in valid_ids:
                raise ValueError(
                    "EvidenceBundle edge references entity not present in authorized records: "
                    f"({edge.src_entity_id!r} -[{edge.edge_kind}]-> {edge.dst_entity_id!r})"
                )
        object.__setattr__(self, "records", sorted_records)
        object.__setattr__(self, "edges", sorted_edges)

        computed = self.compute_bundle_sha256()
        if not self.bundle_sha256:
            object.__setattr__(self, "bundle_sha256", computed)
        elif self.bundle_sha256 != computed:
            raise ValueError(
                f"EvidenceBundle sha256 mismatch: expected {computed}, got {self.bundle_sha256}"
            )

    def _hashable_payload(self) -> dict[str, Any]:
        return {
            "company_id": str(self.company_id),
            "principal_id": self.principal_id,
            "snapshot_seq": self.snapshot_seq,
            "as_of": self.as_of.isoformat(),
            "policy_version": self.policy_version,
            "bm25_seq": self.bm25_seq,
            "embed_seq": self.embed_seq,
            "graph_truncated": self.graph_truncated,
            "records": [r.to_dict() for r in self.records],
            "edges": [e.to_dict() for e in self.edges],
            "completeness_receipts": [c.to_dict() for c in self.completeness_receipts],
        }

    def compute_bundle_sha256(self) -> str:
        return canonical_sha256(self._hashable_payload())

    def verify_integrity(self) -> bool:
        return self.bundle_sha256 == self.compute_bundle_sha256()

    def get_record(self, entity_id: str) -> EvidenceRecord | None:
        for rec in self.records:
            if rec.entity_id == entity_id:
                return rec
        return None

    def assert_full_read_for_negative_proof(
        self,
        entity_ids: Sequence[str] | None = None,
    ) -> None:
        """Fail closed if any target record in the bundle was only partially read."""
        targets = (
            [r for r in self.records if r.entity_id in set(entity_ids)]
            if entity_ids is not None
            else list(self.records)
        )
        if entity_ids is not None:
            present = {r.entity_id for r in targets}
            missing = sorted(set(entity_ids) - present)
            if missing:
                raise PartialReadProofError(
                    f"Cannot issue negative proof: entities missing from bundle: {missing}"
                )
        partials = [f"{r.entity_id}={r.read_scope}" for r in targets if not r.coverage.is_full]
        if partials:
            raise PartialReadProofError(
                "Cannot issue full-document negative proof over partial reads: "
                + ", ".join(partials)
            )

    def to_dict(self) -> dict[str, Any]:
        out = self._hashable_payload()
        out["bundle_sha256"] = self.bundle_sha256
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceBundle:
        return cls(
            company_id=UUID(str(data["company_id"])),
            principal_id=str(data["principal_id"]),
            snapshot_seq=int(data["snapshot_seq"]),
            as_of=_parse_aware_dt(data["as_of"], "as_of"),
            policy_version=str(data["policy_version"]),
            bm25_seq=int(data["bm25_seq"]),
            embed_seq=int(data["embed_seq"]),
            records=tuple(EvidenceRecord.from_dict(r) for r in data.get("records", ())),
            edges=tuple(EvidenceEdge.from_dict(e) for e in data.get("edges", ())),
            completeness_receipts=tuple(
                ScopeCompletenessReceipt.from_dict(c) for c in data.get("completeness_receipts", ())
            ),
            graph_truncated=bool(data.get("graph_truncated", False)),
            bundle_sha256=str(data.get("bundle_sha256", "")),
        )
