"""Layer-3 subjective actor memory facade, 4-factor retriever & conflict detector (TC-12).

Strictly obeys ``R2-AGENTS-NO-STORE`` (imports ZERO ``pgcompany.store`` modules; delegates
physical persistence to ``pgcompany.kernel.memories``).

Key invariants:
1. Physical isolation: writes ONLY to ``actor_memories``; NEVER alters ``obligations`` or
   authoritative ``entity_versions``.
2. Single-actor pool: structurally scoped to one ``(company_id, actor_id)`` with defense-in-depth
   rejection of cross-actor items and hidden provenance keys (``origin_kind``, etc.).
3. Four-factor retrieval: combines (a) entity/obligation linkage, (b) recency & version
   supersession penalty, (c) conditional/negation/pending logic cues, and (d) bilingual lexical
   + optional semantic similarity — never ranking by raw similarity alone.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.observation import (
    MemoryKind,
    MemoryRevocationMode,
    ObservationEnvelope,
    ObservedMemory,
    ObservedObligation,
    extract_entity_id_refs,
)
from pgcompany.kernel.memories import (
    FORBIDDEN_MEMORY_METADATA_KEYS,
    fetch_actor_memories_for_actor,
    invalidate_actor_memory,
    record_actor_memory,
)

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_:-]{2,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_VERSION_RE = re.compile(r"(?:\bv(\d+)\b|\bversion\s+(\d+)\b|第(\d+)版)", flags=re.IGNORECASE)
_ADJACENT_ENTITY_VER_RE = re.compile(
    r"([a-z][a-z_]{1,15}:[a-z0-9](?:[a-z0-9_:-]|\.[a-z0-9])*)"
    r"(?:[\s(\uff08,]*)(?:\bv(\d+)\b|\bversion\s+(\d+)\b|第(\d+)版)",
    flags=re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_ZH_DATE_RE = re.compile(r"(?:20\d{2}年)?\d{1,2}月\d{1,2}日")

_CONDITIONAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:if|unless|pending|tentative|awaiting|subject to|provided that|assuming|tbd)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"(?:如果|假如|若|待批|待定|暂定|审批中|前提|尚未批准|等待批准)"),
)
_NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:not|never|no longer|rejected|cancelled|canceled|denied|unapproved|"
        r"blocked|do not|don't|has not|hasn't|isn't|won't|cannot|can't)\b",
        flags=re.IGNORECASE,
    ),
    re.compile(r"(?:未通过|未批准|还没批|尚未|不是|不要|取消|拒绝|禁止|没有|不可|并非|阻塞)"),
)
_POSITIVE_APPROVAL_RE = re.compile(
    r"(?:\b(?:approved|completed|finalized|confirmed|done|closed)\b|已批准|已通过|已落实|已完成)",
    flags=re.IGNORECASE,
)
_PENDING_OR_DENIED_RE = re.compile(
    r"(?:\b(?:pending|unapproved|not approved|awaiting approval|rejected|open|still open)\b|"
    r"待批|未通过|未批准|还没批|审批中|尚未|未完成)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class MemoryWriteInput:
    """Validated Layer-3 subjective memory payload for ``ActorMemoryManager.write_memory``."""

    memory_kind: MemoryKind
    content_text: str
    source_entity_refs: tuple[str, ...] = ()
    obligation_refs: tuple[str, ...] = ()
    entity_versions: dict[str, int] = field(default_factory=dict)
    confidence: float | None = None
    supersedes_memory_ids: tuple[UUID, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.content_text.strip():
            raise ValueError("MemoryWriteInput.content_text must be non-empty")
        for key in self.metadata:
            if str(key).strip().lower() in FORBIDDEN_MEMORY_METADATA_KEYS:
                raise ValueError(
                    f"Forbidden hidden provenance key {key!r} is not allowed in memory metadata"
                )
        for eid, ver in self.entity_versions.items():
            if not eid.strip() or type(ver) is not int or ver < 1:
                raise ValueError(f"Invalid entity_versions entry: {eid!r}: {ver!r}")

    def build_metadata(self) -> dict[str, Any]:
        merged = dict(self.metadata)
        if self.obligation_refs:
            merged["obligation_refs"] = sorted(
                {r.strip() for r in self.obligation_refs if r.strip()}
            )
        if self.entity_versions:
            merged["entity_versions"] = dict(self.entity_versions)
        if self.supersedes_memory_ids:
            merged["supersedes_memory_ids"] = [str(m) for m in self.supersedes_memory_ids]
        return merged


@dataclass(frozen=True)
class MemoryScoreBreakdown:
    """Inspectable 4-dimension score breakdown for a retrieved memory."""

    linkage_score: float
    recency_supersession_score: float
    logic_cue_score: float
    relevance_score: float
    total_score: float
    is_superseded: bool
    has_conditional_cue: bool
    has_negation_cue: bool
    matched_refs: tuple[str, ...]


@dataclass(frozen=True)
class RankedMemory:
    """Single actor-scoped subjective memory paired with its 4-factor score breakdown."""

    memory: ObservedMemory
    score: MemoryScoreBreakdown


@dataclass(frozen=True)
class BeliefConflict:
    """Explicitly preserved conflict between two active subjective memories (Chapter 09)."""

    shared_ref: str
    conflict_kind: str  # "date_conflict" | "status_polarity_conflict"
    memory_a_id: UUID
    memory_b_id: UUID
    summary: str


def _extract_entity_ids(text: str) -> set[str]:
    return extract_entity_id_refs(text)


def _extract_adjacent_entity_versions(text: str) -> dict[str, int]:
    """Extract entity-bound inline versions such as ``doc:a v2`` or ``doc:a (第2版)``."""
    found: dict[str, int] = {}
    for m in _ADJACENT_ENTITY_VER_RE.finditer(text):
        eid = m.group(1).lower()
        raw_v = m.group(2) or m.group(3) or m.group(4)
        if raw_v:
            v = int(raw_v)
            found[eid] = max(found.get(eid, 0), v)
    return found


def _extract_versions(text: str) -> set[int]:
    vers: set[int] = set()
    for m in _VERSION_RE.finditer(text):
        raw = m.group(1) or m.group(2) or m.group(3)
        if raw:
            vers.add(int(raw))
    return vers


def _extract_dates(text: str) -> set[str]:
    dates = {m.group(0) for m in _ISO_DATE_RE.finditer(text)}
    dates.update(m.group(0) for m in _ZH_DATE_RE.finditer(text))
    return dates


def _tokenize_bilingual(text: str) -> set[str]:
    low = text.lower()
    tokens: set[str] = set(_ASCII_TOKEN_RE.findall(low))
    for run in _CJK_RUN_RE.findall(text):
        if len(run) <= 4:
            tokens.add(run)
        for idx in range(len(run) - 1):
            tokens.add(run[idx : idx + 2])
    return tokens


def _has_any_pattern(text: str, patterns: Sequence[re.Pattern[str]]) -> bool:
    return any(p.search(text) is not None for p in patterns)


def _memory_all_refs(mem: ObservedMemory) -> set[str]:
    refs = {r.lower() for r in mem.source_entity_refs if r}
    raw_obs = mem.metadata.get("obligation_refs")
    if isinstance(raw_obs, (list, tuple)):
        refs.update(str(x).lower() for x in raw_obs if str(x).strip())
    refs.update(_extract_entity_ids(mem.content_text))
    return refs


def _is_memory_superseded(
    mem: ObservedMemory,
    *,
    superseded_ids: set[str],
    observed_versions: Mapping[str, int],
) -> bool:
    if str(mem.memory_id) in superseded_ids:
        return True
    # 1. Explicit per-entity version map in metadata
    raw_vers = mem.metadata.get("entity_versions")
    if isinstance(raw_vers, Mapping):
        for eid, ver_val in raw_vers.items():
            if isinstance(ver_val, int) and observed_versions.get(str(eid).lower(), 0) > ver_val:
                return True

    # 2. Inline entity-bound versions (e.g. "doc:a v2 references doc:b" binds v2 ONLY to doc:a!)
    adj_vers = _extract_adjacent_entity_versions(mem.content_text)
    if adj_vers:
        return any(observed_versions.get(eid, 0) > ver_val for eid, ver_val in adj_vers.items())

    # 3. Unattached inline version marker only applies when memory references exactly ONE entity
    if len(mem.source_entity_refs) == 1:
        inline_vers = _extract_versions(mem.content_text)
        if inline_vers:
            ref = mem.source_entity_refs[0].lower()
            if observed_versions.get(ref, 0) > max(inline_vers):
                return True
    return False


def _is_clean_actor_memory(mem: ObservedMemory, expected_actor_id: str | None) -> bool:
    for key in mem.metadata:
        if str(key).strip().lower() in FORBIDDEN_MEMORY_METADATA_KEYS:
            return False
    tagged_actor = mem.metadata.get("actor_id")
    return not (
        expected_actor_id is not None
        and isinstance(tagged_actor, str)
        and tagged_actor != expected_actor_id
    )


def retrieve_relevant_memories(
    memories: Sequence[ObservedMemory],
    *,
    query_text: str = "",
    obs: ObservationEnvelope | None = None,
    obligations: Sequence[ObservedObligation] = (),
    semantic_scores: Mapping[UUID, float] | None = None,
    top_k: int = 8,
    expected_actor_id: str | None = None,
) -> tuple[RankedMemory, ...]:
    """Rank an actor's own subjective memories across 4 factors (never similarity alone).

    Factors:
      1. Entity / obligation linkage (highest boost for active obligations & queried entity IDs).
      2. Recency & version supersession (strong penalty when superseded by a newer version/memory).
      3. Conditional / negation / pending-approval logic cues (EN + ZH).
      4. Bilingual lexical overlap blended with optional caller-supplied ``semantic_scores``.
    """
    if top_k <= 0 or not memories:
        return ()

    actor_guard = expected_actor_id or (obs.principal_id if obs is not None else None)
    clean_pool = [m for m in memories if _is_clean_actor_memory(m, actor_guard)]
    if not clean_pool:
        return ()

    # Build supersession index across active memories + live observed entity versions
    superseded_ids: set[str] = set()
    for m in clean_pool:
        raw_sup = m.metadata.get("supersedes_memory_ids")
        if isinstance(raw_sup, (list, tuple)):
            superseded_ids.update(str(x) for x in raw_sup)

    observed_versions: dict[str, int] = {}
    visible_eids: set[str] = set()
    if obs is not None:
        for rec in obs.records:
            eid_l = rec.entity_id.lower()
            visible_eids.add(eid_l)
            observed_versions[eid_l] = max(observed_versions.get(eid_l, 0), rec.version)

    active_ob_refs: set[str] = set()
    for ob in obligations:
        if ob.state in ("open", "waiting"):
            active_ob_refs.add(ob.obligation_id.lower())
            if ob.source_entity_id:
                active_ob_refs.add(ob.source_entity_id.lower())
            if ob.required_artifact:
                active_ob_refs.add(ob.required_artifact.lower())

    query_eids = _extract_entity_ids(query_text)
    query_tokens = _tokenize_bilingual(query_text)

    seqs = [m.observed_seq for m in clean_pool]
    min_seq, max_seq = min(seqs), max(seqs)
    seq_span = max(1, max_seq - min_seq)

    ranked: list[RankedMemory] = []
    for mem in clean_pool:
        m_refs = _memory_all_refs(mem)

        # 1. Entity & obligation linkage
        ob_hits = m_refs & active_ob_refs
        q_hits = m_refs & query_eids
        v_hits = m_refs & visible_eids
        matched_refs = tuple(sorted(ob_hits | q_hits | v_hits))
        linkage = min(2.4, len(ob_hits) * 1.4 + len(q_hits) * 1.1 + len(v_hits) * 0.35)

        # 2. Recency & version supersession
        recency = 0.7 * ((mem.observed_seq - min_seq) / seq_span) if max_seq > min_seq else 0.35
        superseded = _is_memory_superseded(
            mem, superseded_ids=superseded_ids, observed_versions=observed_versions
        )
        recency_sup = recency - (1.8 if superseded else 0.0)

        # 3. Conditional / negation / pending-approval logic cues
        has_cond = _has_any_pattern(mem.content_text, _CONDITIONAL_PATTERNS)
        has_neg = _has_any_pattern(mem.content_text, _NEGATION_PATTERNS)
        logic_cue = (0.75 if has_cond else 0.0) + (0.75 if has_neg else 0.0)
        if superseded:
            logic_cue *= 0.25

        # 4. Bilingual lexical + optional semantic relevance
        mem_tokens = _tokenize_bilingual(mem.content_text)
        if query_tokens and mem_tokens:
            overlap = len(query_tokens & mem_tokens) / max(1, min(len(query_tokens), 8))
            lex_score = min(1.0, overlap)
        else:
            lex_score = 0.0
        sem_raw = semantic_scores.get(mem.memory_id) if semantic_scores is not None else None
        if sem_raw is not None:
            sem_clamped = max(0.0, min(1.0, float(sem_raw)))
            relevance = 0.55 * lex_score + 0.45 * sem_clamped
        else:
            relevance = lex_score

        total = round(linkage + recency_sup + logic_cue + relevance, 6)
        ranked.append(
            RankedMemory(
                memory=mem,
                score=MemoryScoreBreakdown(
                    linkage_score=round(linkage, 4),
                    recency_supersession_score=round(recency_sup, 4),
                    logic_cue_score=round(logic_cue, 4),
                    relevance_score=round(relevance, 4),
                    total_score=total,
                    is_superseded=superseded,
                    has_conditional_cue=has_cond,
                    has_negation_cue=has_neg,
                    matched_refs=matched_refs,
                ),
            )
        )

    ranked.sort(
        key=lambda r: (-r.score.total_score, -r.memory.observed_seq, str(r.memory.memory_id))
    )
    return tuple(ranked[:top_k])


def detect_belief_conflicts(
    memories: Sequence[ObservedMemory],
    *,
    obs: ObservationEnvelope | None = None,
    expected_actor_id: str | None = None,
) -> tuple[BeliefConflict, ...]:
    """Identify conflicting active subjective memories on the same entity/obligation."""
    actor_guard = expected_actor_id or (obs.principal_id if obs is not None else None)
    clean_pool = [m for m in memories if _is_clean_actor_memory(m, actor_guard)]
    if len(clean_pool) < 2:
        return ()

    superseded_ids: set[str] = set()
    for m in clean_pool:
        raw_sup = m.metadata.get("supersedes_memory_ids")
        if isinstance(raw_sup, (list, tuple)):
            superseded_ids.update(str(x) for x in raw_sup)
    obs_vers = {r.entity_id.lower(): r.version for r in obs.records} if obs is not None else {}

    active = [
        m
        for m in clean_pool
        if not _is_memory_superseded(m, superseded_ids=superseded_ids, observed_versions=obs_vers)
    ]

    by_ref: dict[str, list[ObservedMemory]] = {}
    for m in active:
        for ref in _memory_all_refs(m):
            by_ref.setdefault(ref, []).append(m)

    conflicts: list[BeliefConflict] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()
    for ref, group in sorted(by_ref.items()):
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                ma, mb = group[i], group[j]
                id_pair = (str(ma.memory_id), str(mb.memory_id))
                dates_a = _extract_dates(ma.content_text)
                dates_b = _extract_dates(mb.content_text)
                if dates_a and dates_b and dates_a != dates_b:
                    key = (ref, "date_conflict", *id_pair)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        conflicts.append(
                            BeliefConflict(
                                shared_ref=ref,
                                conflict_kind="date_conflict",
                                memory_a_id=ma.memory_id,
                                memory_b_id=mb.memory_id,
                                summary=(
                                    f"Conflicting dates on {ref}: "
                                    f"{sorted(dates_a)} vs {sorted(dates_b)}"
                                ),
                            )
                        )
                a_pend = _PENDING_OR_DENIED_RE.search(ma.content_text) is not None
                b_pend = _PENDING_OR_DENIED_RE.search(mb.content_text) is not None
                a_pos = (
                    _POSITIVE_APPROVAL_RE.search(ma.content_text) is not None
                    and not a_pend
                    and not _has_any_pattern(ma.content_text, _NEGATION_PATTERNS)
                )
                b_pos = (
                    _POSITIVE_APPROVAL_RE.search(mb.content_text) is not None
                    and not b_pend
                    and not _has_any_pattern(mb.content_text, _NEGATION_PATTERNS)
                )
                if (a_pos and b_pend) or (b_pos and a_pend):
                    key = (ref, "status_polarity_conflict", *id_pair)
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        conflicts.append(
                            BeliefConflict(
                                shared_ref=ref,
                                conflict_kind="status_polarity_conflict",
                                memory_a_id=ma.memory_id,
                                memory_b_id=mb.memory_id,
                                summary=(
                                    f"Conflicting approval/completion status on {ref} "
                                    "(verify against authoritative records and obligations)"
                                ),
                            )
                        )
    return tuple(conflicts)


class ActorMemoryManager:
    """Actor-scoped Layer-3 memory manager (strictly isolated to ``actor_memories``)."""

    def __init__(
        self,
        *,
        company_id: UUID,
        actor_id: str,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    ) -> None:
        if not actor_id.strip():
            raise ValueError("ActorMemoryManager.actor_id must be non-empty")
        self.company_id = company_id
        self.actor_id = actor_id
        self.memory_revocation_mode: MemoryRevocationMode = memory_revocation_mode

    def write_memory(
        self,
        conn: psycopg.Connection[Any],
        item: MemoryWriteInput,
        *,
        observed_seq: int,
        observed_at: datetime,
        memory_id: UUID | None = None,
        branch: BranchScope | None = None,
    ) -> tuple[ObservedMemory, bool]:
        """Persist one Layer-3 subjective memory for ``self.actor_id``."""
        return record_actor_memory(
            conn,
            company_id=self.company_id,
            actor_id=self.actor_id,
            memory_kind=item.memory_kind,
            content_text=item.content_text,
            observed_seq=observed_seq,
            observed_at=observed_at,
            source_entity_refs=item.source_entity_refs,
            confidence=item.confidence,
            metadata=item.build_metadata(),
            memory_id=memory_id,
            memory_revocation_mode=self.memory_revocation_mode,
            branch=branch,
        )

    def invalidate_memory(
        self,
        conn: psycopg.Connection[Any],
        memory_id: UUID,
        *,
        invalidated_at_seq: int,
        invalidated_at_time: datetime,
        branch: BranchScope | None = None,
    ) -> bool:
        """Soft-invalidate one of ``self.actor_id``'s own memories."""
        return invalidate_actor_memory(
            conn,
            company_id=self.company_id,
            actor_id=self.actor_id,
            memory_id=memory_id,
            invalidated_at_seq=invalidated_at_seq,
            invalidated_at_time=invalidated_at_time,
            branch=branch,
        )

    def read_active_memories(
        self,
        conn: psycopg.Connection[Any],
        *,
        snapshot_seq: int,
        as_of: datetime,
        memory_kinds: Sequence[MemoryKind] | None = None,
        branch: BranchScope | None = None,
    ) -> tuple[ObservedMemory, ...]:
        """Read active subjective memories strictly belonging to ``self.actor_id``."""
        return fetch_actor_memories_for_actor(
            conn,
            company_id=self.company_id,
            actor_id=self.actor_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            memory_kinds=memory_kinds,
            branch=branch,
        )


__all__ = [
    "ActorMemoryManager",
    "BeliefConflict",
    "MemoryScoreBreakdown",
    "MemoryWriteInput",
    "RankedMemory",
    "detect_belief_conflicts",
    "retrieve_relevant_memories",
]
