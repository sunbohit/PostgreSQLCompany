"""Pure in-memory absence predicates, bundle absence certification, and keyword guard (TC-20)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pgcompany.contracts.evidence import (
    EvidenceBundle,
    IncompleteScopeProofError,
    PartialReadProofError,
    ScannedEntityRef,
    ScopeCompletenessReceipt,
)
from pgcompany.contracts.retrieval import RetrievalResult


@dataclass(frozen=True)
class ScannedEntityContent:
    """Authoritative full entity content evaluated by deterministic completeness predicates."""

    entity_id: str
    version: int
    entity_type: str
    parent_entity_id: str | None
    actor_id: str
    available_at: datetime
    title: str
    body_text: str
    metadata: dict[str, Any]
    content_sha256: str


EntityPredicate = Callable[[ScannedEntityContent], bool]


def substring_predicate(pattern: str, *, case_sensitive: bool = False) -> EntityPredicate:
    """Deterministic predicate matching ``pattern`` in ``title`` or ``body_text``."""
    if not pattern:
        raise ValueError("substring_predicate pattern must be non-empty")
    needle = pattern if case_sensitive else pattern.lower()

    def _match(item: ScannedEntityContent) -> bool:
        haystack = f"{item.title}\n{item.body_text}"
        return (needle in haystack) if case_sensitive else (needle in haystack.lower())

    return _match


def regex_predicate(pattern: str, *, flags: int = re.IGNORECASE) -> EntityPredicate:
    """Deterministic regex predicate matching ``title`` or ``body_text``."""
    compiled = re.compile(pattern, flags)

    def _match(item: ScannedEntityContent) -> bool:
        return compiled.search(f"{item.title}\n{item.body_text}") is not None

    return _match


def certify_bundle_absence(
    bundle: EvidenceBundle,
    *,
    entity_ids: Sequence[str],
    predicate: EntityPredicate,
    predicate_description: str,
    require_embed_watermark: bool = True,
    require_exhaustive: bool = False,
) -> ScopeCompletenessReceipt:
    """Certify absence across specific records in a frozen ``EvidenceBundle``.

    HARD INVARIANT (TC-20 Acceptance #2): if ANY target record in ``bundle`` has a ``partial``
    ``read_scope`` (e.g. only 0..2000 of a 28,000-char doc), immediately raises
    ``PartialReadProofError`` fail-closed!
    """
    target_ids = tuple(sorted({e.strip() for e in entity_ids if e.strip()}))
    if not target_ids:
        raise ValueError("certify_bundle_absence() requires at least one entity_id")

    bundle.assert_full_read_for_negative_proof(target_ids)

    scanned_refs: list[ScannedEntityRef] = []
    matched_ids: list[str] = []
    for eid in target_ids:
        rec = bundle.get_record(eid)
        if rec is None:  # pragma: no cover - already guarded by assert_full_read_for_negative_proof
            raise PartialReadProofError(f"Missing entity {eid!r} in EvidenceBundle")
        full_text = "".join(ex.text for ex in rec.excerpts)
        item = ScannedEntityContent(
            entity_id=rec.entity_id,
            version=rec.version,
            entity_type=rec.entity_type,
            parent_entity_id=rec.parent_entity_id,
            actor_id=rec.actor_id,
            available_at=rec.available_at,
            title=rec.title,
            body_text=full_text,
            metadata=rec.metadata,
            content_sha256=rec.content_sha256,
        )
        scanned_refs.append(
            ScannedEntityRef(
                entity_id=rec.entity_id,
                version=rec.version,
                content_sha256=rec.content_sha256,
                read_scope=rec.read_scope,
            )
        )
        if predicate(item):
            matched_ids.append(rec.entity_id)

    reasons: list[str] = []
    if bundle.bm25_seq < bundle.snapshot_seq:
        reasons.append(f"bm25_watermark_lagging({bundle.bm25_seq}<{bundle.snapshot_seq})")
    if require_embed_watermark and bundle.embed_seq < bundle.snapshot_seq:
        reasons.append(f"embed_watermark_lagging({bundle.embed_seq}<{bundle.snapshot_seq})")

    watermarks_caught_up = bundle.bm25_seq >= bundle.snapshot_seq and (
        (not require_embed_watermark) or (bundle.embed_seq >= bundle.snapshot_seq)
    )
    exhaustive = watermarks_caught_up and (not reasons)

    receipt = ScopeCompletenessReceipt(
        company_id=bundle.company_id,
        principal_id=bundle.principal_id,
        snapshot_seq=bundle.snapshot_seq,
        as_of=bundle.as_of,
        policy_version=bundle.policy_version,
        scope_kind="entity_scope",
        root_ids=target_ids,
        edge_kinds=(),
        time_window_start=None,
        time_window_end=None,
        entity_types=None,
        scanned_scope_ids=target_ids,
        scanned_entities=tuple(scanned_refs),
        matched_entity_ids=tuple(sorted(matched_ids)),
        predicate_description=predicate_description,
        bm25_seq=bundle.bm25_seq,
        embed_seq=bundle.embed_seq,
        required_entity_seq=bundle.snapshot_seq,
        watermarks_caught_up=watermarks_caught_up,
        truncated=False,
        has_partial_reads=False,
        exhaustive=exhaustive,
        non_exhaustive_reasons=tuple(reasons),
    )
    if require_exhaustive and not receipt.exhaustive:
        raise IncompleteScopeProofError(
            f"Cannot certify exhaustive bundle absence: {receipt.non_exhaustive_reasons}"
        )
    return receipt


def receipt_from_keyword_search(
    search_result: RetrievalResult,
    *,
    predicate_description: str,
    policy_version: str = "v1",
    require_exhaustive: bool = False,
) -> ScopeCompletenessReceipt:
    """Wrap a Top-K ``RetrievalResult`` into a strictly NON-EXHAUSTIVE receipt (TC-20 #4)."""
    reasons: list[str] = ["keyword_topk_search_cannot_prove_absence"]
    if search_result.truncated:
        reasons.append("search_result_truncated")
    if search_result.bm25_seq < search_result.snapshot_seq:
        reasons.append(
            f"bm25_watermark_lagging({search_result.bm25_seq}<{search_result.snapshot_seq})"
        )
    if search_result.embed_seq < search_result.snapshot_seq:
        reasons.append(
            f"embed_watermark_lagging({search_result.embed_seq}<{search_result.snapshot_seq})"
        )

    watermarks_caught_up = (
        search_result.bm25_seq >= search_result.snapshot_seq
        and search_result.embed_seq >= search_result.snapshot_seq
    )
    receipt = ScopeCompletenessReceipt(
        company_id=search_result.company_id,
        principal_id=search_result.principal_id,
        snapshot_seq=search_result.snapshot_seq,
        as_of=search_result.as_of,
        policy_version=policy_version,
        scope_kind="keyword_search",
        root_ids=(search_result.query_text,),
        edge_kinds=(),
        time_window_start=None,
        time_window_end=None,
        entity_types=None,
        scanned_scope_ids=tuple(sorted({h.entity_id for h in search_result.hits})),
        scanned_entities=(),
        matched_entity_ids=tuple(sorted({h.entity_id for h in search_result.hits})),
        predicate_description=predicate_description,
        bm25_seq=search_result.bm25_seq,
        embed_seq=search_result.embed_seq,
        required_entity_seq=search_result.snapshot_seq,
        watermarks_caught_up=watermarks_caught_up,
        truncated=search_result.truncated,
        has_partial_reads=bool(search_result.hits),
        exhaustive=False,
        non_exhaustive_reasons=tuple(reasons),
    )
    if require_exhaustive:
        raise IncompleteScopeProofError(
            "Top-K keyword/vector search cannot certify exhaustive negative existence: "
            f"{receipt.non_exhaustive_reasons}"
        )
    return receipt
