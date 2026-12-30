"""Kernel-layer physical isolation gate for Layer-3 ``actor_memories`` (TC-12 / OQ-01).

Lives in ``pgcompany.kernel`` so ``pgcompany.agents.memory`` can persist and query an actor's
own subjective memories without ever importing ``pgcompany.store`` (``R2-AGENTS-NO-STORE``).

Hard invariants enforced on every write/read:
1. Physical Layer-3 isolation: touches ONLY ``actor_memories`` — NEVER writes ``entity_versions``,
   ``obligations``, ``events``, or any authoritative business table.
2. Single-actor scoping: reads and invalidations strictly filter ``company_id`` AND ``actor_id``
   so another actor's private memories can never leak across principals.
3. Zero hidden provenance leakage: rejects forbidden keys (``origin_kind``, ``ground_truth``,
   ``task_case``, ``is_seed``) in ``metadata``.
4. Revocation contract (OQ-01): under ``strict_revoke``, any new memory whose
   ``source_entity_refs`` references an existing entity that is deleted or unauthorized for
   ``actor_id`` at ``(observed_seq, observed_at)`` is immediately stamped with
   ``invalidated_at_seq = observed_seq`` so revoked material cannot be resurrected via summaries.
"""

from __future__ import annotations

import json
import math
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.observation import (
    MemoryKind,
    MemoryRevocationMode,
    ObservedMemory,
)
from pgcompany.store import readonly

VALID_MEMORY_KINDS: frozenset[str] = frozenset({"episodic", "belief", "procedural", "summary"})
FORBIDDEN_MEMORY_METADATA_KEYS: frozenset[str] = frozenset(
    {"origin_kind", "ground_truth", "task_case", "hidden_truth", "is_seed"}
)


def _validate_memory_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    cleaned: dict[str, Any] = {}
    for key, val in metadata.items():
        if str(key).strip().lower() in FORBIDDEN_MEMORY_METADATA_KEYS:
            raise ValueError(
                f"Forbidden hidden provenance key {key!r} is not allowed in actor_memories metadata"
            )
        cleaned[str(key)] = val
    return cleaned


def _any_source_ref_revoked_or_deleted(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    source_entity_refs: Sequence[str],
    observed_seq: int,
    observed_at: datetime,
) -> bool:
    """Return True if any referenced existing entity is unauthorized/deleted for ``actor_id``."""
    unique_refs = sorted({r for r in source_entity_refs if r})
    if not unique_refs:
        return False

    cur.execute(
        """
        SELECT DISTINCT entity_id
          FROM entity_versions
         WHERE company_id = %s
           AND entity_id = ANY(%s::text[])
        """,
        (company_id, unique_refs),
    )
    existing_refs = [str(r[0]) for r in cur.fetchall()]
    if not existing_refs:
        return False

    frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=observed_at)
    if frontier is None:
        return True
    current_seq, has_future = frontier
    is_live = observed_seq >= current_seq and not has_future
    if is_live:
        tokens = readonly.fetch_live_principal_tokens(
            cur, company_id=company_id, principal_id=actor_id
        )
    else:
        tokens = readonly.fetch_historical_principal_tokens(
            cur,
            company_id=company_id,
            principal_id=actor_id,
            snapshot_seq=observed_seq,
            as_of=observed_at,
        )
    visible_heads = readonly.fetch_authorized_entity_heads(
        cur,
        company_id=company_id,
        entity_ids=existing_refs,
        principal_tokens=tokens,
        snapshot_seq=observed_seq,
        as_of=observed_at,
        use_live_fast_path=is_live,
    )
    return any(eid not in visible_heads for eid in existing_refs)


def record_actor_memory(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    actor_id: str,
    memory_kind: MemoryKind,
    content_text: str,
    observed_seq: int,
    observed_at: datetime,
    source_entity_refs: Sequence[str] = (),
    confidence: float | None = None,
    metadata: Mapping[str, Any] | None = None,
    memory_id: UUID | None = None,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    branch: BranchScope | None = None,
) -> tuple[ObservedMemory, bool]:
    """Persist one subjective Layer-3 memory row in ``actor_memories``.

    Returns ``(observed_memory, was_immediately_invalidated)``. Automatically wraps writes in
    a short ACID transaction when called on an idle connection.
    """
    if branch is not None and branch.is_isolated:
        raise UnsupportedBranchError(
            f"Isolated branch_id={branch.branch_id!r} requires OverlayStoreAdapter (TC-P1)"
        )
    if memory_kind not in VALID_MEMORY_KINDS:
        raise ValueError(
            f"Unsupported memory_kind={memory_kind!r}; expected one of {sorted(VALID_MEMORY_KINDS)}"
        )
    cleaned_text = content_text.strip()
    if not cleaned_text:
        raise ValueError("actor_memories content_text must be non-empty")
    if type(observed_seq) is not int or observed_seq < 0:
        raise ValueError(f"observed_seq must be a non-negative int, got {observed_seq!r}")
    if observed_at.tzinfo is None:
        raise ValueError("record_actor_memory() requires timezone-aware observed_at")
    if confidence is not None and (not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0)):
        raise ValueError(f"confidence must be finite in [0.0, 1.0], got {confidence!r}")

    clean_meta = _validate_memory_metadata(metadata)
    clean_refs = tuple(sorted({str(r).strip() for r in source_entity_refs if str(r).strip()}))
    mid = memory_id or uuid.uuid4()

    def _write(cur: psycopg.Cursor[Any]) -> tuple[ObservedMemory, bool]:
        cur.execute(
            "SELECT 1 FROM actors WHERE company_id = %s AND actor_id = %s",
            (company_id, actor_id),
        )
        if cur.fetchone() is None:
            raise ValueError(f"Actor {actor_id!r} does not exist in company {company_id}")

        inv_seq: int | None = None
        inv_time: datetime | None = None
        if (
            memory_revocation_mode == "strict_revoke"
            and clean_refs
            and _any_source_ref_revoked_or_deleted(
                cur,
                company_id=company_id,
                actor_id=actor_id,
                source_entity_refs=clean_refs,
                observed_seq=observed_seq,
                observed_at=observed_at,
            )
        ):
            inv_seq = observed_seq
            inv_time = observed_at

        cur.execute(
            """
            INSERT INTO actor_memories (
                memory_id, company_id, actor_id, memory_kind, content_text,
                confidence, observed_seq, observed_at, source_entity_refs,
                invalidated_at_seq, invalidated_at_time, metadata_json
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s::text[],
                %s, %s, %s::jsonb
            )
            """,
            (
                mid,
                company_id,
                actor_id,
                memory_kind,
                cleaned_text,
                confidence,
                observed_seq,
                observed_at,
                list(clean_refs),
                inv_seq,
                inv_time,
                json.dumps(clean_meta, sort_keys=True, ensure_ascii=False),
            ),
        )
        return (
            ObservedMemory(
                memory_id=mid,
                memory_kind=memory_kind,
                content_text=cleaned_text,
                confidence=confidence,
                observed_seq=observed_seq,
                observed_at=observed_at,
                source_entity_refs=clean_refs,
                metadata=clean_meta,
            ),
            inv_seq is not None,
        )

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            return _write(cur)
    with conn.transaction(), conn.cursor() as cur:
        return _write(cur)


def invalidate_actor_memory(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    actor_id: str,
    memory_id: UUID,
    invalidated_at_seq: int,
    invalidated_at_time: datetime,
    branch: BranchScope | None = None,
) -> bool:
    """Soft-invalidate a single subjective memory belonging strictly to ``actor_id``."""
    if branch is not None and branch.is_isolated:
        raise UnsupportedBranchError(
            f"Isolated branch_id={branch.branch_id!r} requires OverlayStoreAdapter (TC-P1)"
        )
    if invalidated_at_time.tzinfo is None:
        raise ValueError("invalidate_actor_memory() requires timezone-aware invalidated_at_time")

    def _run(cur: psycopg.Cursor[Any]) -> bool:
        cur.execute(
            """
            UPDATE actor_memories
               SET invalidated_at_seq = %s,
                   invalidated_at_time = %s
             WHERE company_id = %s
               AND actor_id = %s
               AND memory_id = %s
               AND invalidated_at_seq IS NULL
            """,
            (invalidated_at_seq, invalidated_at_time, company_id, actor_id, memory_id),
        )
        return int(cur.rowcount) > 0

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            return _run(cur)
    with conn.transaction(), conn.cursor() as cur:
        return _run(cur)


def fetch_actor_memories_for_actor(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    actor_id: str,
    snapshot_seq: int,
    as_of: datetime,
    memory_kinds: Sequence[MemoryKind] | None = None,
    branch: BranchScope | None = None,
) -> tuple[ObservedMemory, ...]:
    """Read active subjective memories strictly belonging to ``actor_id`` at ``(S, T)``."""
    if branch is not None and branch.is_isolated:
        raise UnsupportedBranchError(
            f"Isolated branch_id={branch.branch_id!r} requires OverlayStoreAdapter (TC-P1)"
        )
    if as_of.tzinfo is None:
        raise ValueError("fetch_actor_memories_for_actor() requires timezone-aware as_of")
    if snapshot_seq < 0:
        raise ValueError("snapshot_seq must be >= 0")

    def _run(cur: psycopg.Cursor[Any]) -> tuple[ObservedMemory, ...]:
        rows = readonly.fetch_visible_actor_memories(
            cur,
            company_id=company_id,
            actor_id=actor_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            memory_kinds=memory_kinds,
        )
        return tuple(
            ObservedMemory(
                memory_id=r[0],
                memory_kind=str(r[1]),
                content_text=str(r[2]),
                confidence=float(r[3]) if r[3] is not None else None,
                observed_seq=int(r[4]),
                observed_at=r[5],
                source_entity_refs=tuple(str(x) for x in (r[6] or ())),
                metadata=dict(r[7]) if isinstance(r[7], dict) else {},
            )
            for r in rows
        )

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            return _run(cur)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return _run(cur)


__all__ = [
    "FORBIDDEN_MEMORY_METADATA_KEYS",
    "VALID_MEMORY_KINDS",
    "fetch_actor_memories_for_actor",
    "invalidate_actor_memory",
    "record_actor_memory",
]
