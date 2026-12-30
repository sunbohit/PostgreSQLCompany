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
from pgcompany.contracts.kernel import CompanyNotWritableError, UnsupportedBranchError
from pgcompany.contracts.observation import (
    MemoryKind,
    MemoryRevocationMode,
    ObservedMemory,
    extract_entity_id_refs,
)
from pgcompany.kernel.commit import DEFAULT_WRITABLE_STATES
from pgcompany.store import readonly

VALID_MEMORY_KINDS: frozenset[str] = frozenset({"episodic", "belief", "procedural", "summary"})
FORBIDDEN_MEMORY_METADATA_KEYS: frozenset[str] = frozenset(
    {"origin_kind", "ground_truth", "task_case", "hidden_truth", "is_seed"}
)


def _assert_company_writable(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    allowed_lifecycle_states: Sequence[str] = DEFAULT_WRITABLE_STATES,
) -> None:
    """Enforce terminal-company read-only lock (rejects stopped/finished/archived/missing)."""
    cur.execute(
        "SELECT lifecycle_state FROM companies WHERE company_id = %s",
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        raise CompanyNotWritableError(f"Company {company_id} does not exist")
    state = str(row[0])
    if state not in allowed_lifecycle_states:
        raise CompanyNotWritableError(
            f"Company {company_id} is in non-writable lifecycle_state={state!r} "
            f"(allowed: {list(allowed_lifecycle_states)})"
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


def _resolve_existing_body_entity_refs(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    content_text: str,
    explicit_refs: Sequence[str],
) -> tuple[str, ...]:
    """Merge explicit ``source_entity_refs`` with existing company entity IDs cited in text."""
    merged = {str(r).strip() for r in explicit_refs if str(r).strip()}
    inline_candidates = sorted(extract_entity_id_refs(content_text) - {r.lower() for r in merged})
    if inline_candidates:
        cur.execute(
            """
            SELECT DISTINCT entity_id
              FROM entity_versions
             WHERE company_id = %s
               AND lower(entity_id) = ANY(%s::text[])
            """,
            (company_id, inline_candidates),
        )
        for row in cur.fetchall():
            merged.add(str(row[0]))
    return tuple(sorted(merged))


def _resolve_strict_revocation_point(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    source_entity_refs: Sequence[str],
    observed_seq: int,
    observed_at: datetime,
) -> tuple[int, datetime] | None:
    """Return ``(invalidated_at_seq, invalidated_at_time)`` if any referenced existing entity
    is deleted/unauthorized for ``actor_id`` at ``(observed_seq, observed_at)`` OR on the live
    frontier (closes late historical-write resurrection of revoked secrets).
    """
    unique_refs = sorted({r for r in source_entity_refs if r})
    if not unique_refs:
        return None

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
        return None

    frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=observed_at)
    if frontier is None:
        return observed_seq, observed_at
    current_seq, has_future = frontier
    is_live = observed_seq >= current_seq and not has_future

    # 1. Check authorization at the declared observation point (observed_seq, observed_at)
    if is_live:
        obs_tokens = readonly.fetch_live_principal_tokens(
            cur, company_id=company_id, principal_id=actor_id
        )
    else:
        obs_tokens = readonly.fetch_historical_principal_tokens(
            cur,
            company_id=company_id,
            principal_id=actor_id,
            snapshot_seq=observed_seq,
            as_of=observed_at,
        )
    visible_at_obs = readonly.fetch_authorized_entity_heads(
        cur,
        company_id=company_id,
        entity_ids=existing_refs,
        principal_tokens=obs_tokens,
        snapshot_seq=observed_seq,
        as_of=observed_at,
        use_live_fast_path=is_live,
    )
    if any(eid not in visible_at_obs for eid in existing_refs):
        return observed_seq, observed_at

    # 2. If observed_seq is behind current frontier, ALSO verify the live frontier so a late
    #    historical summary written after a later ACL revocation / group removal NEVER resurrects!
    if is_live:
        return None

    live_tokens = readonly.fetch_live_principal_tokens(
        cur, company_id=company_id, principal_id=actor_id
    )
    cur.execute(
        """
        SELECT entity_id, commit_seq, available_at, is_deleted, acl_tokens
          FROM entity_versions
         WHERE company_id = %s
           AND entity_id = ANY(%s::text[])
           AND superseded_seq IS NULL
        """,
        (company_id, existing_refs),
    )
    live_token_set = set(live_tokens)
    revoked_points: list[tuple[int, datetime]] = []
    revoked_via_group = False
    for row in cur.fetchall():
        ent_seq = int(row[1])
        ent_avail: datetime = row[2]
        is_del = bool(row[3])
        ent_tokens = set(int(t) for t in (row[4] or ()))
        if is_del or not (ent_tokens & live_token_set):
            if ent_seq > observed_seq:
                revoked_points.append((ent_seq, ent_avail))
            else:
                revoked_via_group = True

    if not revoked_points and not revoked_via_group:
        return None

    if revoked_via_group:
        cur.execute(
            """
            SELECT commit_seq, available_at
              FROM group_memberships
             WHERE company_id = %s
               AND is_active = FALSE
               AND commit_seq > %s
             ORDER BY commit_seq DESC
             LIMIT 1
            """,
            (company_id, observed_seq),
        )
        gm_row = cur.fetchone()
        if gm_row is not None:
            revoked_points.append((int(gm_row[0]), gm_row[1]))

    if revoked_points:
        rev_seq, rev_time = min(revoked_points, key=lambda pair: pair[0])
        return max(observed_seq, rev_seq), rev_time

    cur.execute(
        """
        SELECT occurred_at
          FROM events
         WHERE company_id = %s
           AND commit_seq = %s
           AND event_ordinal = 0
        """,
        (company_id, current_seq),
    )
    ev_row = cur.fetchone()
    fallback_time: datetime = ev_row[0] if ev_row is not None else observed_at
    return max(observed_seq, current_seq), fallback_time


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
    explicit_refs = tuple(sorted({str(r).strip() for r in source_entity_refs if str(r).strip()}))
    mid = memory_id or uuid.uuid4()

    def _write(cur: psycopg.Cursor[Any]) -> tuple[ObservedMemory, bool]:
        _assert_company_writable(cur, company_id=company_id)
        cur.execute(
            "SELECT 1 FROM actors WHERE company_id = %s AND actor_id = %s",
            (company_id, actor_id),
        )
        if cur.fetchone() is None:
            raise ValueError(f"Actor {actor_id!r} does not exist in company {company_id}")

        clean_refs = _resolve_existing_body_entity_refs(
            cur,
            company_id=company_id,
            content_text=cleaned_text,
            explicit_refs=explicit_refs,
        )

        inv_seq: int | None = None
        inv_time: datetime | None = None
        if memory_revocation_mode == "strict_revoke" and clean_refs:
            rev_point = _resolve_strict_revocation_point(
                cur,
                company_id=company_id,
                actor_id=actor_id,
                source_entity_refs=clean_refs,
                observed_seq=observed_seq,
                observed_at=observed_at,
            )
            if rev_point is not None:
                inv_seq, inv_time = rev_point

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
        _assert_company_writable(cur, company_id=company_id)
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
