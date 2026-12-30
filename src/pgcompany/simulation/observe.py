"""Unified, strictly read-only observation projection gate ``observe()`` (TC-07).

Every data outflow to an Agent, search summary, or read-only inspection passes through this
single projection gate enforcing:
1. Bitemporal exactness: locks each entity's latest version at ``(snapshot_seq, as_of)`` FIRST,
   then verifies ``principal_id`` ACL overlap (revocation never falls back to an older public v1).
2. Whole-envelope pruning: body, title, snippet, parent container title, and attachments share
   the exact same authorization decision; hidden ``origin_kind`` is never exposed.
3. Dual-path token resolution: O(1) ``principal_token_sets`` fast path on the live frontier;
   exact bitemporal recursive ``group_memberships`` expansion on historical slices.
4. Fail-Closed security: any authorization lookup failure raises ``AuthorizationUnavailableError``
   with neutral role-facing message ``"Resource unavailable"``.
5. Pure read-only: ``observe()`` performs zero database writes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.observation import (
    AccessDeniedError,
    AuthorizationUnavailableError,
    ObservationEnvelope,
    ObservedAttachment,
    ObservedMemory,
    ObservedObligation,
    ObservedRecord,
)
from pgcompany.store import _overlay_reads, _overlay_tool_reads, readonly

DEFAULT_OBSERVE_LIMIT = 500
SNIPPET_MAX_CHARS = 240

TokenResolver = Callable[
    [psycopg.Cursor[Any], UUID, str, int, datetime, bool],
    tuple[int, ...],
]


def _default_token_resolver(
    cur: psycopg.Cursor[Any],
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    is_live_frontier: bool,
) -> tuple[int, ...]:
    if is_live_frontier:
        return readonly.fetch_live_principal_tokens(
            cur,
            company_id=company_id,
            principal_id=principal_id,
        )
    return readonly.fetch_historical_principal_tokens(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
    )


def _make_snippet(body_text: str, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    collapsed = " ".join(body_text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 1].rstrip() + "…"


def _resolve_authorized_tokens_fail_closed(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    is_live_frontier: bool,
    token_resolver: TokenResolver,
) -> tuple[int, ...]:
    try:
        return token_resolver(cur, company_id, principal_id, snapshot_seq, as_of, is_live_frontier)
    except Exception as exc:
        raise AuthorizationUnavailableError(
            audit_reason=f"ACL token resolution failed for {principal_id!r} in {company_id}: {exc}"
        ) from exc


def _build_observed_records(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    raw_rows: Sequence[tuple[Any, ...]],
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    use_live_fast_path: bool,
    branch: BranchScope | None = None,
) -> tuple[ObservedRecord, ...]:
    if not raw_rows:
        return ()

    entity_ids = [str(r[0]) for r in raw_rows]
    parent_ids = [str(r[3]) for r in raw_rows if r[3] is not None]

    # Collect authorized parent titles from both entity_versions and org_groups
    visible_parent_entities = _overlay_reads.fetch_authorized_entity_heads_merged(
        cur,
        company_id=company_id,
        entity_ids=parent_ids,
        principal_tokens=principal_tokens,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        use_live_fast_path=use_live_fast_path,
        branch=branch,
    )
    visible_parent_groups = readonly.fetch_authorized_group_titles(
        cur,
        company_id=company_id,
        group_ids=parent_ids,
        principal_tokens=principal_tokens,
    )

    # Collect attachment edges and prune attachment metadata through the exact same ACL check.
    # Slice-then-Authorize FIRST on current (S, T) head so revoked attachments NEVER fall back
    # to exposing an older public pinned_version!
    att_edges = _overlay_tool_reads.fetch_attachment_edges_merged(
        cur,
        company_id=company_id,
        src_entity_ids=entity_ids,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        branch=branch,
    )
    all_att_targets = [dst for pairs in att_edges.values() for dst, _pv in pairs]
    visible_attachments = _overlay_reads.fetch_authorized_entity_heads_merged(
        cur,
        company_id=company_id,
        entity_ids=all_att_targets,
        principal_tokens=principal_tokens,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        use_live_fast_path=use_live_fast_path,
        branch=branch,
    )
    pinned_pairs: list[tuple[str, int]] = []
    for pairs in att_edges.values():
        for dst, pv in pairs:
            head = visible_attachments.get(dst)
            if head is not None and pv is not None and pv < head[1]:
                pinned_pairs.append((dst, pv))
    pinned_versions = _overlay_tool_reads.fetch_pinned_entity_versions_merged(
        cur,
        company_id=company_id,
        version_pairs=pinned_pairs,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        branch=branch,
    )

    records: list[ObservedRecord] = []
    for row in raw_rows:
        ent_id = str(row[0])
        raw_parent = str(row[3]) if row[3] is not None else None

        # Whole-envelope parent pruning: never leak unauthorized parent container ID or title
        if raw_parent is None:
            safe_parent_id: str | None = None
            safe_parent_title = ""
        elif raw_parent in visible_parent_entities:
            safe_parent_id = raw_parent
            safe_parent_title = visible_parent_entities[raw_parent][3]
        elif raw_parent in visible_parent_groups:
            safe_parent_id = raw_parent
            safe_parent_title = visible_parent_groups[raw_parent]
        else:
            safe_parent_id = None
            safe_parent_title = ""

        safe_atts: list[ObservedAttachment] = []
        for dst_id, pinned_ver in att_edges.get(ent_id, ()):
            head = visible_attachments.get(dst_id)
            if head is not None:
                resolved = (
                    pinned_versions.get((dst_id, pinned_ver), head)
                    if pinned_ver is not None and pinned_ver < head[1]
                    else head
                )
                safe_atts.append(
                    ObservedAttachment(
                        entity_id=resolved[0],
                        version=resolved[1],
                        entity_type=resolved[2],
                        title=resolved[3],
                        binary_sha256=resolved[4],
                    )
                )

        body = str(row[10])
        meta: dict[str, Any] = dict(row[11]) if isinstance(row[11], dict) else {}
        records.append(
            ObservedRecord(
                entity_id=ent_id,
                version=int(row[1]),
                entity_type=str(row[2]),
                title=str(row[9]),
                body_text=body,
                summary_snippet=_make_snippet(body),
                parent_entity_id=safe_parent_id,
                parent_title=safe_parent_title,
                occurred_at=row[5],
                available_at=row[6],
                effective_time=row[7],
                commit_seq=int(row[4]),
                actor_id=str(row[8]),
                binary_sha256=str(row[12]) if row[12] is not None else None,
                metadata=meta,
                attachments=tuple(safe_atts),
            )
        )
    return tuple(records)


def _observe_on_cursor(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    policy_version: str,
    entity_types: Sequence[str] | None,
    include_memories: bool,
    limit: int,
    token_resolver: TokenResolver,
    branch: BranchScope | None = None,
) -> ObservationEnvelope:
    try:
        frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=as_of)
    except Exception as exc:
        raise AuthorizationUnavailableError(
            audit_reason=f"Failed reading company frontier state for {company_id}: {exc}"
        ) from exc

    if frontier is None:
        raise AccessDeniedError(audit_reason=f"Company {company_id} not found")

    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    current_commit_seq, has_future_superseded = frontier
    base_is_live = (
        min(snapshot_seq, iso.base_snapshot_seq) if iso is not None else snapshot_seq
    ) >= current_commit_seq and not has_future_superseded
    is_live_frontier = iso is None and base_is_live

    if iso is not None and token_resolver is _default_token_resolver:
        try:
            tokens = _overlay_reads.resolve_branch_principal_tokens(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                branch=iso,
                base_is_live_frontier=base_is_live,
            )
        except Exception as exc:
            raise AuthorizationUnavailableError(
                audit_reason=f"Branch ACL lookup failed for {principal_id!r}: {exc}"
            ) from exc
    else:
        tokens = _resolve_authorized_tokens_fail_closed(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            is_live_frontier=is_live_frontier,
            token_resolver=token_resolver,
        )

    # Fetch limit + 1 to report exact truncation honestly
    if iso is not None:
        raw_rows = _overlay_reads.query_visible_entity_rows_branch(
            cur,
            company_id=company_id,
            principal_tokens=tokens,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            limit=limit + 1,
            entity_types=entity_types,
            branch=iso,
        )
    else:
        raw_rows = readonly.query_visible_entity_rows(
            cur,
            company_id=company_id,
            principal_tokens=tokens,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            use_live_fast_path=is_live_frontier,
            limit=limit + 1,
            entity_types=entity_types,
        )
    truncated = len(raw_rows) > limit
    page_rows = raw_rows[:limit]

    records = _build_observed_records(
        cur,
        company_id=company_id,
        raw_rows=page_rows,
        principal_tokens=tokens,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        use_live_fast_path=is_live_frontier,
        branch=iso,
    )

    memories: tuple[ObservedMemory, ...] = ()
    if include_memories:
        mem_rows = _overlay_tool_reads.fetch_visible_actor_memories_merged(
            cur,
            company_id=company_id,
            actor_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            branch=iso,
        )
        memories = tuple(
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
            for r in mem_rows
        )

    return ObservationEnvelope(
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        policy_version=policy_version,
        records=records,
        memories=memories,
        truncated=truncated,
    )


def observe(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    policy_version: str = "v1",
    branch: BranchScope | None = None,
    entity_types: Sequence[str] | None = None,
    include_memories: bool = True,
    limit: int = DEFAULT_OBSERVE_LIMIT,
    _token_resolver: TokenResolver = _default_token_resolver,
) -> ObservationEnvelope:
    """Strictly read-only unified observation gate for ``principal_id`` at ``(S, T)``.

    Automatically wraps execution in a short ``SET LOCAL TRANSACTION READ ONLY`` transaction
    when called on an idle connection (preventing ``idle in transaction`` leaks), while
    cooperating cleanly with an already-active outer transaction.
    """
    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    if as_of.tzinfo is None:
        raise ValueError("observe() requires timezone-aware as_of datetime")
    if snapshot_seq < 0:
        raise ValueError("snapshot_seq must be >= 0")

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            return _observe_on_cursor(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                policy_version=policy_version,
                entity_types=entity_types,
                include_memories=include_memories,
                limit=limit,
                token_resolver=_token_resolver,
                branch=iso,
            )

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return _observe_on_cursor(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            policy_version=policy_version,
            entity_types=entity_types,
            include_memories=include_memories,
            limit=limit,
            token_resolver=_token_resolver,
            branch=iso,
        )


def _read_entity_on_cursor(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    token_resolver: TokenResolver,
    branch: BranchScope | None = None,
) -> ObservedRecord:
    try:
        frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=as_of)
    except Exception as exc:
        raise AuthorizationUnavailableError(
            audit_reason=f"Failed reading company frontier for {company_id}: {exc}"
        ) from exc

    if frontier is None:
        raise AccessDeniedError(audit_reason=f"Company {company_id} not found")

    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    current_commit_seq, has_future_superseded = frontier
    base_is_live = (
        min(snapshot_seq, iso.base_snapshot_seq) if iso is not None else snapshot_seq
    ) >= current_commit_seq and not has_future_superseded
    is_live_frontier = iso is None and base_is_live

    if iso is not None and token_resolver is _default_token_resolver:
        try:
            tokens = _overlay_reads.resolve_branch_principal_tokens(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                branch=iso,
                base_is_live_frontier=base_is_live,
            )
        except Exception as exc:
            raise AuthorizationUnavailableError(
                audit_reason=f"Branch ACL lookup failed for {principal_id!r}: {exc}"
            ) from exc
    else:
        tokens = _resolve_authorized_tokens_fail_closed(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            is_live_frontier=is_live_frontier,
            token_resolver=token_resolver,
        )

    if iso is not None:
        row = _overlay_reads.query_single_visible_entity_row_branch(
            cur,
            company_id=company_id,
            entity_id=entity_id,
            principal_tokens=tokens,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            branch=iso,
        )
    else:
        row = readonly.query_single_visible_entity_row(
            cur,
            company_id=company_id,
            entity_id=entity_id,
            principal_tokens=tokens,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            use_live_fast_path=is_live_frontier,
        )
    if row is None:
        raise AccessDeniedError(
            audit_reason=(
                f"Principal {principal_id!r} denied or missing entity {entity_id!r} "
                f"at (seq={snapshot_seq}, as_of={as_of.isoformat()})"
            )
        )

    records = _build_observed_records(
        cur,
        company_id=company_id,
        raw_rows=(row,),
        principal_tokens=tokens,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        use_live_fast_path=is_live_frontier,
        branch=iso,
    )
    return records[0]


def read_entity_as(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    policy_version: str = "v1",
    branch: BranchScope | None = None,
    _token_resolver: TokenResolver = _default_token_resolver,
) -> ObservedRecord:
    """Point-read a single entity through the exact same bitemporal ACL gate.

    Raises ``AccessDeniedError`` with neutral message ``"Resource unavailable"`` whether the
    record is missing, deleted, in the future, or unauthorized. Closes its own short read-only
    transaction automatically when called on an idle connection.
    """
    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    if as_of.tzinfo is None:
        raise ValueError("read_entity_as() requires timezone-aware as_of datetime")
    _ = policy_version

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            return _read_entity_on_cursor(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                entity_id=entity_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                token_resolver=_token_resolver,
                branch=iso,
            )

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return _read_entity_on_cursor(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            token_resolver=_token_resolver,
            branch=iso,
        )


def observe_actor_obligations(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    active_only: bool = True,
    branch: BranchScope | None = None,
) -> tuple[ObservedObligation, ...]:
    """Read authoritative obligations owned or requested by ``principal_id`` at ``(S, T)``.

    Strictly read-only with automatic short transaction closure on idle connections and exact
    bitemporal rollback for future witness closures.
    """
    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    if as_of.tzinfo is None:
        raise ValueError("observe_actor_obligations() requires timezone-aware as_of datetime")
    if snapshot_seq < 0:
        raise ValueError("snapshot_seq must be >= 0")

    def _run(cur: psycopg.Cursor[Any]) -> tuple[ObservedObligation, ...]:
        rows = _overlay_tool_reads.fetch_actor_obligations_merged(
            cur,
            company_id=company_id,
            actor_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            active_only=active_only,
            branch=iso,
        )
        return tuple(
            ObservedObligation(
                obligation_id=r[0],
                owner_id=r[1],
                requester_id=r[2],
                source_entity_id=r[3],
                obligation_kind=r[4],
                state=r[5],
                due_at=r[6],
                required_artifact=r[7],
                witness_commit_seq=r[8],
                cadence=r[9],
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
