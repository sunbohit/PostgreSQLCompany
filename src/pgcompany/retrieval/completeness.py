"""Provable negative-existence & exhaustive ``WITH RECURSIVE`` scope completeness receipts (TC-20).

Design invariants:
1. NEVER relies on Top-K BM25/vector recall to prove absence — scans exact indexed bitemporal
   ``entity_versions`` / ``entity_edges`` / ``group_memberships`` inside ONE PostgreSQL
   ``REPEATABLE READ READ ONLY`` transaction snapshot.
2. Every ``WITH RECURSIVE`` CTE strictly enforces bitemporal predicates at ``(snapshot_seq, as_of)``
   with explicit cycle-detection paths so historical org reporting lines, group hierarchies, and
   project graphs NEVER bleed current/future edges or infinite-loop on cycles.
3. Fail-closed absence guards:
   - Keyword Top-K search returning 0 hits NEVER emits ``exhaustive=True``.
   - Partial document reads (``read_scope='partial(...)'``) NEVER certify full-document absence
     (raises ``PartialReadProofError``).
   - Lagging index watermarks (``bm25_seq`` / ``embed_seq < required_entity_seq``) honestly set
     ``watermarks_caught_up=False`` and ``exhaustive=False``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import (
    EvidenceError,
    IncompleteScopeProofError,
    ScannedEntityRef,
    ScopeCompletenessReceipt,
)
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.observation import AccessDeniedError, AuthorizationUnavailableError
from pgcompany.retrieval._absence_proofs import (
    EntityPredicate,
    ScannedEntityContent,
    certify_bundle_absence,
    receipt_from_keyword_search,
    regex_predicate,
    substring_predicate,
)
from pgcompany.retrieval._completeness_sql import (
    GROUP_HIERARCHY_ENTITIES_SQL,
    GROUP_HIERARCHY_RECURSIVE_SQL,
    ORG_REPORTING_TREE_RECURSIVE_SQL,
    ORG_TREE_ENTITIES_SQL,
    PROJECT_GRAPH_VISIBLE_RECURSIVE_SQL,
)
from pgcompany.store import readonly

__all__ = [
    "EntityPredicate",
    "ScannedEntityContent",
    "certify_bundle_absence",
    "certify_group_hierarchy_scope",
    "certify_org_reporting_tree_scope",
    "certify_project_graph_scope",
    "receipt_from_keyword_search",
    "regex_predicate",
    "substring_predicate",
]


def _validate_common_args(
    *,
    snapshot_seq: int,
    as_of: datetime,
    time_window_start: datetime | None,
    time_window_end: datetime | None,
    max_depth: int,
    max_scan_records: int,
    branch: BranchScope | None,
) -> None:
    if branch is not None and branch.is_isolated:
        raise UnsupportedBranchError(
            f"Isolated BranchScope ({branch.branch_id!r}) is not supported for completeness check; "
            "query the frozen base snapshot or materialize via fork_company()."
        )
    if type(snapshot_seq) is not int or snapshot_seq < 0:
        raise ValueError("snapshot_seq must be a non-negative int")
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    if time_window_start is not None and time_window_start.tzinfo is None:
        raise ValueError("time_window_start must be timezone-aware")
    if time_window_end is not None and time_window_end.tzinfo is None:
        raise ValueError("time_window_end must be timezone-aware")
    if (
        time_window_start is not None
        and time_window_end is not None
        and time_window_start > time_window_end
    ):
        raise ValueError("time_window_start cannot be later than time_window_end")
    if type(max_depth) is not int or max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth!r}")
    if type(max_scan_records) is not int or max_scan_records < 1:
        raise ValueError(f"max_scan_records must be >= 1, got {max_scan_records!r}")


def _resolve_frontier_tokens_and_watermarks(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
) -> tuple[bool, tuple[int, ...], int, int, int, int, str]:
    """Return ``(is_live, tokens, bm25_seq, embed_seq, req_bm25_seq, req_embed_seq, kind)``."""
    try:
        frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=as_of)
    except Exception as exc:
        raise AuthorizationUnavailableError(
            audit_reason=f"Completeness frontier lookup failed for {company_id}: {exc}"
        ) from exc
    if frontier is None:
        raise AccessDeniedError(audit_reason=f"Company {company_id} not found")

    current_commit_seq, has_future_transition = frontier
    is_live = snapshot_seq >= current_commit_seq and not has_future_transition

    cur.execute(
        "SELECT actor_kind FROM actors WHERE company_id = %s AND actor_id = %s",
        (company_id, principal_id),
    )
    arow = cur.fetchone()
    if arow is None:
        raise AccessDeniedError(
            audit_reason=f"Principal {principal_id!r} not found in company {company_id}"
        )
    actor_kind = str(arow[0])

    try:
        tokens = (
            readonly.fetch_live_principal_tokens(
                cur, company_id=company_id, principal_id=principal_id
            )
            if is_live
            else readonly.fetch_historical_principal_tokens(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
            )
        )
    except Exception as exc:
        raise AuthorizationUnavailableError(
            audit_reason=f"Completeness ACL lookup failed for {principal_id!r}: {exc}"
        ) from exc

    cur.execute(
        "SELECT bm25_seq, embed_seq FROM company_index_watermarks WHERE company_id = %s",
        (company_id,),
    )
    wrow = cur.fetchone()
    bm25_seq = min(int(wrow[0]), snapshot_seq) if wrow is not None else 0
    embed_seq = min(int(wrow[1]), snapshot_seq) if wrow is not None else 0

    # ACL-scoped watermarks (P1 #3):
    # - required_bm25_seq tracks latest authorized entity_versions commit (incl. logical deletes)
    # - required_embed_seq tracks latest authorized search_chunks commit (excludes logical deletes
    #   and other actors' unembedded private writes -> zero delete deadlock & zero ACL side-channel)
    if tokens:
        tok_list = list(tokens)
        cur.execute(
            """
            SELECT COALESCE(MAX(commit_seq), 0)
              FROM entity_versions
             WHERE company_id = %s
               AND commit_seq <= %s
               AND acl_tokens && %s::int4[]
            """,
            (company_id, snapshot_seq, tok_list),
        )
        m_bm25 = cur.fetchone()
        required_bm25_seq = int(m_bm25[0]) if m_bm25 is not None else 0

        cur.execute(
            """
            SELECT COALESCE(MAX(commit_seq), 0)
              FROM search_chunks
             WHERE company_id = %s
               AND commit_seq <= %s
               AND acl_tokens && %s::int4[]
            """,
            (company_id, snapshot_seq, tok_list),
        )
        m_emb = cur.fetchone()
        required_embed_seq = int(m_emb[0]) if m_emb is not None else 0
    else:
        required_bm25_seq = 0
        required_embed_seq = 0

    return is_live, tokens, bm25_seq, embed_seq, required_bm25_seq, required_embed_seq, actor_kind


def _evaluate_rows_and_build_receipt(
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    policy_version: str,
    scope_kind: Any,
    root_ids: tuple[str, ...],
    edge_kinds: tuple[str, ...],
    time_window_start: datetime | None,
    time_window_end: datetime | None,
    entity_types: tuple[str, ...] | None,
    scanned_scope_ids: tuple[str, ...],
    raw_rows: Sequence[tuple[Any, ...]],
    max_scan_records: int,
    predicate: EntityPredicate,
    predicate_description: str,
    bm25_seq: int,
    embed_seq: int,
    required_bm25_seq: int,
    required_embed_seq: int,
    require_embed_watermark: bool,
    require_exhaustive: bool,
    depth_truncated: bool = False,
    max_depth: int | None = None,
) -> ScopeCompletenessReceipt:
    row_truncated = len(raw_rows) > max_scan_records
    truncated = row_truncated or depth_truncated
    page_rows = raw_rows[:max_scan_records]

    scanned_refs: list[ScannedEntityRef] = []
    matched_ids: list[str] = []
    for r in page_rows:
        item = ScannedEntityContent(
            entity_id=str(r[0]),
            version=int(r[1]),
            entity_type=str(r[2]),
            parent_entity_id=str(r[3]) if r[3] is not None else None,
            actor_id=str(r[4]),
            available_at=r[5],
            title=str(r[6]),
            body_text=str(r[7]),
            metadata=dict(r[8]) if isinstance(r[8], dict) else {},
            content_sha256=str(r[9]).strip(),
        )
        scanned_refs.append(
            ScannedEntityRef(
                entity_id=item.entity_id,
                version=item.version,
                content_sha256=item.content_sha256,
                read_scope="full",
            )
        )
        if predicate(item):
            matched_ids.append(item.entity_id)

    reasons: list[str] = []
    if row_truncated:
        reasons.append(f"scan_truncated_at_{max_scan_records}")
    if depth_truncated:
        reasons.append(f"hierarchy_depth_truncated_at_{max_depth}")
    if bm25_seq < required_bm25_seq:
        reasons.append(f"bm25_watermark_lagging({bm25_seq}<{required_bm25_seq})")
    if require_embed_watermark and embed_seq < required_embed_seq:
        reasons.append(f"embed_watermark_lagging({embed_seq}<{required_embed_seq})")

    watermarks_caught_up = bm25_seq >= required_bm25_seq and (
        (not require_embed_watermark) or (embed_seq >= required_embed_seq)
    )
    exhaustive = (not truncated) and watermarks_caught_up and (not reasons)
    required_entity_seq = max(required_bm25_seq, required_embed_seq)

    receipt = ScopeCompletenessReceipt(
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        policy_version=policy_version,
        scope_kind=scope_kind,
        root_ids=root_ids,
        edge_kinds=edge_kinds,
        time_window_start=time_window_start,
        time_window_end=time_window_end,
        entity_types=entity_types,
        scanned_scope_ids=scanned_scope_ids,
        scanned_entities=tuple(scanned_refs),
        matched_entity_ids=tuple(sorted(matched_ids)),
        predicate_description=predicate_description,
        bm25_seq=bm25_seq,
        embed_seq=embed_seq,
        required_entity_seq=required_entity_seq,
        watermarks_caught_up=watermarks_caught_up,
        truncated=truncated,
        has_partial_reads=False,
        exhaustive=exhaustive,
        non_exhaustive_reasons=tuple(reasons),
    )
    if require_exhaustive and not receipt.exhaustive:
        raise IncompleteScopeProofError(
            f"Cannot certify exhaustive completeness receipt: {receipt.non_exhaustive_reasons}"
        )
    return receipt


def _run_in_repeatable_readonly(
    conn: psycopg.Connection[Any],
    fn: Callable[[psycopg.Cursor[Any]], ScopeCompletenessReceipt],
) -> ScopeCompletenessReceipt:
    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            cur.execute("SHOW transaction_isolation")
            iso_row = cur.fetchone()
            iso = str(iso_row[0]).lower() if iso_row else ""
            if iso not in {"repeatable read", "serializable"}:
                raise EvidenceError(
                    "Completeness certification requires an idle connection or an active "
                    f"REPEATABLE READ / SERIALIZABLE transaction (got active {iso!r} "
                    "transaction); commit or roll back prior queries first."
                )
            return fn(cur)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        return fn(cur)


def certify_org_reporting_tree_scope(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    root_actor_id: str,
    predicate: EntityPredicate,
    predicate_description: str,
    policy_version: str = "v1",
    edge_kinds: Sequence[str] = ("reports_to",),
    time_window_start: datetime | None = None,
    time_window_end: datetime | None = None,
    entity_types: Sequence[str] | None = None,
    max_depth: int = 16,
    max_scan_records: int = 5_000,
    require_embed_watermark: bool = True,
    require_exhaustive: bool = False,
    branch: BranchScope | None = None,
) -> ScopeCompletenessReceipt:
    """Expand historical org reporting tree via ``WITH RECURSIVE`` on bitemporal ``entity_edges``.

    Guarantees historical reporting lines at ``(snapshot_seq, as_of)`` are reconstructed cleanly
    (never leaking later transfers/reorgs) and scans all authorized records in one snapshot.
    """
    _validate_common_args(
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        time_window_start=time_window_start,
        time_window_end=time_window_end,
        max_depth=max_depth,
        max_scan_records=max_scan_records,
        branch=branch,
    )
    if not root_actor_id.strip():
        raise ValueError("root_actor_id must be non-empty")
    kinds_tuple = tuple(sorted(set(edge_kinds)))
    if not kinds_tuple:
        raise ValueError("edge_kinds must be non-empty")
    etypes_tuple = tuple(sorted(set(entity_types))) if entity_types is not None else None

    def _run(cur: psycopg.Cursor[Any]) -> ScopeCompletenessReceipt:
        _is_live, tokens, bm25_seq, embed_seq, req_bm25, req_embed, actor_kind = (
            _resolve_frontier_tokens_and_watermarks(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
            )
        )
        if actor_kind == "external" and root_actor_id != principal_id:
            raise AccessDeniedError(
                audit_reason=(
                    f"External principal {principal_id!r} cannot inspect org reporting tree "
                    f"for {root_actor_id!r}"
                )
            )
        # Verify root_actor_id actually exists so a typo can NEVER certify proves_absence=True!
        cur.execute(
            "SELECT 1 FROM actors WHERE company_id = %s AND actor_id = %s",
            (company_id, root_actor_id),
        )
        if cur.fetchone() is None:
            raise AccessDeniedError(
                audit_reason=(f"Root actor {root_actor_id!r} not found in company {company_id}")
            )

        # Strict bitemporal WITH RECURSIVE over entity_edges with cycle & depth-truncation probe!
        cur.execute(
            ORG_REPORTING_TREE_RECURSIVE_SQL,
            (
                root_actor_id,
                root_actor_id,
                company_id,
                list(kinds_tuple),
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
                max_depth,
            ),
        )
        tree_rows = cur.fetchall()
        depth_truncated = any(int(r[1]) > max_depth for r in tree_rows)
        tree_actors = tuple(str(r[0]) for r in tree_rows if int(r[1]) <= max_depth)

        raw_rows: list[tuple[Any, ...]] = []
        if tokens and tree_actors:
            cur.execute(
                ORG_TREE_ENTITIES_SQL,
                (
                    company_id,
                    list(tree_actors),
                    snapshot_seq,
                    as_of,
                    snapshot_seq,
                    as_of,
                    list(tokens),
                    time_window_start,
                    time_window_start,
                    time_window_end,
                    time_window_end,
                    list(etypes_tuple) if etypes_tuple is not None else None,
                    list(etypes_tuple) if etypes_tuple is not None else None,
                    max_scan_records + 1,
                ),
            )
            raw_rows = list(cur.fetchall())

        return _evaluate_rows_and_build_receipt(
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            policy_version=policy_version,
            scope_kind="org_reporting_tree",
            root_ids=(root_actor_id,),
            edge_kinds=kinds_tuple,
            time_window_start=time_window_start,
            time_window_end=time_window_end,
            entity_types=etypes_tuple,
            scanned_scope_ids=tree_actors,
            raw_rows=raw_rows,
            max_scan_records=max_scan_records,
            predicate=predicate,
            predicate_description=predicate_description,
            bm25_seq=bm25_seq,
            embed_seq=embed_seq,
            required_bm25_seq=req_bm25,
            required_embed_seq=req_embed,
            require_embed_watermark=require_embed_watermark,
            require_exhaustive=require_exhaustive,
            depth_truncated=depth_truncated,
            max_depth=max_depth,
        )

    return _run_in_repeatable_readonly(conn, _run)


def certify_group_hierarchy_scope(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    root_group_ids: Sequence[str],
    predicate: EntityPredicate,
    predicate_description: str,
    policy_version: str = "v1",
    include_member_authored: bool = False,
    time_window_start: datetime | None = None,
    time_window_end: datetime | None = None,
    entity_types: Sequence[str] | None = None,
    max_depth: int = 16,
    max_scan_records: int = 5_000,
    require_embed_watermark: bool = True,
    require_exhaustive: bool = False,
    branch: BranchScope | None = None,
) -> ScopeCompletenessReceipt:
    """Expand historical nested ``group_memberships`` via ``WITH RECURSIVE`` & verify full scope."""
    _validate_common_args(
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        time_window_start=time_window_start,
        time_window_end=time_window_end,
        max_depth=max_depth,
        max_scan_records=max_scan_records,
        branch=branch,
    )
    roots = tuple(sorted({g.strip() for g in root_group_ids if g.strip()}))
    if not roots:
        raise ValueError("root_group_ids must contain at least one non-empty group_id")
    etypes_tuple = tuple(sorted(set(entity_types))) if entity_types is not None else None

    def _run(cur: psycopg.Cursor[Any]) -> ScopeCompletenessReceipt:
        _is_live, tokens, bm25_seq, embed_seq, req_bm25, req_embed, _actor_kind = (
            _resolve_frontier_tokens_and_watermarks(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
            )
        )
        # Principal must be authorized on every root group (fail-closed, no existence oracle)
        auth_roots = readonly.fetch_authorized_group_titles(
            cur,
            company_id=company_id,
            group_ids=roots,
            principal_tokens=tokens,
        )
        if set(auth_roots.keys()) != set(roots):
            denied = sorted(set(roots) - set(auth_roots.keys()))
            raise AccessDeniedError(
                audit_reason=f"Principal {principal_id!r} denied root group scope {denied!r}"
            )

        # Visible-only WITH RECURSIVE over group_memberships: unauthorized subgroups are NEVER
        # entered (closes both unauthorized member leakage and depth-truncation side-channel).
        cur.execute(
            GROUP_HIERARCHY_RECURSIVE_SQL,
            (
                list(roots),
                company_id,
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
                include_member_authored,
                list(tokens),
                max_depth,
            ),
        )
        rows_tree = cur.fetchall()
        depth_truncated = any(int(r[2]) > max_depth for r in rows_tree)
        visible_groups = tuple(
            sorted({str(r[0]) for r in rows_tree if r[1] == "group" and int(r[2]) <= max_depth})
        )
        expanded_actors = tuple(
            sorted({str(r[0]) for r in rows_tree if r[1] == "actor" and int(r[2]) <= max_depth})
        )
        scope_ids = (
            tuple(sorted(set(visible_groups) | set(expanded_actors)))
            if include_member_authored
            else visible_groups
        )

        cur.execute(
            GROUP_HIERARCHY_ENTITIES_SQL,
            (
                company_id,
                list(visible_groups),
                include_member_authored,
                list(expanded_actors),
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
                list(tokens),
                time_window_start,
                time_window_start,
                time_window_end,
                time_window_end,
                list(etypes_tuple) if etypes_tuple is not None else None,
                list(etypes_tuple) if etypes_tuple is not None else None,
                max_scan_records + 1,
            ),
        )
        raw_rows = list(cur.fetchall())

        return _evaluate_rows_and_build_receipt(
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            policy_version=policy_version,
            scope_kind="group_hierarchy",
            root_ids=roots,
            edge_kinds=(),
            time_window_start=time_window_start,
            time_window_end=time_window_end,
            entity_types=etypes_tuple,
            scanned_scope_ids=scope_ids,
            raw_rows=raw_rows,
            max_scan_records=max_scan_records,
            predicate=predicate,
            predicate_description=predicate_description,
            bm25_seq=bm25_seq,
            embed_seq=embed_seq,
            required_bm25_seq=req_bm25,
            required_embed_seq=req_embed,
            require_embed_watermark=require_embed_watermark,
            require_exhaustive=require_exhaustive,
            depth_truncated=depth_truncated,
            max_depth=max_depth,
        )

    return _run_in_repeatable_readonly(conn, _run)


def certify_project_graph_scope(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    root_ids: Sequence[str],
    predicate: EntityPredicate,
    predicate_description: str,
    policy_version: str = "v1",
    edge_kinds: Sequence[str] | None = None,
    time_window_start: datetime | None = None,
    time_window_end: datetime | None = None,
    entity_types: Sequence[str] | None = None,
    max_depth: int = 8,
    max_scan_records: int = 5_000,
    require_embed_watermark: bool = True,
    require_exhaustive: bool = False,
    branch: BranchScope | None = None,
) -> ScopeCompletenessReceipt:
    """Visible-only ``WITH RECURSIVE`` expansion of a project/entity graph at ``(S, T)``."""
    _validate_common_args(
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        time_window_start=time_window_start,
        time_window_end=time_window_end,
        max_depth=max_depth,
        max_scan_records=max_scan_records,
        branch=branch,
    )
    roots = tuple(sorted({r.strip() for r in root_ids if r.strip()}))
    if not roots:
        raise ValueError("root_ids must contain at least one non-empty ID")
    kinds_tuple = tuple(sorted(set(edge_kinds))) if edge_kinds is not None else ()
    etypes_tuple = tuple(sorted(set(entity_types))) if entity_types is not None else None

    def _run(cur: psycopg.Cursor[Any]) -> ScopeCompletenessReceipt:
        _is_live, tokens, bm25_seq, embed_seq, req_bm25, req_embed, _actor_kind = (
            _resolve_frontier_tokens_and_watermarks(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
            )
        )
        raw_rows: list[tuple[Any, ...]] = []
        scanned_ids: tuple[str, ...] = ()
        depth_truncated = False
        if tokens:
            # Close parent-container existence oracle: ONLY expand child records via
            # parent_entity_id when the principal is authorized for that parent container!
            auth_parent_ents = readonly.fetch_authorized_entity_heads(
                cur,
                company_id=company_id,
                entity_ids=roots,
                principal_tokens=tokens,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                use_live_fast_path=_is_live,
            )
            auth_parent_grps = readonly.fetch_authorized_group_titles(
                cur,
                company_id=company_id,
                group_ids=roots,
                principal_tokens=tokens,
            )
            authorized_parent_roots = sorted(
                set(auth_parent_ents.keys()) | set(auth_parent_grps.keys())
            )
            cur.execute(
                PROJECT_GRAPH_VISIBLE_RECURSIVE_SQL,
                (
                    company_id,
                    snapshot_seq,
                    as_of,
                    snapshot_seq,
                    as_of,
                    list(tokens),
                    list(roots),
                    authorized_parent_roots,
                    company_id,
                    snapshot_seq,
                    as_of,
                    snapshot_seq,
                    as_of,
                    list(kinds_tuple) if kinds_tuple else None,
                    list(kinds_tuple) if kinds_tuple else None,
                    max_depth,
                    max_depth,  # depth_probe: min_depth > max_depth BEFORE outer WHERE/LIMIT
                    max_depth,  # filtered_rows: min_depth <= max_depth
                    time_window_start,
                    time_window_start,
                    time_window_end,
                    time_window_end,
                    list(etypes_tuple) if etypes_tuple is not None else None,
                    list(etypes_tuple) if etypes_tuple is not None else None,
                    max_scan_records + 1,
                ),
            )
            fetched = list(cur.fetchall())
            depth_truncated = bool(fetched[0][10]) if fetched else False
            raw_rows = [r[:10] for r in fetched if r[0] is not None]
            scanned_ids = tuple(str(r[0]) for r in raw_rows[:max_scan_records])

        return _evaluate_rows_and_build_receipt(
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            policy_version=policy_version,
            scope_kind="project_graph",
            root_ids=roots,
            edge_kinds=kinds_tuple,
            time_window_start=time_window_start,
            time_window_end=time_window_end,
            entity_types=etypes_tuple,
            scanned_scope_ids=scanned_ids,
            raw_rows=raw_rows,
            max_scan_records=max_scan_records,
            predicate=predicate,
            predicate_description=predicate_description,
            bm25_seq=bm25_seq,
            embed_seq=embed_seq,
            required_bm25_seq=req_bm25,
            required_embed_seq=req_embed,
            require_embed_watermark=require_embed_watermark,
            require_exhaustive=require_exhaustive,
            depth_truncated=depth_truncated,
            max_depth=max_depth,
        )

    return _run_in_repeatable_readonly(conn, _run)
