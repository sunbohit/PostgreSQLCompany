"""Immutable ``EvidenceBundle`` freezer with visible-only bitemporal graph expansion (TC-20).

Design invariants:
1. Executes inside ONE ``REPEATABLE READ READ ONLY`` snapshot transaction (when called on an
   idle connection) so records, edges, version chains, parent containers, and watermarks are
   100% mutually consistent.
2. Visible-Only BFS over bitemporal ``entity_edges``:
   - Every candidate neighbor is authorized via exact ``(snapshot_seq, as_of)`` + ``INT4[]`` ACL
     BEFORE entering the BFS queue, so ``Public A -> Private B -> Public C`` stops dead at ``B``
     and NEVER exposes ``C``.
   - Cycle-safe (``visited`` set prevents infinite loops on ``A -> B -> A``).
   - Retracted/superseded edges are restored faithfully according to ``(snapshot_seq, as_of)``.
   - Emitted ``EvidenceEdge`` rows ONLY include edges whose BOTH endpoints are authorized.
3. Version evolution chains (``v1 -> v2 -> ...``) ONLY include historical versions that the
   principal is authorized to see (private earlier drafts never leak).
4. Whole-envelope parent container pruning matches ``observe()`` 1:1, and index watermarks are
   clamped to ``min(raw_seq, snapshot_seq)`` (zero future metadata side-channel).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import (
    EvidenceBundle,
    EvidenceEdge,
    EvidenceError,
    EvidenceExcerpt,
    EvidenceRecord,
    InclusionReason,
    ReadCoverage,
    RecordPage,
    ScopeCompletenessReceipt,
    VersionChainEntry,
)
from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.observation import AccessDeniedError, AuthorizationUnavailableError
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.retrieval.record_reader import (
    DEFAULT_PAGE_CHARS,
    DEFAULT_SHORT_RECORD_THRESHOLD,
    extract_document_outline,
    resolve_read_span,
)
from pgcompany.store import readonly


@dataclass(frozen=True)
class _AuthEntityRow:
    entity_id: str
    version: int
    entity_type: str
    parent_entity_id: str | None
    commit_seq: int
    occurred_at: datetime
    available_at: datetime
    effective_time: datetime | None
    actor_id: str
    title: str
    body_text: str
    metadata: dict[str, Any]
    binary_sha256: str | None
    content_sha256: str


def _resolve_tokens_fail_closed(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    is_live_frontier: bool,
) -> tuple[int, ...]:
    try:
        if is_live_frontier:
            return readonly.fetch_live_principal_tokens(
                cur, company_id=company_id, principal_id=principal_id
            )
        return readonly.fetch_historical_principal_tokens(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
        )
    except Exception as exc:
        raise AuthorizationUnavailableError(
            audit_reason=f"EvidenceBundle ACL lookup failed for {principal_id!r}: {exc}"
        ) from exc


def _fetch_clamped_watermarks(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    snapshot_seq: int,
) -> tuple[int, int]:
    cur.execute(
        "SELECT bm25_seq, embed_seq FROM company_index_watermarks WHERE company_id = %s",
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        return 0, 0
    return min(int(row[0]), snapshot_seq), min(int(row[1]), snapshot_seq)


def _fetch_authorized_entities_batch(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_ids: Sequence[str],
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    is_live_frontier: bool,
) -> dict[str, _AuthEntityRow]:
    if not entity_ids or not principal_tokens:
        return {}
    unique_ids = sorted(set(entity_ids))
    toks = list(principal_tokens)

    if is_live_frontier:
        cur.execute(
            """
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                   ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
                   ev.actor_id, ev.title, ev.body_text, ev.metadata_json,
                   ev.binary_sha256, ev.content_sha256
              FROM entity_versions ev
             WHERE ev.company_id = %s
               AND ev.entity_id = ANY(%s)
               AND ev.superseded_seq IS NULL
               AND ev.is_deleted = FALSE
               AND ev.available_at <= %s
               AND ev.acl_tokens && %s::int4[]
            """,
            (company_id, unique_ids, as_of, toks),
        )
    else:
        cur.execute(
            """
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                   ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
                   ev.actor_id, ev.title, ev.body_text, ev.metadata_json,
                   ev.binary_sha256, ev.content_sha256
              FROM entity_versions ev
             WHERE ev.company_id = %s
               AND ev.entity_id = ANY(%s)
               AND ev.commit_seq <= %s
               AND ev.available_at <= %s
               AND (
                   ev.superseded_seq IS NULL
                   OR ev.superseded_seq > %s
                   OR ev.superseded_available_at > %s
               )
               AND ev.is_deleted = FALSE
               AND ev.acl_tokens && %s::int4[]
            """,
            (company_id, unique_ids, snapshot_seq, as_of, snapshot_seq, as_of, toks),
        )

    out: dict[str, _AuthEntityRow] = {}
    for r in cur.fetchall():
        ent = _AuthEntityRow(
            entity_id=str(r[0]),
            version=int(r[1]),
            entity_type=str(r[2]),
            parent_entity_id=str(r[3]) if r[3] is not None else None,
            commit_seq=int(r[4]),
            occurred_at=r[5],
            available_at=r[6],
            effective_time=r[7],
            actor_id=str(r[8]),
            title=str(r[9]),
            body_text=str(r[10]),
            metadata=dict(r[11]) if isinstance(r[11], dict) else {},
            binary_sha256=str(r[12]) if r[12] is not None else None,
            content_sha256=str(r[13]).strip(),
        )
        out[ent.entity_id] = ent
    return out


def _fetch_bitemporal_edges_touching(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    frontier_ids: Sequence[str],
    snapshot_seq: int,
    as_of: datetime,
    edge_kinds: Sequence[str] | None,
) -> list[EvidenceEdge]:
    if not frontier_ids:
        return []
    ids_list = sorted(set(frontier_ids))
    if edge_kinds is not None:
        kinds_list = sorted(set(edge_kinds))
        if not kinds_list:
            return []
        cur.execute(
            """
            SELECT src_entity_id, edge_kind, dst_entity_id,
                   commit_seq, available_at, metadata_json
              FROM entity_edges
             WHERE company_id = %s
               AND (src_entity_id = ANY(%s) OR dst_entity_id = ANY(%s))
               AND edge_kind = ANY(%s)
               AND is_active = TRUE
               AND commit_seq <= %s
               AND available_at <= %s
               AND (
                   superseded_seq IS NULL
                   OR superseded_seq > %s
                   OR superseded_available_at > %s
               )
             ORDER BY src_entity_id ASC, edge_kind ASC, dst_entity_id ASC, commit_seq ASC
            """,
            (
                company_id,
                ids_list,
                ids_list,
                kinds_list,
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
            ),
        )
    else:
        cur.execute(
            """
            SELECT src_entity_id, edge_kind, dst_entity_id,
                   commit_seq, available_at, metadata_json
              FROM entity_edges
             WHERE company_id = %s
               AND (src_entity_id = ANY(%s) OR dst_entity_id = ANY(%s))
               AND is_active = TRUE
               AND commit_seq <= %s
               AND available_at <= %s
               AND (
                   superseded_seq IS NULL
                   OR superseded_seq > %s
                   OR superseded_available_at > %s
               )
             ORDER BY src_entity_id ASC, edge_kind ASC, dst_entity_id ASC, commit_seq ASC
            """,
            (
                company_id,
                ids_list,
                ids_list,
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
            ),
        )
    return [
        EvidenceEdge(
            src_entity_id=str(r[0]),
            edge_kind=str(r[1]),
            dst_entity_id=str(r[2]),
            commit_seq=int(r[3]),
            available_at=r[4],
            metadata=dict(r[5]) if isinstance(r[5], dict) else {},
        )
        for r in cur.fetchall()
    ]


def _fetch_authorized_version_chains(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    authorized_entities: Mapping[str, _AuthEntityRow],
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
) -> dict[str, tuple[VersionChainEntry, ...]]:
    """Fetch authorized historical versions ``v1 -> ... -> current`` (private drafts omitted)."""
    if not authorized_entities or not principal_tokens:
        return {}
    cur.execute(
        """
        SELECT entity_id, version, commit_seq, occurred_at, available_at,
               actor_id, title, content_sha256
          FROM entity_versions
         WHERE company_id = %s
           AND entity_id = ANY(%s)
           AND commit_seq <= %s
           AND available_at <= %s
           AND is_deleted = FALSE
           AND acl_tokens && %s::int4[]
         ORDER BY entity_id ASC, version ASC
        """,
        (
            company_id,
            sorted(authorized_entities.keys()),
            snapshot_seq,
            as_of,
            list(principal_tokens),
        ),
    )
    grouped: dict[str, list[VersionChainEntry]] = {}
    for r in cur.fetchall():
        eid = str(r[0])
        ver = int(r[1])
        head = authorized_entities.get(eid)
        if head is None or ver > head.version:
            continue
        grouped.setdefault(eid, []).append(
            VersionChainEntry(
                version=ver,
                commit_seq=int(r[2]),
                occurred_at=r[3],
                available_at=r[4],
                actor_id=str(r[5]),
                title=str(r[6]),
                content_sha256=str(r[7]).strip(),
            )
        )
    return {eid: tuple(entries) for eid, entries in grouped.items()}


def _resolve_authorized_parent_titles(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    parent_ids: Sequence[str],
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    is_live_frontier: bool,
) -> dict[str, str]:
    if not parent_ids or not principal_tokens:
        return {}
    vis_ents = readonly.fetch_authorized_entity_heads(
        cur,
        company_id=company_id,
        entity_ids=parent_ids,
        principal_tokens=principal_tokens,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        use_live_fast_path=is_live_frontier,
    )
    vis_grps = readonly.fetch_authorized_group_titles(
        cur,
        company_id=company_id,
        group_ids=parent_ids,
        principal_tokens=principal_tokens,
    )
    resolved: dict[str, str] = {}
    for pid in set(parent_ids):
        if pid in vis_ents:
            resolved[pid] = vis_ents[pid][3]
        elif pid in vis_grps:
            resolved[pid] = vis_grps[pid]
    return resolved


def _build_evidence_bundle_on_cursor(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    policy_version: str,
    seed_entity_ids: Sequence[str],
    seed_pages: Sequence[RecordPage],
    seed_spans: Mapping[str, Sequence[CharSpan]] | None,
    expand_edges: bool,
    expand_edge_kinds: Sequence[str] | None,
    max_hops: int,
    max_entities: int,
    include_version_chain: bool,
    short_threshold: int,
    page_chars: int,
    full_read_seeds: bool,
    strict_seeds: bool,
    completeness_receipts: Sequence[ScopeCompletenessReceipt],
) -> EvidenceBundle:
    try:
        frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=as_of)
    except Exception as exc:
        raise AuthorizationUnavailableError(
            audit_reason=f"Failed reading company frontier for {company_id}: {exc}"
        ) from exc

    if frontier is None:
        raise AccessDeniedError(audit_reason=f"Company {company_id} not found")

    current_commit_seq, has_future_transition = frontier
    is_live_frontier = snapshot_seq >= current_commit_seq and not has_future_transition
    bm25_seq, embed_seq = _fetch_clamped_watermarks(
        cur, company_id=company_id, snapshot_seq=snapshot_seq
    )
    tokens = _resolve_tokens_fail_closed(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        is_live_frontier=is_live_frontier,
    )

    # Combine explicit seed IDs, seed_pages, and seed_spans keys deterministically
    explicit_spans: dict[str, list[CharSpan]] = {}
    all_seed_ids: list[str] = list(seed_entity_ids)
    for page in seed_pages:
        if page.company_id != company_id or page.principal_id != principal_id:
            raise ValueError(
                f"seed_page for {page.entity_id!r} belongs to ({page.company_id}, "
                f"{page.principal_id!r}), not ({company_id}, {principal_id!r})"
            )
        if page.snapshot_seq != snapshot_seq or page.as_of != as_of:
            raise ValueError(
                f"seed_page for {page.entity_id!r} anchored at (seq={page.snapshot_seq}, "
                f"as_of={page.as_of.isoformat()}) does not match bundle anchor"
            )
        all_seed_ids.append(page.entity_id)
        explicit_spans.setdefault(page.entity_id, []).append(page.returned_span)
    if seed_spans is not None:
        for eid, sps in seed_spans.items():
            all_seed_ids.append(eid)
            explicit_spans.setdefault(eid, []).extend(sps)

    unique_seeds = sorted(set(all_seed_ids))
    auth_seeds = _fetch_authorized_entities_batch(
        cur,
        company_id=company_id,
        entity_ids=unique_seeds,
        principal_tokens=tokens,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        is_live_frontier=is_live_frontier,
    )
    if strict_seeds and len(auth_seeds) != len(unique_seeds):
        denied = sorted(set(unique_seeds) - set(auth_seeds))
        raise AccessDeniedError(
            audit_reason=f"Principal {principal_id!r} denied seed entities {denied!r}"
        )
    for page in seed_pages:
        ent = auth_seeds.get(page.entity_id)
        if ent is not None and (
            ent.version != page.version or ent.content_sha256 != page.content_sha256
        ):
            raise ValueError(
                f"seed_page for {page.entity_id!r} (v{page.version}, {page.content_sha256[:8]}) "
                f"does not match snapshot head (v{ent.version}, {ent.content_sha256[:8]})"
            )

    authorized_entities: dict[str, _AuthEntityRow] = dict(auth_seeds)
    inclusion_meta: dict[str, tuple[InclusionReason, int]] = {
        eid: ("seed", 0) for eid in auth_seeds
    }
    raw_edges_seen: dict[tuple[str, str, str, int], EvidenceEdge] = {}
    graph_truncated = False

    # Visible-Only BFS: NEVER enqueue an unauthorized node (blocks A -> Private B -> Public C!)
    if expand_edges and max_hops > 0 and auth_seeds:
        frontier_ids = sorted(auth_seeds.keys())
        visited: set[str] = set(frontier_ids)

        for hop in range(1, max_hops + 1):
            if not frontier_ids:
                break
            touching = _fetch_bitemporal_edges_touching(
                cur,
                company_id=company_id,
                frontier_ids=frontier_ids,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                edge_kinds=expand_edge_kinds,
            )
            candidate_neighbors: dict[str, str] = {}
            for edge in touching:
                ekey = (edge.src_entity_id, edge.edge_kind, edge.dst_entity_id, edge.commit_seq)
                raw_edges_seen[ekey] = edge
                for endpoint in (edge.src_entity_id, edge.dst_entity_id):
                    if endpoint not in visited and endpoint not in candidate_neighbors:
                        candidate_neighbors[endpoint] = edge.edge_kind

            if not candidate_neighbors:
                break

            # Authorize candidate neighbors BEFORE adding them to the next BFS frontier!
            auth_neighbors = _fetch_authorized_entities_batch(
                cur,
                company_id=company_id,
                entity_ids=sorted(candidate_neighbors.keys()),
                principal_tokens=tokens,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                is_live_frontier=is_live_frontier,
            )
            # Mark ALL probed candidates visited (unauthorized B stays blocked permanently!)
            visited.update(candidate_neighbors.keys())

            next_frontier: list[str] = []
            for nid in sorted(auth_neighbors.keys()):
                if len(authorized_entities) >= max_entities:
                    graph_truncated = True
                    break
                authorized_entities[nid] = auth_neighbors[nid]
                reason: InclusionReason = (
                    "attachment" if candidate_neighbors[nid] == "attaches" else "edge_expansion"
                )
                inclusion_meta[nid] = (reason, hop)
                next_frontier.append(nid)
            frontier_ids = next_frontier
            if graph_truncated:
                break

        # Fetch internal edges among the final authorized frontier so intra-frontier links show up
        if frontier_ids:
            for edge in _fetch_bitemporal_edges_touching(
                cur,
                company_id=company_id,
                frontier_ids=frontier_ids,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                edge_kinds=expand_edge_kinds,
            ):
                ekey = (edge.src_entity_id, edge.edge_kind, edge.dst_entity_id, edge.commit_seq)
                raw_edges_seen[ekey] = edge

    # Retain ONLY edges whose BOTH endpoints are authorized visible entities in the bundle
    final_ids = set(authorized_entities.keys())
    safe_edges = tuple(
        edge
        for edge in raw_edges_seen.values()
        if edge.src_entity_id in final_ids and edge.dst_entity_id in final_ids
    )

    # Authorized version evolution chains (v1 -> v2 -> ...)
    version_chains = (
        _fetch_authorized_version_chains(
            cur,
            company_id=company_id,
            authorized_entities=authorized_entities,
            principal_tokens=tokens,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
        )
        if include_version_chain
        else {}
    )

    # Whole-envelope parent container pruning identical to observe.py
    parent_ids = [
        e.parent_entity_id for e in authorized_entities.values() if e.parent_entity_id is not None
    ]
    auth_parents = _resolve_authorized_parent_titles(
        cur,
        company_id=company_id,
        parent_ids=parent_ids,
        principal_tokens=tokens,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        is_live_frontier=is_live_frontier,
    )

    # Build immutable EvidenceRecord entries with honest ReadCoverage
    records: list[EvidenceRecord] = []
    for eid in sorted(authorized_entities.keys()):
        ent = authorized_entities[eid]
        total = len(ent.body_text)
        raw_sps = explicit_spans.get(eid)
        if raw_sps:
            resolved = [
                resolve_read_span(
                    ent.body_text,
                    at=sp,
                    short_threshold=short_threshold,
                    page_chars=page_chars,
                )
                for sp in raw_sps
            ]
        elif full_read_seeds and inclusion_meta[eid][0] == "seed":
            resolved = [CharSpan(0, total)]
        else:
            resolved = [
                resolve_read_span(
                    ent.body_text,
                    short_threshold=short_threshold,
                    page_chars=page_chars,
                )
            ]
        coverage = ReadCoverage(total_chars=total, spans=tuple(resolved))
        excerpts = tuple(
            EvidenceExcerpt(span=sp, text=ent.body_text[sp.char_start : sp.char_end])
            for sp in coverage.spans
        )
        outline = extract_document_outline(ent.body_text, fallback_window_chars=page_chars)
        safe_parent_id = (
            ent.parent_entity_id
            if (ent.parent_entity_id is not None and ent.parent_entity_id in auth_parents)
            else None
        )
        safe_parent_title = auth_parents[safe_parent_id] if safe_parent_id is not None else ""
        reason, hop_dist = inclusion_meta[eid]

        records.append(
            EvidenceRecord(
                entity_id=ent.entity_id,
                version=ent.version,
                entity_type=ent.entity_type,
                title=ent.title,
                parent_entity_id=safe_parent_id,
                parent_title=safe_parent_title,
                commit_seq=ent.commit_seq,
                occurred_at=ent.occurred_at,
                available_at=ent.available_at,
                effective_time=ent.effective_time,
                actor_id=ent.actor_id,
                content_sha256=ent.content_sha256,
                binary_sha256=ent.binary_sha256,
                coverage=coverage,
                excerpts=excerpts,
                outline=outline,
                version_chain=version_chains.get(eid, ()),
                metadata=dict(ent.metadata),
                inclusion_reason=reason,
                hop_distance=hop_dist,
            )
        )

    return EvidenceBundle(
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        policy_version=policy_version,
        bm25_seq=bm25_seq,
        embed_seq=embed_seq,
        records=tuple(records),
        edges=safe_edges,
        completeness_receipts=tuple(completeness_receipts),
        graph_truncated=graph_truncated,
    )


def build_evidence_bundle(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    seed_entity_ids: Sequence[str] = (),
    seed_pages: Sequence[RecordPage] = (),
    seed_spans: Mapping[str, Sequence[CharSpan]] | None = None,
    policy_version: str = "v1",
    expand_edges: bool = True,
    expand_edge_kinds: Sequence[str] | None = None,
    max_hops: int = 2,
    max_entities: int = 100,
    include_version_chain: bool = True,
    short_threshold: int = DEFAULT_SHORT_RECORD_THRESHOLD,
    page_chars: int = DEFAULT_PAGE_CHARS,
    full_read_seeds: bool = False,
    strict_seeds: bool = False,
    completeness_receipts: Sequence[ScopeCompletenessReceipt] = (),
    branch: BranchScope | None = None,
) -> EvidenceBundle:
    """Freeze an immutable, hash-bound ``EvidenceBundle`` at ``(W, P, S, T, policy_version)``."""
    if branch is not None and branch.is_isolated:
        raise UnsupportedBranchError(
            f"Isolated BranchScope ({branch.branch_id!r}) is not supported for EvidenceBundle; "
            "query the frozen base snapshot or materialize via fork_company()."
        )
    if as_of.tzinfo is None:
        raise ValueError("build_evidence_bundle() requires timezone-aware as_of")
    if type(snapshot_seq) is not int or snapshot_seq < 0:
        raise ValueError("snapshot_seq must be a non-negative integer")
    if type(max_hops) is not int or max_hops < 0:
        raise ValueError(f"max_hops must be >= 0, got {max_hops!r}")
    if type(max_entities) is not int or max_entities < 1:
        raise ValueError(f"max_entities must be >= 1, got {max_entities!r}")

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            cur.execute("SHOW transaction_isolation")
            iso_row = cur.fetchone()
            iso = str(iso_row[0]).lower() if iso_row else ""
            if iso not in {"repeatable read", "serializable"}:
                raise EvidenceError(
                    "build_evidence_bundle() requires an idle connection or an active "
                    f"REPEATABLE READ / SERIALIZABLE transaction (got active {iso!r} "
                    "transaction); commit or roll back prior queries first."
                )
            return _build_evidence_bundle_on_cursor(
                cur,
                company_id=company_id,
                principal_id=principal_id,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                policy_version=policy_version,
                seed_entity_ids=seed_entity_ids,
                seed_pages=seed_pages,
                seed_spans=seed_spans,
                expand_edges=expand_edges,
                expand_edge_kinds=expand_edge_kinds,
                max_hops=max_hops,
                max_entities=max_entities,
                include_version_chain=include_version_chain,
                short_threshold=short_threshold,
                page_chars=page_chars,
                full_read_seeds=full_read_seeds,
                strict_seeds=strict_seeds,
                completeness_receipts=completeness_receipts,
            )

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        return _build_evidence_bundle_on_cursor(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            policy_version=policy_version,
            seed_entity_ids=seed_entity_ids,
            seed_pages=seed_pages,
            seed_spans=seed_spans,
            expand_edges=expand_edges,
            expand_edge_kinds=expand_edge_kinds,
            max_hops=max_hops,
            max_entities=max_entities,
            include_version_chain=include_version_chain,
            short_threshold=short_threshold,
            page_chars=page_chars,
            full_read_seeds=full_read_seeds,
            strict_seeds=strict_seeds,
            completeness_receipts=completeness_receipts,
        )
