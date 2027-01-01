"""In-database PostgreSQL hybrid retrieval engine (ParadeDB BM25 + pgvector halfvec) (TC-19).

Implements the four-stage low-latency pipeline (Plan 03 §B.2 & TC-19):
  Stage 1: L1 LRU -> L2 PG UNLOGGED ``query_embedding_cache`` -> micro-batch ``EmbeddingProvider``
           (strictly outside the read-only retrieval transaction).
  Stage 2: Single ``SET LOCAL TRANSACTION READ ONLY`` snapshot enforcing exact bitemporal &
           ``INT4[]`` ACL filtering across live frontier (Partial HNSW Iterative Scan + BM25)
           and historical slice (bitemporal BM25 Top-200 + exact ``halfvec`` cosine) paths,
           followed by zero-side-channel principal-scoped BM25 rescoring, fusion, ``entity_id``
           deduplication, and deterministic ``chunk_id ASC`` tie-breaking.
  Stage 3: Optional Cross-Encoder reranking on Top-30 concise chunks.
  Stage 4: Lazy Top-K rendering of focused snippets, ``parent_title``, and ``CharSpan`` pointers,
           plus honest slice-clamped watermarks (``bm25_seq``, ``embed_seq``) and ``truncated``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.observation import AuthorizationUnavailableError
from pgcompany.contracts.retrieval import (
    CharSpan,
    EmbeddingProvider,
    QueryCacheLayer,
    RerankProvider,
    RetrievalError,
    RetrievalQuery,
    RetrievalResult,
    SearchHit,
    SearchTimings,
)
from pgcompany.retrieval._pg_sql import (
    HISTORICAL_SLICE_COUNT_PROBE_SQL,
    build_historical_bm25_query,
    build_historical_vec_query,
    build_live_bm25_query,
    build_live_vec_query,
)
from pgcompany.retrieval._query_compiler import (
    ParsedSearchQuery,
    build_focused_snippet,
    matches_exact_phrases,
    parse_search_query,
    score_visible_candidates_bm25,
    tokenize_text,
)
from pgcompany.retrieval.port import RetrievalConfig
from pgcompany.retrieval.rerank_client import (
    DeterministicHashEmbeddingProvider,
    QueryEmbeddingCache,
    RerankClient,
)
from pgcompany.store import _overlay_reads, _overlay_tool_reads, readonly


@dataclass(frozen=True)
class _RawCandidate:
    chunk_id: int
    entity_id: str
    version: int
    entity_type: str
    parent_entity_id: str | None
    parent_title: str
    owner_actor_id: str
    commit_seq: int
    available_at: datetime
    char_start: int
    char_end: int
    title_text: str
    chunk_text: str


@dataclass(frozen=True)
class _FusedCandidate:
    row: _RawCandidate
    bm25_score: float
    vec_score: float
    fused_score: float
    rerank_score: float | None = None


def _row_to_candidate(row: tuple[Any, ...]) -> _RawCandidate:
    return _RawCandidate(
        chunk_id=int(row[0]),
        entity_id=str(row[1]),
        version=int(row[2]),
        entity_type=str(row[3]),
        parent_entity_id=str(row[4]) if row[4] is not None else None,
        parent_title=str(row[5]),
        owner_actor_id=str(row[6]),
        commit_seq=int(row[7]),
        available_at=row[8],
        char_start=int(row[9]),
        char_end=int(row[10]),
        title_text=str(row[11]),
        chunk_text=str(row[12]),
    )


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
            audit_reason=f"Retrieval ACL token lookup failed for {principal_id!r}: {exc}"
        ) from exc


def _resolve_authorized_parent_titles(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    parent_ids: Sequence[str],
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    is_live_frontier: bool,
    branch: BranchScope | None = None,
) -> dict[str, str]:
    """Resolve ``parent_entity_id -> title`` strictly through the same ACL gate as ``observe()``."""
    if not parent_ids or not principal_tokens:
        return {}
    visible_entities = _overlay_reads.fetch_authorized_entity_heads_merged(
        cur,
        company_id=company_id,
        entity_ids=parent_ids,
        principal_tokens=principal_tokens,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        use_live_fast_path=is_live_frontier,
        branch=branch,
    )
    visible_groups = readonly.fetch_authorized_group_titles(
        cur,
        company_id=company_id,
        group_ids=parent_ids,
        principal_tokens=principal_tokens,
    )
    resolved: dict[str, str] = {}
    for pid in set(parent_ids):
        if pid in visible_entities:
            resolved[pid] = visible_entities[pid][3]
        elif pid in visible_groups:
            resolved[pid] = visible_groups[pid]
    return resolved


def _fetch_clamped_watermarks(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    snapshot_seq: int,
) -> tuple[int, int]:
    """Return ``(bm25_seq, embed_seq)`` clamped to ``snapshot_seq`` (zero future side-channel)."""
    cur.execute(
        """
        SELECT bm25_seq, embed_seq
          FROM company_index_watermarks
         WHERE company_id = %s
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        return 0, 0
    return min(int(row[0]), snapshot_seq), min(int(row[1]), snapshot_seq)


class PgHybridRetriever:
    """In-database PostgreSQL 17 BM25 + ``pgvector`` dual-path hybrid retrieval engine."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        rerank_provider: RerankProvider | None = None,
        config: RetrievalConfig | None = None,
        allow_cache_write: bool = True,
    ) -> None:
        self._config = config or RetrievalConfig()
        provider = (
            embedding_provider
            if embedding_provider is not None
            else DeterministicHashEmbeddingProvider()
        )
        self._query_cache = QueryEmbeddingCache(
            provider,
            lru_maxsize=self._config.query_lru_maxsize,
        )
        self._rerank_client = RerankClient(
            rerank_provider,
            enabled=rerank_provider is not None,
        )
        self._allow_cache_write = allow_cache_write

    @property
    def config(self) -> RetrievalConfig:
        return self._config

    @property
    def query_cache(self) -> QueryEmbeddingCache:
        return self._query_cache

    def warm_query_embedding(
        self,
        conn: psycopg.Connection[Any],
        query_text: str,
        *,
        company_id: UUID | None = None,
    ) -> tuple[str, QueryCacheLayer]:
        """Pre-populate L1/L2 query embedding cache BEFORE opening an outer DB transaction.

        Enforces the zero-inference-in-transaction invariant: if ``conn`` already has an active
        transaction and both L1 LRU and L2 ``query_embedding_cache`` miss, raises
        ``RetrievalError`` fail-closed rather than calling ``EmbeddingProvider`` inside the txn.
        """
        parsed = parse_search_query(query_text)
        lru_lit = self._query_cache.get_from_lru(parsed.normalized_query)
        if lru_lit is not None:
            return lru_lit, "lru"

        in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
        if in_outer_tx:
            with conn.cursor() as cur:
                pg_lit = self._query_cache.lookup_pg_cache_on_cursor(cur, parsed.normalized_query)
            if pg_lit is not None:
                return pg_lit, "pg_cache"
            raise RetrievalError(
                "Cannot invoke EmbeddingProvider inside an active database transaction; "
                "call warm_query_embedding() before opening the transaction."
            )

        return self._query_cache.get_or_compute_literal(
            conn,
            parsed.normalized_query,
            company_id=company_id,
            allow_pg_write=self._allow_cache_write,
        )

    def _run_live_frontier_recall(
        self,
        cur: psycopg.Cursor[Any],
        *,
        query: RetrievalQuery,
        parsed: ParsedSearchQuery,
        tokens: Sequence[int],
        query_vec_lit: str | None,
    ) -> tuple[dict[int, _RawCandidate], dict[int, float], bool]:
        """Live frontier path: ``idx_chunks_bm25`` + pure Partial ``idx_chunks_live_hnsw``."""
        candidates: dict[int, _RawCandidate] = {}
        vec_scores: dict[int, float] = {}

        bm25_sql, bm25_params = build_live_bm25_query(
            company_id=query.company_id,
            parsed=parsed,
            as_of=query.as_of,
            tokens=tokens,
            query_vec_lit=query_vec_lit,
            filters=query.filters,
            limit=self._config.bm25_live_limit,
        )
        cur.execute(bm25_sql, bm25_params)
        bm25_rows = cur.fetchall()
        bm25_hit_limit = len(bm25_rows) >= self._config.bm25_live_limit
        for r in bm25_rows:
            cand = _row_to_candidate(r)
            candidates[cand.chunk_id] = cand
            raw_v = float(r[14])
            if raw_v >= self._config.min_vec_score:
                vec_scores[cand.chunk_id] = raw_v

        vec_hit_limit = False
        if query_vec_lit is not None:
            if self._config.hnsw_iterative_scan != "off":
                cur.execute(
                    "SELECT set_config('hnsw.iterative_scan', %s, true)",
                    (self._config.hnsw_iterative_scan,),
                )
                cur.execute(
                    "SELECT set_config('hnsw.max_scan_tuples', %s, true)",
                    (str(self._config.hnsw_max_scan_tuples),),
                )
            vec_sql, vec_params = build_live_vec_query(
                company_id=query.company_id,
                as_of=query.as_of,
                tokens=tokens,
                query_vec_lit=query_vec_lit,
                filters=query.filters,
                limit=self._config.vec_live_limit,
            )
            cur.execute(vec_sql, vec_params)
            vec_rows = cur.fetchall()
            vec_hit_limit = len(vec_rows) >= self._config.vec_live_limit
            for r in vec_rows:
                raw_v = float(r[13])
                if raw_v < self._config.min_vec_score:
                    continue
                cand = _row_to_candidate(r)
                if not matches_exact_phrases(cand.title_text, cand.chunk_text, parsed):
                    continue
                candidates.setdefault(cand.chunk_id, cand)
                vec_scores[cand.chunk_id] = max(vec_scores.get(cand.chunk_id, 0.0), raw_v)

        return candidates, vec_scores, (bm25_hit_limit or vec_hit_limit)

    def _run_historical_slice_recall(
        self,
        cur: psycopg.Cursor[Any],
        *,
        query: RetrievalQuery,
        parsed: ParsedSearchQuery,
        tokens: Sequence[int],
        query_vec_lit: str | None,
    ) -> tuple[dict[int, _RawCandidate], dict[int, float], bool]:
        """Historical slice path: full bitemporal BM25 Top-200 + exact ``halfvec`` cosine."""
        candidates: dict[int, _RawCandidate] = {}
        vec_scores: dict[int, float] = {}

        bm25_sql, bm25_params = build_historical_bm25_query(
            company_id=query.company_id,
            snapshot_seq=query.snapshot_seq,
            parsed=parsed,
            as_of=query.as_of,
            tokens=tokens,
            query_vec_lit=query_vec_lit,
            filters=query.filters,
            limit=self._config.bm25_historical_limit,
        )
        cur.execute(bm25_sql, bm25_params)
        bm25_rows = cur.fetchall()
        bm25_hit_limit = len(bm25_rows) >= self._config.bm25_historical_limit
        for r in bm25_rows:
            cand = _row_to_candidate(r)
            candidates[cand.chunk_id] = cand
            raw_v = float(r[14])
            if raw_v >= self._config.min_vec_score:
                vec_scores[cand.chunk_id] = raw_v

        # Compact-memory adaptive semantic recall on historical slices: run exact bitemporal
        # halfvec cosine recall when within exact-scan budget; for giant companies, rely on BM25
        # Top-200 exact halfvec rescoring above and honestly mark vector recall as truncated.
        vec_truncated = False
        if query_vec_lit is not None:
            if self._config.historical_exact_vec_max_rows <= 0:
                vec_truncated = True
            else:
                cur.execute(
                    HISTORICAL_SLICE_COUNT_PROBE_SQL,
                    (
                        query.company_id,
                        query.snapshot_seq,
                        query.as_of,
                        query.snapshot_seq,
                        query.as_of,
                        list(tokens),
                        self._config.historical_exact_vec_max_rows + 1,
                    ),
                )
                cnt_row = cur.fetchone()
                slice_count = int(cnt_row[0]) if cnt_row is not None else 0
                if slice_count <= self._config.historical_exact_vec_max_rows:
                    vec_sql, vec_params = build_historical_vec_query(
                        company_id=query.company_id,
                        snapshot_seq=query.snapshot_seq,
                        as_of=query.as_of,
                        tokens=tokens,
                        query_vec_lit=query_vec_lit,
                        filters=query.filters,
                        limit=self._config.vec_historical_limit,
                    )
                    cur.execute(vec_sql, vec_params)
                    vec_rows = cur.fetchall()
                    vec_truncated = len(vec_rows) >= self._config.vec_historical_limit
                    for r in vec_rows:
                        raw_v = float(r[13])
                        if raw_v < self._config.min_vec_score:
                            continue
                        cand = _row_to_candidate(r)
                        if not matches_exact_phrases(cand.title_text, cand.chunk_text, parsed):
                            continue
                        candidates.setdefault(cand.chunk_id, cand)
                        vec_scores[cand.chunk_id] = max(vec_scores.get(cand.chunk_id, 0.0), raw_v)
                else:
                    vec_truncated = True

        return candidates, vec_scores, (bm25_hit_limit or vec_truncated)

    def _fuse_and_deduplicate(
        self,
        *,
        parsed: ParsedSearchQuery,
        candidates: dict[int, _RawCandidate],
        vec_scores: dict[int, float],
    ) -> list[_FusedCandidate]:
        if not candidates:
            return []

        # Zero-side-channel BM25 scoring over ALL authorized visible candidates (including
        # vector-recalled hits below BM25 Top-K) so fusion weights remain completely consistent.
        bm25_input = [
            (cid, candidates[cid].title_text, candidates[cid].chunk_text)
            for cid in sorted(candidates)
        ]
        bm25_norm = score_visible_candidates_bm25(parsed, bm25_input)

        has_any_vec = any(v > 0.0 for v in vec_scores.values())
        w_sum = self._config.bm25_weight + self._config.vec_weight
        w_bm25 = self._config.bm25_weight / w_sum
        w_vec = self._config.vec_weight / w_sum

        best_per_entity: dict[str, _FusedCandidate] = {}
        for cid in sorted(candidates):
            cand = candidates[cid]
            b_score = bm25_norm.get(cid, 0.0)
            v_score = vec_scores.get(cid, 0.0)
            fused = (w_bm25 * b_score + w_vec * v_score) if has_any_vec else b_score
            item = _FusedCandidate(
                row=cand,
                bm25_score=b_score,
                vec_score=v_score,
                fused_score=fused,
            )
            prev = best_per_entity.get(cand.entity_id)
            if prev is None or (
                (-item.fused_score, item.row.chunk_id) < (-prev.fused_score, prev.row.chunk_id)
            ):
                best_per_entity[cand.entity_id] = item

        ranked = list(best_per_entity.values())
        ranked.sort(key=lambda item: (-item.fused_score, item.row.chunk_id))
        return ranked

    def search(
        self,
        conn: psycopg.Connection[Any],
        query: RetrievalQuery,
    ) -> RetrievalResult:
        """Execute the 4-stage hybrid search pipeline under exact bitemporal & ACL boundaries."""
        iso_branch = _overlay_reads.validate_branch_for_company(query.branch, query.company_id)

        t_total_start = time.perf_counter()
        parsed = parse_search_query(query.query_text)

        # ---- Stage 1 & 2: Two-tier query cache + READ ONLY PostgreSQL hybrid recall ----
        # Piggyback L2 PG cache lookup onto the Stage-2 read-only transaction (saves 2 RTTs on
        # warm hits). On L2 miss, exit the read-only txn BEFORE invoking EmbeddingProvider so
        # inference NEVER runs inside an open database transaction!
        embed_ms = 0.0
        query_vec_lit: str | None = None
        cache_layer: QueryCacheLayer = "none"
        if query.enable_vector:
            t_lru = time.perf_counter()
            lru_lit = self._query_cache.get_from_lru(parsed.normalized_query)
            embed_ms += (time.perf_counter() - t_lru) * 1000.0
            if lru_lit is not None:
                query_vec_lit = lru_lit
                cache_layer = "lru"

        bm25_seq = 0
        embed_seq = 0
        candidates: dict[int, _RawCandidate] = {}
        vec_scores: dict[int, float] = {}
        recall_truncated = False
        authorized_parents: dict[str, str] = {}

        in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS

        def _execute_stage2(cur: psycopg.Cursor[Any], vec_lit: str | None) -> None:
            nonlocal bm25_seq, embed_seq, candidates, vec_scores, recall_truncated
            nonlocal authorized_parents
            frontier = readonly.fetch_company_frontier_state(
                cur,
                company_id=query.company_id,
                as_of=query.as_of,
            )
            if frontier is None:
                return
            current_commit_seq, has_future_transition = frontier
            base_slice_seq = (
                min(query.snapshot_seq, iso_branch.base_snapshot_seq)
                if iso_branch is not None
                else query.snapshot_seq
            )
            base_is_live = base_slice_seq == current_commit_seq and not has_future_transition
            is_live_frontier = iso_branch is None and base_is_live
            bm25_seq, embed_seq = _fetch_clamped_watermarks(
                cur,
                company_id=query.company_id,
                snapshot_seq=base_slice_seq,
            )
            if iso_branch is not None:
                bm25_seq = max(bm25_seq, query.snapshot_seq)
                try:
                    tokens = _overlay_reads.resolve_branch_principal_tokens(
                        cur,
                        company_id=query.company_id,
                        principal_id=query.principal_id,
                        snapshot_seq=query.snapshot_seq,
                        as_of=query.as_of,
                        branch=iso_branch,
                        base_is_live_frontier=base_is_live,
                    )
                except Exception as exc:
                    raise AuthorizationUnavailableError(
                        audit_reason=(
                            f"Branch retrieval ACL lookup failed for {query.principal_id!r}: {exc}"
                        )
                    ) from exc
            else:
                tokens = _resolve_tokens_fail_closed(
                    cur,
                    company_id=query.company_id,
                    principal_id=query.principal_id,
                    snapshot_seq=query.snapshot_seq,
                    as_of=query.as_of,
                    is_live_frontier=is_live_frontier,
                )
            if not tokens:
                return
            # Close parent-container existence oracle on SearchFilters.parent_entity_id
            if query.filters.parent_entity_id is not None:
                allowed_filter_parents = _resolve_authorized_parent_titles(
                    cur,
                    company_id=query.company_id,
                    parent_ids=(query.filters.parent_entity_id,),
                    principal_tokens=tokens,
                    snapshot_seq=query.snapshot_seq,
                    as_of=query.as_of,
                    is_live_frontier=is_live_frontier,
                    branch=iso_branch,
                )
                if query.filters.parent_entity_id not in allowed_filter_parents:
                    return

            base_query = (
                replace(query, snapshot_seq=base_slice_seq)
                if iso_branch is not None and base_slice_seq != query.snapshot_seq
                else query
            )
            if base_is_live:
                candidates, vec_scores, recall_truncated = self._run_live_frontier_recall(
                    cur,
                    query=base_query,
                    parsed=parsed,
                    tokens=tokens,
                    query_vec_lit=vec_lit,
                )
            else:
                candidates, vec_scores, recall_truncated = self._run_historical_slice_recall(
                    cur,
                    query=base_query,
                    parsed=parsed,
                    tokens=tokens,
                    query_vec_lit=vec_lit,
                )

            # Merge UNLOGGED branch_search_chunks & suppress overridden/deleted/revoked base hits
            if iso_branch is not None:
                overridden_eids, branch_rows = _overlay_tool_reads.fetch_branch_retrieval_delta(
                    cur,
                    company_id=query.company_id,
                    principal_tokens=tokens,
                    snapshot_seq=query.snapshot_seq,
                    as_of=query.as_of,
                    entity_types=query.filters.entity_types,
                    parent_entity_id=query.filters.parent_entity_id,
                    owner_actor_id=query.filters.owner_actor_id,
                    after=query.filters.available_after,
                    before=query.filters.available_before,
                    query_vec_lit=vec_lit,
                    branch=iso_branch,
                )
                if overridden_eids:
                    drop_ids = [
                        cid for cid, c in candidates.items() if c.entity_id in overridden_eids
                    ]
                    for cid in drop_ids:
                        candidates.pop(cid, None)
                        vec_scores.pop(cid, None)

                free_term_set = frozenset(parsed.free_terms)
                for brow in branch_rows:
                    cand = _row_to_candidate(brow[:13])
                    if parsed.exact_phrase_token_seqs and not matches_exact_phrases(
                        cand.title_text, cand.chunk_text, parsed
                    ):
                        continue
                    cand_tokens = set(tokenize_text(cand.title_text)) | set(
                        tokenize_text(cand.chunk_text)
                    )
                    lex_hit = bool(parsed.exact_phrase_token_seqs) or bool(
                        free_term_set & cand_tokens
                    )
                    sim = float(brow[13]) if brow[13] is not None else None
                    vec_hit = sim is not None and sim >= self._config.min_vec_score
                    if lex_hit or vec_hit:
                        candidates[cand.chunk_id] = cand
                        if vec_hit and sim is not None:
                            vec_scores[cand.chunk_id] = sim

            # Whole-envelope parent pruning (same ACL rule as observe.py): never leak
            # unauthorized parent_entity_id or parent_title from denormalized search_chunks.
            cand_parent_ids = [
                c.parent_entity_id for c in candidates.values() if c.parent_entity_id is not None
            ]
            if cand_parent_ids:
                authorized_parents = _resolve_authorized_parent_titles(
                    cur,
                    company_id=query.company_id,
                    parent_ids=cand_parent_ids,
                    principal_tokens=tokens,
                    snapshot_seq=query.snapshot_seq,
                    as_of=query.as_of,
                    is_live_frontier=is_live_frontier,
                    branch=iso_branch,
                )

        needs_compute = False
        t_sql_start = time.perf_counter()
        with conn.transaction(), conn.cursor() as cur:
            if not in_outer_tx:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                cur.execute("SET LOCAL max_parallel_workers_per_gather = 0")
            if query.enable_vector and query_vec_lit is None:
                t_pg_cache = time.perf_counter()
                pg_lit = self._query_cache.lookup_pg_cache_on_cursor(cur, parsed.normalized_query)
                embed_ms += (time.perf_counter() - t_pg_cache) * 1000.0
                if pg_lit is not None:
                    query_vec_lit = pg_lit
                    cache_layer = "pg_cache"
                    t_sql_start = time.perf_counter()
                    _execute_stage2(cur, query_vec_lit)
                else:
                    needs_compute = True
            else:
                _execute_stage2(cur, query_vec_lit)

        if needs_compute:
            if in_outer_tx:
                raise RetrievalError(
                    "Cannot invoke EmbeddingProvider inside an active database transaction; "
                    "call warm_query_embedding() before opening the transaction or set "
                    "enable_vector=False."
                )
            # Cold L2 miss on idle connection: compute vector strictly OUTSIDE retrieval txn
            t_comp = time.perf_counter()
            query_vec_lit = self._query_cache.compute_and_store(
                conn,
                parsed.normalized_query,
                company_id=query.company_id,
                allow_pg_write=self._allow_cache_write,
            )
            embed_ms += (time.perf_counter() - t_comp) * 1000.0
            cache_layer = "computed"
            t_sql_start = time.perf_counter()
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                _execute_stage2(cur, query_vec_lit)

        t_fuse_start = time.perf_counter()
        db_fetch_ms = (t_fuse_start - t_sql_start) * 1000.0
        ranked = self._fuse_and_deduplicate(
            parsed=parsed,
            candidates=candidates,
            vec_scores=vec_scores,
        )
        t_fuse_end = time.perf_counter()
        python_fuse_ms = (t_fuse_end - t_fuse_start) * 1000.0
        sql_ms = (t_fuse_end - t_sql_start) * 1000.0

        # ---- Stage 3: Optional Cross-Encoder reranking on concise Top-30 ----
        t_rerank_start = time.perf_counter()
        if query.enable_rerank and self._rerank_client.enabled and ranked:
            rerank_pool = ranked[: self._config.rerank_top_n]
            tail = ranked[self._config.rerank_top_n :]
            docs = [f"{item.row.title_text}\n{item.row.chunk_text}" for item in rerank_pool]
            rerank_scores = self._rerank_client.rerank(
                query.query_text,
                docs,
                top_k=len(rerank_pool),
                company_id=query.company_id,
            )
            score_by_idx = {rs.index: rs.score for rs in rerank_scores}
            reranked_pool = [
                _FusedCandidate(
                    row=item.row,
                    bm25_score=item.bm25_score,
                    vec_score=item.vec_score,
                    fused_score=item.fused_score,
                    rerank_score=score_by_idx.get(idx, 0.0),
                )
                for idx, item in enumerate(rerank_pool)
            ]
            reranked_pool.sort(
                key=lambda item: (
                    -(item.rerank_score if item.rerank_score is not None else 0.0),
                    -item.fused_score,
                    item.row.chunk_id,
                )
            )
            ranked = reranked_pool + tail
        rerank_ms = (time.perf_counter() - t_rerank_start) * 1000.0

        # ---- Stage 4: Lazy rendering ONLY on the final Top-K page ----
        t_render_start = time.perf_counter()
        truncated = len(ranked) > query.limit or recall_truncated
        page = ranked[: query.limit]
        hits = tuple(
            SearchHit(
                chunk_id=item.row.chunk_id,
                entity_id=item.row.entity_id,
                version=item.row.version,
                entity_type=item.row.entity_type,
                parent_entity_id=(
                    item.row.parent_entity_id
                    if (
                        item.row.parent_entity_id is not None
                        and item.row.parent_entity_id in authorized_parents
                    )
                    else None
                ),
                parent_title=(
                    authorized_parents[item.row.parent_entity_id]
                    if (
                        item.row.parent_entity_id is not None
                        and item.row.parent_entity_id in authorized_parents
                    )
                    else ""
                ),
                owner_actor_id=item.row.owner_actor_id,
                commit_seq=item.row.commit_seq,
                available_at=item.row.available_at,
                title=item.row.title_text,
                summary_snippet=build_focused_snippet(
                    item.row.chunk_text,
                    parsed,
                    max_chars=self._config.snippet_max_chars,
                ),
                at=CharSpan(char_start=item.row.char_start, char_end=item.row.char_end),
                bm25_score=item.bm25_score,
                vec_score=item.vec_score,
                fused_score=item.fused_score,
                rerank_score=item.rerank_score,
            )
            for item in page
        )
        render_ms = (time.perf_counter() - t_render_start) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        return RetrievalResult(
            company_id=query.company_id,
            principal_id=query.principal_id,
            snapshot_seq=query.snapshot_seq,
            as_of=query.as_of,
            query_text=query.query_text,
            hits=hits,
            bm25_seq=bm25_seq,
            embed_seq=embed_seq,
            truncated=truncated,
            timings=SearchTimings(
                embed_ms=embed_ms,
                sql_ms=sql_ms,
                rerank_ms=rerank_ms,
                render_ms=render_ms,
                total_ms=total_ms,
                query_cache_layer=cache_layer,
                db_fetch_ms=db_fetch_ms,
                python_fuse_ms=python_fuse_ms,
            ),
        )
