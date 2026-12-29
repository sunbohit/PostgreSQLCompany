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
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg import sql as pg_sql

from pgcompany.contracts.kernel import UnsupportedBranchError
from pgcompany.contracts.observation import AuthorizationUnavailableError
from pgcompany.contracts.retrieval import (
    CharSpan,
    EmbeddingProvider,
    QueryCacheLayer,
    RerankProvider,
    RetrievalQuery,
    RetrievalResult,
    SearchFilters,
    SearchHit,
    SearchTimings,
)
from pgcompany.retrieval._query_compiler import (
    ParsedSearchQuery,
    build_focused_snippet,
    build_paradedb_query_sql,
    matches_exact_phrases,
    parse_search_query,
    score_visible_candidates_bm25,
)
from pgcompany.retrieval.port import RetrievalConfig
from pgcompany.retrieval.rerank_client import (
    DeterministicHashEmbeddingProvider,
    QueryEmbeddingCache,
    RerankClient,
)
from pgcompany.store import readonly

_CHUNK_SELECT_COLS = """
       c.chunk_id,
       c.entity_id,
       c.version,
       c.entity_type,
       c.parent_entity_id,
       c.parent_title,
       c.owner_actor_id,
       c.commit_seq,
       c.available_at,
       c.char_start,
       c.char_end,
       c.title_text,
       c.chunk_text
"""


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


def _build_filter_sql(filters: SearchFilters) -> tuple[str, list[object]]:
    clauses: list[str] = []
    params: list[object] = []
    if filters.entity_types is not None:
        clauses.append("c.entity_type = ANY(%s::text[])")
        params.append(list(filters.entity_types))
    if filters.parent_entity_id is not None:
        clauses.append("c.parent_entity_id = %s")
        params.append(filters.parent_entity_id)
    if filters.owner_actor_id is not None:
        clauses.append("c.owner_actor_id = %s")
        params.append(filters.owner_actor_id)
    if filters.available_after is not None:
        clauses.append("c.available_at >= %s")
        params.append(filters.available_after)
    if filters.available_before is not None:
        clauses.append("c.available_at <= %s")
        params.append(filters.available_before)
    if not clauses:
        return "", params
    return " AND " + " AND ".join(clauses), params


def _resolve_tokens_fail_closed(
    cur: psycopg.Cursor[Any],
    *,
    world_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    is_live_frontier: bool,
) -> tuple[int, ...]:
    try:
        if is_live_frontier:
            return readonly.fetch_live_principal_tokens(
                cur, world_id=world_id, principal_id=principal_id
            )
        return readonly.fetch_historical_principal_tokens(
            cur,
            world_id=world_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
        )
    except Exception as exc:
        raise AuthorizationUnavailableError(
            audit_reason=f"Retrieval ACL token lookup failed for {principal_id!r}: {exc}"
        ) from exc


def _fetch_clamped_watermarks(
    cur: psycopg.Cursor[Any],
    *,
    world_id: UUID,
    snapshot_seq: int,
) -> tuple[int, int]:
    """Return ``(bm25_seq, embed_seq)`` clamped to ``snapshot_seq`` (zero future side-channel)."""
    cur.execute(
        """
        SELECT bm25_seq, embed_seq
          FROM world_index_watermarks
         WHERE world_id = %s
        """,
        (world_id,),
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

    def _run_live_frontier_recall(
        self,
        cur: psycopg.Cursor[Any],
        *,
        query: RetrievalQuery,
        parsed: ParsedSearchQuery,
        tokens: Sequence[int],
        query_vec_lit: str | None,
        filter_sql: str,
        filter_params: Sequence[object],
    ) -> tuple[dict[int, _RawCandidate], set[int], dict[int, float], bool]:
        """Live frontier path: ``idx_chunks_bm25`` + Partial ``idx_chunks_live_hnsw``."""
        candidates: dict[int, _RawCandidate] = {}
        bm25_ids: set[int] = set()
        vec_scores: dict[int, float] = {}

        pdb_sql, pdb_params = build_paradedb_query_sql(parsed)
        vec_expr = (
            "CASE WHEN c.embedding IS NOT NULL "
            "THEN GREATEST(1.0 - (c.embedding <=> %s::halfvec), 0.0) ELSE 0.0 END"
            if query_vec_lit is not None
            else "0.0::double precision"
        )
        bm25_sql = pg_sql.SQL(
            """
            SELECT {cols},
                   paradedb.score(c.chunk_id) AS raw_bm25,
                   {vec_expr} AS raw_vec
              FROM search_chunks c
             WHERE c.world_id = %s
               AND c.chunk_id @@@ {pdb_sql}
               AND c.superseded_seq IS NULL
               AND c.available_at <= %s
               AND c.acl_tokens && %s::int4[]
               {filter_sql}
             ORDER BY raw_bm25 DESC, c.chunk_id ASC
             LIMIT %s
            """
        ).format(
            cols=pg_sql.SQL(_CHUNK_SELECT_COLS),
            vec_expr=pg_sql.SQL(vec_expr),
            pdb_sql=pg_sql.SQL(pdb_sql),
            filter_sql=pg_sql.SQL(filter_sql),
        )
        bm25_params: list[object] = []
        if query_vec_lit is not None:
            bm25_params.append(query_vec_lit)
        bm25_params.append(query.world_id)
        bm25_params.extend(pdb_params)
        bm25_params.extend((query.as_of, list(tokens)))
        bm25_params.extend(filter_params)
        bm25_params.append(self._config.bm25_live_limit)

        cur.execute(bm25_sql, tuple(bm25_params))
        bm25_rows = cur.fetchall()
        bm25_hit_limit = len(bm25_rows) >= self._config.bm25_live_limit
        for r in bm25_rows:
            cand = _row_to_candidate(r)
            candidates[cand.chunk_id] = cand
            bm25_ids.add(cand.chunk_id)
            raw_v = float(r[14])
            if raw_v >= self._config.min_vec_score:
                vec_scores[cand.chunk_id] = raw_v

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
            vec_sql = pg_sql.SQL(
                """
                SELECT {cols},
                       1.0 - (c.embedding <=> %s::halfvec) AS raw_vec
                  FROM search_chunks c
                 WHERE c.world_id = %s
                   AND c.embedding IS NOT NULL
                   AND c.superseded_seq IS NULL
                   AND c.available_at <= %s
                   AND c.acl_tokens && %s::int4[]
                   {filter_sql}
                 ORDER BY c.embedding <=> %s::halfvec ASC, c.chunk_id ASC
                 LIMIT %s
                """
            ).format(
                cols=pg_sql.SQL(_CHUNK_SELECT_COLS),
                filter_sql=pg_sql.SQL(filter_sql),
            )
            vec_params: list[object] = [
                query_vec_lit,
                query.world_id,
                query.as_of,
                list(tokens),
                *filter_params,
                query_vec_lit,
                self._config.vec_live_limit,
            ]
            cur.execute(vec_sql, tuple(vec_params))
            for r in cur.fetchall():
                raw_v = float(r[13])
                if raw_v < self._config.min_vec_score:
                    continue
                cand = _row_to_candidate(r)
                if not matches_exact_phrases(cand.title_text, cand.chunk_text, parsed):
                    continue
                candidates.setdefault(cand.chunk_id, cand)
                vec_scores[cand.chunk_id] = max(vec_scores.get(cand.chunk_id, 0.0), raw_v)

        return candidates, bm25_ids, vec_scores, bm25_hit_limit

    def _run_historical_slice_recall(
        self,
        cur: psycopg.Cursor[Any],
        *,
        query: RetrievalQuery,
        parsed: ParsedSearchQuery,
        tokens: Sequence[int],
        query_vec_lit: str | None,
        filter_sql: str,
        filter_params: Sequence[object],
    ) -> tuple[dict[int, _RawCandidate], set[int], dict[int, float], bool]:
        """Historical slice path: full bitemporal BM25 Top-200 + exact ``halfvec`` cosine."""
        candidates: dict[int, _RawCandidate] = {}
        bm25_ids: set[int] = set()
        vec_scores: dict[int, float] = {}

        bitemp_where = """
               c.world_id = %s
               AND c.commit_seq <= %s
               AND c.available_at <= %s
               AND (
                   c.superseded_seq IS NULL
                   OR c.superseded_seq > %s
                   OR c.superseded_available_at > %s
               )
               AND c.acl_tokens && %s::int4[]
        """
        pdb_sql, pdb_params = build_paradedb_query_sql(parsed)
        vec_expr = (
            "CASE WHEN c.embedding IS NOT NULL "
            "THEN GREATEST(1.0 - (c.embedding <=> %s::halfvec), 0.0) ELSE 0.0 END"
            if query_vec_lit is not None
            else "0.0::double precision"
        )
        bm25_sql = pg_sql.SQL(
            """
            SELECT {cols},
                   paradedb.score(c.chunk_id) AS raw_bm25,
                   {vec_expr} AS raw_vec
              FROM search_chunks c
             WHERE {bitemp_where}
               AND c.chunk_id @@@ {pdb_sql}
               {filter_sql}
             ORDER BY raw_bm25 DESC, c.chunk_id ASC
             LIMIT %s
            """
        ).format(
            cols=pg_sql.SQL(_CHUNK_SELECT_COLS),
            vec_expr=pg_sql.SQL(vec_expr),
            bitemp_where=pg_sql.SQL(bitemp_where),
            pdb_sql=pg_sql.SQL(pdb_sql),
            filter_sql=pg_sql.SQL(filter_sql),
        )
        bm25_params: list[object] = []
        if query_vec_lit is not None:
            bm25_params.append(query_vec_lit)
        bm25_params.extend(
            (
                query.world_id,
                query.snapshot_seq,
                query.as_of,
                query.snapshot_seq,
                query.as_of,
                list(tokens),
            )
        )
        bm25_params.extend(pdb_params)
        bm25_params.extend(filter_params)
        bm25_params.append(self._config.bm25_historical_limit)

        cur.execute(bm25_sql, tuple(bm25_params))
        bm25_rows = cur.fetchall()
        bm25_hit_limit = len(bm25_rows) >= self._config.bm25_historical_limit
        for r in bm25_rows:
            cand = _row_to_candidate(r)
            candidates[cand.chunk_id] = cand
            bm25_ids.add(cand.chunk_id)
            raw_v = float(r[14])
            if raw_v >= self._config.min_vec_score:
                vec_scores[cand.chunk_id] = raw_v

        # Compact-memory adaptive semantic recall on historical slices: run exact bitemporal
        # halfvec cosine recall when the world slice is within exact-scan budget; for giant
        # worlds, rely on BM25 Top-200 exact halfvec rescoring above (zero seq-scan blowup).
        if query_vec_lit is not None and self._config.historical_exact_vec_max_rows > 0:
            cur.execute(
                """
                SELECT count(*)
                  FROM (
                      SELECT 1
                        FROM search_chunks
                       WHERE world_id = %s
                         AND commit_seq <= %s
                         AND available_at <= %s
                       LIMIT %s
                  ) probe
                """,
                (
                    query.world_id,
                    query.snapshot_seq,
                    query.as_of,
                    self._config.historical_exact_vec_max_rows + 1,
                ),
            )
            cnt_row = cur.fetchone()
            slice_count = int(cnt_row[0]) if cnt_row is not None else 0
            if slice_count <= self._config.historical_exact_vec_max_rows:
                vec_sql = pg_sql.SQL(
                    """
                    SELECT {cols},
                           1.0 - (c.embedding <=> %s::halfvec) AS raw_vec
                      FROM search_chunks c
                     WHERE {bitemp_where}
                       AND c.embedding IS NOT NULL
                       {filter_sql}
                     ORDER BY c.embedding <=> %s::halfvec ASC, c.chunk_id ASC
                     LIMIT %s
                    """
                ).format(
                    cols=pg_sql.SQL(_CHUNK_SELECT_COLS),
                    bitemp_where=pg_sql.SQL(bitemp_where),
                    filter_sql=pg_sql.SQL(filter_sql),
                )
                vec_params: list[object] = [
                    query_vec_lit,
                    query.world_id,
                    query.snapshot_seq,
                    query.as_of,
                    query.snapshot_seq,
                    query.as_of,
                    list(tokens),
                    *filter_params,
                    query_vec_lit,
                    self._config.vec_historical_limit,
                ]
                cur.execute(vec_sql, tuple(vec_params))
                for r in cur.fetchall():
                    raw_v = float(r[13])
                    if raw_v < self._config.min_vec_score:
                        continue
                    cand = _row_to_candidate(r)
                    if not matches_exact_phrases(cand.title_text, cand.chunk_text, parsed):
                        continue
                    candidates.setdefault(cand.chunk_id, cand)
                    vec_scores[cand.chunk_id] = max(vec_scores.get(cand.chunk_id, 0.0), raw_v)

        return candidates, bm25_ids, vec_scores, bm25_hit_limit

    def _fuse_and_deduplicate(
        self,
        *,
        parsed: ParsedSearchQuery,
        candidates: dict[int, _RawCandidate],
        bm25_ids: set[int],
        vec_scores: dict[int, float],
    ) -> list[_FusedCandidate]:
        if not candidates:
            return []

        # Zero-side-channel BM25 scoring solely over authorized visible BM25 candidates
        bm25_input = [
            (cid, candidates[cid].title_text, candidates[cid].chunk_text)
            for cid in sorted(bm25_ids)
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
        if query.branch is not None and query.branch.is_isolated:
            raise UnsupportedBranchError(
                f"Isolated BranchScope ({query.branch.branch_id!r}) overlay retrieval "
                "is reserved for TC-P1 and not yet enabled."
            )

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

        filter_sql, filter_params = _build_filter_sql(query.filters)
        bm25_seq = 0
        embed_seq = 0
        candidates: dict[int, _RawCandidate] = {}
        bm25_ids: set[int] = set()
        vec_scores: dict[int, float] = {}
        bm25_hit_limit = False

        in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS

        def _execute_stage2(cur: psycopg.Cursor[Any], vec_lit: str | None) -> None:
            nonlocal bm25_seq, embed_seq, candidates, bm25_ids, vec_scores, bm25_hit_limit
            frontier = readonly.fetch_world_frontier_state(
                cur,
                world_id=query.world_id,
                as_of=query.as_of,
            )
            if frontier is None:
                return
            current_commit_seq, has_future_transition = frontier
            is_live_frontier = (
                query.snapshot_seq == current_commit_seq and not has_future_transition
            )
            bm25_seq, embed_seq = _fetch_clamped_watermarks(
                cur,
                world_id=query.world_id,
                snapshot_seq=query.snapshot_seq,
            )
            tokens = _resolve_tokens_fail_closed(
                cur,
                world_id=query.world_id,
                principal_id=query.principal_id,
                snapshot_seq=query.snapshot_seq,
                as_of=query.as_of,
                is_live_frontier=is_live_frontier,
            )
            if not tokens:
                return
            if is_live_frontier:
                candidates, bm25_ids, vec_scores, bm25_hit_limit = self._run_live_frontier_recall(
                    cur,
                    query=query,
                    parsed=parsed,
                    tokens=tokens,
                    query_vec_lit=vec_lit,
                    filter_sql=filter_sql,
                    filter_params=filter_params,
                )
            else:
                candidates, bm25_ids, vec_scores, bm25_hit_limit = (
                    self._run_historical_slice_recall(
                        cur,
                        query=query,
                        parsed=parsed,
                        tokens=tokens,
                        query_vec_lit=vec_lit,
                        filter_sql=filter_sql,
                        filter_params=filter_params,
                    )
                )

        needs_compute = False
        t_sql_start = time.perf_counter()
        with conn.transaction(), conn.cursor() as cur:
            if not in_outer_tx:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
            if query.enable_vector and query_vec_lit is None:
                t_pg_cache = time.perf_counter()
                pg_lit = self._query_cache.lookup_pg_cache_on_cursor(cur, parsed.normalized_query)
                pg_cache_ms = (time.perf_counter() - t_pg_cache) * 1000.0
                embed_ms += pg_cache_ms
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
            # Cold L2 miss: compute vector strictly OUTSIDE retrieval txn, then run Stage 2
            t_comp = time.perf_counter()
            query_vec_lit = self._query_cache.compute_and_store(
                conn,
                parsed.normalized_query,
                world_id=query.world_id,
                allow_pg_write=self._allow_cache_write,
            )
            embed_ms += (time.perf_counter() - t_comp) * 1000.0
            cache_layer = "computed"
            t_sql_start = time.perf_counter()
            with conn.transaction(), conn.cursor() as cur:
                if not in_outer_tx:
                    cur.execute("SET LOCAL TRANSACTION READ ONLY")
                _execute_stage2(cur, query_vec_lit)

        ranked = self._fuse_and_deduplicate(
            parsed=parsed,
            candidates=candidates,
            bm25_ids=bm25_ids,
            vec_scores=vec_scores,
        )
        sql_ms = (time.perf_counter() - t_sql_start) * 1000.0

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
                world_id=query.world_id,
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
        truncated = len(ranked) > query.limit or bm25_hit_limit
        page = ranked[: query.limit]
        hits = tuple(
            SearchHit(
                chunk_id=item.row.chunk_id,
                entity_id=item.row.entity_id,
                version=item.row.version,
                entity_type=item.row.entity_type,
                parent_entity_id=item.row.parent_entity_id,
                parent_title=item.row.parent_title,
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
            world_id=query.world_id,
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
            ),
        )
