"""Parameterized SQL builders for PostgreSQL hybrid retrieval (single source of truth) (TC-19).

Centralizing all hot-path BM25, Partial HNSW Iterative Scan, historical bitemporal, and
pending-embed SQL statements guarantees that production execution and ``EXPLAIN (ANALYZE)``
plan-verification tests always evaluate the exact same SQL.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from psycopg import sql as pg_sql

from pgcompany.contracts.retrieval import SearchFilters
from pgcompany.retrieval._query_compiler import ParsedSearchQuery, build_paradedb_query_sql

CHUNK_SELECT_COLS = """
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

BITEMPORAL_WHERE_SQL = """
       c.company_id = %s
       AND c.commit_seq <= %s
       AND c.available_at <= %s
       AND (
           c.superseded_seq IS NULL
           OR c.superseded_seq > %s
           OR c.superseded_available_at > %s
       )
       AND c.acl_tokens && %s::int4[]
"""

PENDING_EMBED_MIN_SEQ_SQL = """
SELECT MIN(commit_seq)
  FROM search_chunks
 WHERE company_id = %s
   AND embedding IS NULL
"""

HISTORICAL_SLICE_COUNT_PROBE_SQL = """
SELECT count(*)
  FROM (
      SELECT 1
        FROM search_chunks c
       WHERE c.company_id = %s
         AND c.commit_seq <= %s
         AND c.available_at <= %s
         AND (
             c.superseded_seq IS NULL
             OR c.superseded_seq > %s
             OR c.superseded_available_at > %s
         )
         AND c.embedding IS NOT NULL
         AND c.acl_tokens && %s::int4[]
       LIMIT %s
  ) probe
"""


def build_filter_sql(filters: SearchFilters) -> tuple[str, list[object]]:
    """Build parameterized ``AND ...`` structured predicates for ``SearchFilters``."""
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


def build_live_bm25_query(
    *,
    company_id: UUID,
    parsed: ParsedSearchQuery,
    as_of: datetime,
    tokens: Sequence[int],
    query_vec_lit: str | None,
    filters: SearchFilters,
    limit: int,
) -> tuple[pg_sql.Composed, tuple[object, ...]]:
    """Live frontier ParadeDB BM25 query targeting ``idx_chunks_bm25``."""
    pdb_sql, pdb_params = build_paradedb_query_sql(parsed)
    filter_sql, filter_params = build_filter_sql(filters)
    vec_expr = (
        "CASE WHEN c.embedding IS NOT NULL "
        "THEN GREATEST(1.0 - (c.embedding <=> %s::halfvec), 0.0) ELSE 0.0 END"
        if query_vec_lit is not None
        else "0.0::double precision"
    )
    stmt = pg_sql.SQL(
        """
        SELECT {cols},
               paradedb.score(c.chunk_id) AS raw_bm25,
               {vec_expr} AS raw_vec
          FROM search_chunks c
         WHERE c.company_id = %s
           AND c.chunk_id @@@ {pdb_sql}
           AND c.superseded_seq IS NULL
           AND c.available_at <= %s
           AND c.acl_tokens && %s::int4[]
           {filter_sql}
         ORDER BY raw_bm25 DESC, c.chunk_id ASC
         LIMIT %s
        """
    ).format(
        cols=pg_sql.SQL(CHUNK_SELECT_COLS),
        vec_expr=pg_sql.SQL(vec_expr),
        pdb_sql=pg_sql.SQL(pdb_sql),
        filter_sql=pg_sql.SQL(filter_sql),
    )
    params: list[object] = []
    if query_vec_lit is not None:
        params.append(query_vec_lit)
    params.append(company_id)
    params.extend(pdb_params)
    params.extend((as_of, list(tokens)))
    params.extend(filter_params)
    params.append(limit)
    return stmt, tuple(params)


def build_live_vec_query(
    *,
    company_id: UUID,
    as_of: datetime,
    tokens: Sequence[int],
    query_vec_lit: str,
    filters: SearchFilters,
    limit: int,
) -> tuple[pg_sql.Composed, tuple[object, ...]]:
    """Live frontier ``pgvector`` Partial HNSW Iterative Scan query (``idx_chunks_live_hnsw``).

    IMPORTANT: ``ORDER BY`` intentionally contains ONLY ``c.embedding <=> %s::halfvec ASC``
    (no secondary ``chunk_id`` tie-breaker in SQL) so PostgreSQL selects a pure HNSW Index Scan
    without degrading to Seq Scan or Incremental Sort; deterministic ``chunk_id ASC``
    tie-breaking is guaranteed in ``_fuse_and_deduplicate``.
    """
    filter_sql, filter_params = build_filter_sql(filters)
    stmt = pg_sql.SQL(
        """
        SELECT {cols},
               1.0 - (c.embedding <=> %s::halfvec) AS raw_vec
          FROM search_chunks c
         WHERE c.company_id = %s
           AND c.embedding IS NOT NULL
           AND c.superseded_seq IS NULL
           AND c.available_at <= %s
           AND c.acl_tokens && %s::int4[]
           {filter_sql}
         ORDER BY c.embedding <=> %s::halfvec ASC
         LIMIT %s
        """
    ).format(
        cols=pg_sql.SQL(CHUNK_SELECT_COLS),
        filter_sql=pg_sql.SQL(filter_sql),
    )
    params: list[object] = [
        query_vec_lit,
        company_id,
        as_of,
        list(tokens),
        *filter_params,
        query_vec_lit,
        limit,
    ]
    return stmt, tuple(params)


def build_historical_bm25_query(
    *,
    company_id: UUID,
    snapshot_seq: int,
    parsed: ParsedSearchQuery,
    as_of: datetime,
    tokens: Sequence[int],
    query_vec_lit: str | None,
    filters: SearchFilters,
    limit: int,
) -> tuple[pg_sql.Composed, tuple[object, ...]]:
    """Historical slice bitemporal ParadeDB BM25 query with exact ``halfvec`` rescoring."""
    pdb_sql, pdb_params = build_paradedb_query_sql(parsed)
    filter_sql, filter_params = build_filter_sql(filters)
    vec_expr = (
        "CASE WHEN c.embedding IS NOT NULL "
        "THEN GREATEST(1.0 - (c.embedding <=> %s::halfvec), 0.0) ELSE 0.0 END"
        if query_vec_lit is not None
        else "0.0::double precision"
    )
    stmt = pg_sql.SQL(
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
        cols=pg_sql.SQL(CHUNK_SELECT_COLS),
        vec_expr=pg_sql.SQL(vec_expr),
        bitemp_where=pg_sql.SQL(BITEMPORAL_WHERE_SQL),
        pdb_sql=pg_sql.SQL(pdb_sql),
        filter_sql=pg_sql.SQL(filter_sql),
    )
    params: list[object] = []
    if query_vec_lit is not None:
        params.append(query_vec_lit)
    params.extend((company_id, snapshot_seq, as_of, snapshot_seq, as_of, list(tokens)))
    params.extend(pdb_params)
    params.extend(filter_params)
    params.append(limit)
    return stmt, tuple(params)


def build_historical_vec_query(
    *,
    company_id: UUID,
    snapshot_seq: int,
    as_of: datetime,
    tokens: Sequence[int],
    query_vec_lit: str,
    filters: SearchFilters,
    limit: int,
) -> tuple[pg_sql.Composed, tuple[object, ...]]:
    """Historical slice exact bitemporal ``halfvec`` cosine scan (bounded by slice row cap)."""
    filter_sql, filter_params = build_filter_sql(filters)
    stmt = pg_sql.SQL(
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
        cols=pg_sql.SQL(CHUNK_SELECT_COLS),
        bitemp_where=pg_sql.SQL(BITEMPORAL_WHERE_SQL),
        filter_sql=pg_sql.SQL(filter_sql),
    )
    params: list[object] = [
        query_vec_lit,
        company_id,
        snapshot_seq,
        as_of,
        snapshot_seq,
        as_of,
        list(tokens),
        *filter_params,
        query_vec_lit,
        limit,
    ]
    return stmt, tuple(params)
