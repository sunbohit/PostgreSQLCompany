"""Asynchronous micro-batch embedding worker with zero-lock inference & honest watermarks (TC-19).

Design invariants:
1. Write path stays 100% free of synchronous model inference: ``commit_command()`` writes BM25
   ``search_chunks`` with ``embedding=NULL`` + ``outbox(topic='search_embed')``.
2. ``EmbedWorker`` executes strictly in three short phases:
   - Phase A (short txn, < 2 ms): claim pending ``outbox`` rows via ``SKIP LOCKED`` lease
     (bump ``available_after`` & ``attempts``) and read up to ``batch_size`` (64–128) chunks.
   - Phase B (ZERO DB txn): call ``EmbeddingProvider.embed_batch()`` and validate 384-d vectors.
   - Phase C (short txn, < 5 ms): bulk-update ``search_chunks.embedding``, mark fully-embedded
     outbox rows ``done``, and honestly advance ``company_index_watermarks.embed_seq`` so that
     ``embed_seq`` NEVER overtakes any still-NULL ``commit_seq``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.retrieval import (
    EMBEDDING_DIMENSIONS,
    EmbeddingDimensionError,
    EmbeddingProvider,
    format_halfvec_literal,
    validate_embedding_vector,
)
from pgcompany.retrieval._pg_sql import PENDING_EMBED_MIN_SEQ_SQL

DEFAULT_EMBED_BATCH_SIZE: int = 64
_LEASE_SECONDS: int = 30
_MAX_OUTBOX_ATTEMPTS: int = 5


@dataclass(frozen=True)
class EmbedBatchReport:
    """Summary of one ``EmbedWorker.run_once`` / ``backfill_company_embeddings`` pass."""

    batches_processed: int
    chunks_embedded: int
    outbox_rows_completed: int
    outbox_rows_failed: int
    companies_updated: tuple[UUID, ...]


@dataclass(frozen=True)
class _ClaimedOutbox:
    created_at: datetime
    outbox_id: int
    company_id: UUID
    commit_seq: int
    entity_id: str
    version: int
    attempts: int


@dataclass(frozen=True)
class _PendingChunk:
    company_id: UUID
    chunk_id: int
    entity_id: str
    version: int
    title_text: str
    chunk_text: str


def _compose_embed_text(title_text: str, chunk_text: str) -> str:
    if title_text:
        return f"{title_text}\n{chunk_text}"
    return chunk_text


def _refresh_company_embed_watermarks(
    cur: psycopg.Cursor[Any],
    company_ids: Sequence[UUID],
) -> None:
    """Honestly advance ``company_index_watermarks.embed_seq`` without overtaking NULL chunks.

    Reads ``observed_bm25`` BEFORE probing ``MIN(commit_seq) WHERE embedding IS NULL`` and
    updates ``embed_seq`` using the fixed ``observed_bm25`` upper bound. Under PostgreSQL
    ``READ COMMITTED``, even if a concurrent ``commit_command()`` commits ``N+1`` (bumping
    ``bm25_seq`` and inserting NULL chunks) between statements, ``target_seq <= observed_bm25``
    guarantees ``embed_seq`` NEVER falsely claims an unembedded future commit.
    """
    for wid in sorted(set(company_ids), key=str):
        cur.execute(
            """
            INSERT INTO company_index_watermarks (company_id, bm25_seq, embed_seq, updated_at)
            SELECT %s, COALESCE(MAX(commit_seq), 0), 0, now()
              FROM search_chunks
             WHERE company_id = %s
            ON CONFLICT (company_id) DO NOTHING
            """,
            (wid, wid),
        )
        cur.execute(
            "SELECT bm25_seq FROM company_index_watermarks WHERE company_id = %s",
            (wid,),
        )
        bm25_row = cur.fetchone()
        observed_bm25 = int(bm25_row[0]) if bm25_row is not None else 0

        # Uses idx_chunks_pending_embed (WHERE embedding IS NULL) -> O(log N) Index Only Scan
        cur.execute(PENDING_EMBED_MIN_SEQ_SQL, (wid,))
        min_row = cur.fetchone()
        min_null_seq: int | None = (
            int(min_row[0]) if (min_row is not None and min_row[0] is not None) else None
        )

        target_seq = (
            observed_bm25 if min_null_seq is None else min(observed_bm25, max(0, min_null_seq - 1))
        )
        cur.execute(
            """
            UPDATE company_index_watermarks
               SET embed_seq = GREATEST(embed_seq, %s),
                   updated_at = now()
             WHERE company_id = %s
            """,
            (target_seq, wid),
        )


class EmbedWorker:
    """Asynchronous micro-batch embedding worker consuming ``outbox(topic='search_embed')``."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        *,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        lease_seconds: int = _LEASE_SECONDS,
        max_attempts: int = _MAX_OUTBOX_ATTEMPTS,
    ) -> None:
        if provider.dimensions != EMBEDDING_DIMENSIONS:
            raise EmbeddingDimensionError(
                f"EmbedWorker requires {EMBEDDING_DIMENSIONS}-d EmbeddingProvider, "
                f"got {provider.dimensions}"
            )
        if type(batch_size) is not int or not (1 <= batch_size <= 256):
            raise ValueError(f"batch_size must be in [1, 256], got {batch_size!r}")
        if type(lease_seconds) is not int or lease_seconds < 1:
            raise ValueError(f"lease_seconds must be >= 1, got {lease_seconds!r}")
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts!r}")
        self._provider = provider
        self._batch_size = batch_size
        self._lease_seconds = lease_seconds
        self._max_attempts = max_attempts

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def _claim_outbox_and_chunks(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID | None,
    ) -> tuple[list[_ClaimedOutbox], list[_PendingChunk]]:
        """Phase A (short txn): lease pending outbox rows & collect up to ``batch_size`` chunks."""
        claimed: list[_ClaimedOutbox] = []
        chunks: list[_PendingChunk] = []

        with conn.transaction(), conn.cursor() as cur:
            if company_id is not None:
                cur.execute(
                    """
                    SELECT created_at, outbox_id, company_id, commit_seq, payload_json, attempts
                      FROM outbox
                     WHERE topic = 'search_embed'
                       AND status = 'pending'
                       AND available_after <= now()
                       AND company_id = %s
                     ORDER BY available_after ASC, outbox_id ASC
                     LIMIT %s
                       FOR UPDATE SKIP LOCKED
                    """,
                    (company_id, self._batch_size),
                )
            else:
                cur.execute(
                    """
                    SELECT created_at, outbox_id, company_id, commit_seq, payload_json, attempts
                      FROM outbox
                     WHERE topic = 'search_embed'
                       AND status = 'pending'
                       AND available_after <= now()
                     ORDER BY available_after ASC, outbox_id ASC
                     LIMIT %s
                       FOR UPDATE SKIP LOCKED
                    """,
                    (self._batch_size,),
                )
            rows = cur.fetchall()
            if not rows:
                return [], []

            for r in rows:
                payload = r[4] if isinstance(r[4], dict) else {}
                entity_id = str(payload.get("entity_id", ""))
                version = int(payload.get("version", 0))
                item = _ClaimedOutbox(
                    created_at=r[0],
                    outbox_id=int(r[1]),
                    company_id=r[2],
                    commit_seq=int(r[3]),
                    entity_id=entity_id,
                    version=version,
                    attempts=int(r[5]) + 1,
                )

                remaining = self._batch_size - len(chunks)
                if remaining <= 0 and claimed:
                    break

                # Lease this outbox row so concurrent workers skip it during Phase B inference
                cur.execute(
                    """
                    UPDATE outbox
                       SET attempts = attempts + 1,
                           available_after = now() + make_interval(secs => %s)
                     WHERE created_at = %s AND outbox_id = %s
                    """,
                    (self._lease_seconds, item.created_at, item.outbox_id),
                )
                claimed.append(item)

                if entity_id and version > 0:
                    cur.execute(
                        """
                        SELECT chunk_id, title_text, chunk_text
                          FROM search_chunks
                         WHERE company_id = %s
                           AND entity_id = %s
                           AND version = %s
                           AND embedding IS NULL
                         ORDER BY chunk_ordinal ASC
                         LIMIT %s
                        """,
                        (item.company_id, entity_id, version, max(1, remaining)),
                    )
                    for crow in cur.fetchall():
                        chunks.append(
                            _PendingChunk(
                                company_id=item.company_id,
                                chunk_id=int(crow[0]),
                                entity_id=entity_id,
                                version=version,
                                title_text=str(crow[1]),
                                chunk_text=str(crow[2]),
                            )
                        )
        return claimed, chunks

    def _record_outbox_failures(
        self,
        conn: psycopg.Connection[Any],
        claimed: Sequence[_ClaimedOutbox],
    ) -> int:
        with conn.transaction(), conn.cursor() as cur:
            for item in claimed:
                next_status = "dead" if item.attempts >= self._max_attempts else "pending"
                backoff = min(60, 2 ** min(item.attempts, 6))
                cur.execute(
                    """
                    UPDATE outbox
                       SET status = %s,
                           available_after = now() + make_interval(secs => %s)
                     WHERE created_at = %s AND outbox_id = %s
                    """,
                    (next_status, backoff, item.created_at, item.outbox_id),
                )
        return len(claimed)

    def run_once(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID | None = None,
        max_batches: int = 100,
    ) -> EmbedBatchReport:
        """Drain pending ``search_embed`` outbox work in micro-batches with zero-lock inference."""
        if type(max_batches) is not int or max_batches < 1:
            raise ValueError(f"max_batches must be >= 1, got {max_batches!r}")

        batches = 0
        total_chunks = 0
        total_done = 0
        total_failed = 0
        touched_companies: set[UUID] = set()

        for _ in range(max_batches):
            claimed, chunks = self._claim_outbox_and_chunks(conn, company_id=company_id)
            if not claimed:
                break

            # Phase B: Inference strictly OUTSIDE any database transaction
            literals: list[str] = []
            if chunks:
                texts = [_compose_embed_text(c.title_text, c.chunk_text) for c in chunks]
                try:
                    chunk_wids = {c.company_id for c in chunks}
                    embed_wid = (
                        company_id
                        if company_id is not None
                        else (next(iter(chunk_wids)) if len(chunk_wids) == 1 else None)
                    )
                    vectors = self._provider.embed_batch(texts, company_id=embed_wid)
                    if len(vectors) != len(chunks):
                        raise EmbeddingDimensionError(
                            f"EmbeddingProvider returned {len(vectors)} vectors "
                            f"for {len(chunks)} chunks"
                        )
                    literals = [
                        format_halfvec_literal(validate_embedding_vector(v)) for v in vectors
                    ]
                except Exception:
                    total_failed += self._record_outbox_failures(conn, claimed)
                    raise

            # Phase C: Short atomic write-back + honest watermark advancement
            with conn.transaction(), conn.cursor() as cur:
                if chunks:
                    cur.execute(
                        """
                        UPDATE search_chunks sc
                           SET embedding = v.emb::halfvec
                          FROM unnest(%s::uuid[], %s::bigint[], %s::text[])
                               AS v(wid, cid, emb)
                         WHERE sc.company_id = v.wid
                           AND sc.chunk_id = v.cid
                           AND sc.embedding IS NULL
                        """,
                        (
                            [c.company_id for c in chunks],
                            [c.chunk_id for c in chunks],
                            literals,
                        ),
                    )
                    total_chunks += len(chunks)

                embedded_by_item: dict[tuple[UUID, str, int], int] = {}
                for c in chunks:
                    key = (c.company_id, c.entity_id, c.version)
                    embedded_by_item[key] = embedded_by_item.get(key, 0) + 1

                for item in claimed:
                    touched_companies.add(item.company_id)

                check_keys = list(
                    dict.fromkeys(
                        (item.company_id, item.entity_id, item.version)
                        for item in claimed
                        if item.entity_id and item.version > 0
                    )
                )
                still_missing_keys: set[tuple[UUID, str, int]] = set()
                if check_keys:
                    cur.execute(
                        """
                        SELECT DISTINCT sc.company_id, sc.entity_id, sc.version
                          FROM unnest(%s::uuid[], %s::text[], %s::int4[])
                               AS k(company_id, entity_id, version)
                          JOIN search_chunks sc
                            ON sc.company_id = k.company_id
                           AND sc.entity_id = k.entity_id
                           AND sc.version = k.version
                         WHERE sc.embedding IS NULL
                        """,
                        (
                            [k[0] for k in check_keys],
                            [k[1] for k in check_keys],
                            [k[2] for k in check_keys],
                        ),
                    )
                    still_missing_keys = {(r[0], str(r[1]), int(r[2])) for r in cur.fetchall()}

                outbox_created_ats: list[datetime] = []
                outbox_ids: list[int] = []
                outbox_statuses: list[str] = []
                outbox_backoffs: list[int | None] = []
                outbox_refunds: list[bool] = []

                for item in claimed:
                    key = (item.company_id, item.entity_id, item.version)
                    outbox_created_ats.append(item.created_at)
                    outbox_ids.append(item.outbox_id)
                    if key in still_missing_keys:
                        made_progress = embedded_by_item.get(key, 0) > 0
                        if made_progress:
                            # Release lease immediately for the next micro-batch; refund the lease
                            # attempt increment whenever forward progress was made so long
                            # multi-batch documents never falsely exhaust max_attempts.
                            outbox_statuses.append("pending")
                            outbox_backoffs.append(0)
                            outbox_refunds.append(True)
                        else:
                            next_status = (
                                "dead" if item.attempts >= self._max_attempts else "pending"
                            )
                            backoff = min(60, 2 ** min(item.attempts, 6))
                            outbox_statuses.append(next_status)
                            outbox_backoffs.append(backoff)
                            outbox_refunds.append(False)
                            if next_status == "dead":
                                total_failed += 1
                    else:
                        outbox_statuses.append("done")
                        outbox_backoffs.append(None)
                        outbox_refunds.append(False)
                        total_done += 1

                if outbox_ids:
                    cur.execute(
                        """
                        UPDATE outbox ob
                           SET status = v.new_status,
                               available_after = CASE
                                   WHEN v.backoff_secs IS NULL THEN ob.available_after
                                   ELSE now() + make_interval(secs => v.backoff_secs)
                               END,
                               attempts = CASE
                                   WHEN v.refund_attempt THEN GREATEST(0, ob.attempts - 1)::int2
                                   ELSE ob.attempts
                               END
                          FROM unnest(
                                   %s::timestamptz[],
                                   %s::bigint[],
                                   %s::text[],
                                   %s::int4[],
                                   %s::boolean[]
                               ) AS v(
                                   created_at,
                                   outbox_id,
                                   new_status,
                                   backoff_secs,
                                   refund_attempt
                               )
                         WHERE ob.created_at = v.created_at
                           AND ob.outbox_id = v.outbox_id
                        """,
                        (
                            outbox_created_ats,
                            outbox_ids,
                            outbox_statuses,
                            outbox_backoffs,
                            outbox_refunds,
                        ),
                    )

                _refresh_company_embed_watermarks(cur, list(touched_companies))
            batches += 1

        return EmbedBatchReport(
            batches_processed=batches,
            chunks_embedded=total_chunks,
            outbox_rows_completed=total_done,
            outbox_rows_failed=total_failed,
            companies_updated=tuple(sorted(touched_companies, key=str)),
        )

    def backfill_company_embeddings(
        self,
        conn: psycopg.Connection[Any],
        *,
        company_id: UUID,
        max_batches: int = 10_000,
    ) -> EmbedBatchReport:
        """Directly micro-batch backfill any ``embedding IS NULL`` chunks for a company.

        Useful for bulk synthetic/imported companies that bypass the ``outbox`` queue while still
        upholding zero-lock inference and exact ``company_index_watermarks.embed_seq`` honesty.
        """
        batches = 0
        total_chunks = 0

        for _ in range(max_batches):
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                cur.execute(
                    """
                    SELECT chunk_id, title_text, chunk_text
                      FROM search_chunks
                     WHERE company_id = %s AND embedding IS NULL
                     ORDER BY commit_seq ASC, chunk_id ASC
                     LIMIT %s
                    """,
                    (company_id, self._batch_size),
                )
                rows = cur.fetchall()
            if not rows:
                break

            chunks = [
                _PendingChunk(
                    company_id=company_id,
                    chunk_id=int(r[0]),
                    entity_id="",
                    version=0,
                    title_text=str(r[1]),
                    chunk_text=str(r[2]),
                )
                for r in rows
            ]
            texts = [_compose_embed_text(c.title_text, c.chunk_text) for c in chunks]
            vectors = self._provider.embed_batch(texts, company_id=company_id)
            if len(vectors) != len(chunks):
                raise EmbeddingDimensionError(
                    f"EmbeddingProvider returned {len(vectors)} vectors for {len(chunks)} chunks"
                )
            literals = [format_halfvec_literal(validate_embedding_vector(v)) for v in vectors]

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE search_chunks sc
                       SET embedding = v.emb::halfvec
                      FROM unnest(%s::bigint[], %s::text[]) AS v(cid, emb)
                     WHERE sc.company_id = %s
                       AND sc.chunk_id = v.cid
                       AND sc.embedding IS NULL
                    """,
                    ([c.chunk_id for c in chunks], literals, company_id),
                )
                _refresh_company_embed_watermarks(cur, [company_id])
            total_chunks += len(chunks)
            batches += 1

        # Even if 0 NULL chunks existed, reconcile embed_seq cleanly against bm25_seq
        with conn.transaction(), conn.cursor() as cur:
            _refresh_company_embed_watermarks(cur, [company_id])

        return EmbedBatchReport(
            batches_processed=batches,
            chunks_embedded=total_chunks,
            outbox_rows_completed=0,
            outbox_rows_failed=0,
            companies_updated=(company_id,),
        )
