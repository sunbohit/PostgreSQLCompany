"""High-adversarial PG 17 regression tests for TC-19 hardening (P1 #1-#4 & P2 #1-#4)."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.retrieval import EMBEDDING_DIMENSIONS, RetrievalError, RetrievalQuery
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbedWorker,
    PgHybridRetriever,
    RetrievalConfig,
)

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)


@pytest.mark.pg_integration
def test_concurrent_embed_workers_and_commits_zero_dup_and_honest_watermark(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #2A: 2 SKIP LOCKED EmbedWorkers + concurrent commits -> 0 duplicate embed & honest seq."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        base_provider = DeterministicHashEmbeddingProvider()
        lock = threading.Lock()
        seen_texts: list[str] = []
        errors: list[BaseException] = []
        watermark_violations: list[tuple[int, int]] = []
        writer_done = threading.Event()
        workers_done = threading.Event()

        class _TrackingProvider:
            model_id = base_provider.model_id
            dimensions = EMBEDDING_DIMENSIONS

            def embed_batch(
                self, texts: Sequence[str], *, company_id: uuid.UUID | None = None
            ) -> tuple[tuple[float, ...], ...]:
                # Tiny sleep increases concurrency overlap between writer & workers
                time.sleep(0.005)
                with lock:
                    seen_texts.extend(texts)
                return base_provider.embed_batch(texts, company_id=company_id)

        tracker = _TrackingProvider()
        total_commits = 18

        def _writer() -> None:
            try:
                with psycopg.connect(
                    db_cfg.pooled_dsn, connect_timeout=10, autocommit=False
                ) as wconn:
                    for i in range(1, total_commits + 1):
                        eid = f"doc:conc_{i:02d}"
                        commit_command(
                            wconn,
                            KernelCommand(
                                company_id=wid,
                                command_id=f"conc-cmd-{i}",
                                worker_epoch=1,
                                actor_id="actor:maya",
                                actor_kind="internal",
                                origin_kind="seed",
                                observed_seq=i - 1,
                                occurred_at=T1200,
                                tool_name="seed",
                                expected_versions={eid: 0},
                                entity_writes=(
                                    EntityWrite(
                                        eid,
                                        "document",
                                        f"Concurrent Doc {i}",
                                        f"Unique marker CHUNK_UID_{i:02d} distributed workflow.",
                                        (INTERNAL_TOKEN_ID,),
                                        T1200,
                                    ),
                                ),
                                events=(EventSpec("created", (eid,)),),
                            ),
                        )
                        time.sleep(0.003)
            except BaseException as exc:  # pragma: no cover
                with lock:
                    errors.append(exc)
            finally:
                writer_done.set()

        def _embed_loop() -> None:
            try:
                worker = EmbedWorker(tracker, batch_size=3, lease_seconds=30)
                with psycopg.connect(
                    db_cfg.pooled_dsn, connect_timeout=10, autocommit=False
                ) as econn:
                    while True:
                        rep = worker.run_once(econn, company_id=wid, max_batches=4)
                        if rep.chunks_embedded == 0:
                            if writer_done.is_set():
                                # Final pass to ensure zero trailing rows left behind
                                worker.run_once(econn, company_id=wid, max_batches=10)
                                break
                            time.sleep(0.004)
            except BaseException as exc:  # pragma: no cover
                with lock:
                    errors.append(exc)

        def _auditor() -> None:
            try:
                with psycopg.connect(
                    db_cfg.pooled_dsn, connect_timeout=10, autocommit=False
                ) as aconn:
                    while not workers_done.is_set():
                        with aconn.transaction(), aconn.cursor() as cur:
                            cur.execute(
                                "SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
                            )
                            cur.execute(
                                """
                                SELECT w.embed_seq,
                                       (
                                           SELECT MIN(sc.commit_seq)
                                             FROM search_chunks sc
                                            WHERE sc.company_id = w.company_id
                                              AND sc.embedding IS NULL
                                       ) AS min_null_seq
                                  FROM company_index_watermarks w
                                 WHERE w.company_id = %s
                                """,
                                (wid,),
                            )
                            row = cur.fetchone()
                            if row is not None and row[1] is not None:
                                emb_seq, min_null = int(row[0]), int(row[1])
                                if emb_seq >= min_null:
                                    with lock:
                                        watermark_violations.append((emb_seq, min_null))
                        time.sleep(0.002)
            except BaseException as exc:  # pragma: no cover
                with lock:
                    errors.append(exc)

        t_writer = threading.Thread(target=_writer)
        t_w1 = threading.Thread(target=_embed_loop)
        t_w2 = threading.Thread(target=_embed_loop)
        t_aud = threading.Thread(target=_auditor)

        t_aud.start()
        t_writer.start()
        t_w1.start()
        t_w2.start()

        t_writer.join(timeout=20)
        t_w1.join(timeout=20)
        t_w2.join(timeout=20)
        workers_done.set()
        t_aud.join(timeout=10)

        assert errors == []
        # STRICT HONESTY INVARIANT: embed_seq NEVER overtook any NULL chunk in any snapshot!
        assert watermark_violations == []
        # SKIP LOCKED ZERO DUPLICATE EMBEDDING: every doc embedded strictly once!
        assert len(seen_texts) == total_commits
        assert len(set(seen_texts)) == total_commits

        with (
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as vconn,
            vconn.transaction(),
            vconn.cursor() as cur,
        ):
            cur.execute(
                "SELECT bm25_seq, embed_seq FROM company_index_watermarks WHERE company_id = %s",
                (wid,),
            )
            assert cur.fetchone() == (total_commits, total_commits)
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_long_multibatch_document_completes_without_exhausting_max_attempts(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #2B: 16-chunk doc needing 8 normal micro-batches succeeds cleanly with max_attempts=3."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 16 chunks of 200 chars -> requires 8 batches at batch_size=2 (> max_attempts=3!)
            long_body = ("Paragraph detailing long-horizon quarterly audit metrics. " * 56).strip()
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="long-doc-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:mega": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:mega",
                            "document",
                            "Mega Specification",
                            long_body,
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                            chunk_size_chars=200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:mega",)),),
                ),
            )
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM search_chunks WHERE company_id = %s",
                    (wid,),
                )
                row = cur.fetchone()
                chunk_total = int(row[0]) if row is not None else 0
            assert chunk_total >= 14  # >= 7 batches (> max_attempts=3!)

            emb = DeterministicHashEmbeddingProvider()
            worker = EmbedWorker(emb, batch_size=2, max_attempts=3)
            rep = worker.run_once(conn, company_id=wid, max_batches=30)
            assert rep.chunks_embedded == chunk_total
            assert rep.batches_processed >= 7
            assert rep.outbox_rows_completed == 1
            assert rep.outbox_rows_failed == 0

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT status, attempts
                      FROM outbox
                     WHERE company_id = %s AND topic = 'search_embed'
                    """,
                    (wid,),
                )
                row = cur.fetchone()
                assert row is not None
                assert row[0] == "done"
                # Normal multi-batch progress refunded attempts so only the final batch counted
                assert int(row[1]) <= 1
                cur.execute(
                    "SELECT bm25_seq, embed_seq FROM company_index_watermarks "
                    "WHERE company_id = %s",
                    (wid,),
                )
                assert cur.fetchone() == (1, 1)
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_historical_slice_large_company_degradation_and_bidirectional_truncated_flags(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #4 & P2 #1/#4: BM25 cap, vector cap, full-candidate BM25, & large historical fallback."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            writes: list[EntityWrite] = []
            exp: dict[str, int] = {}
            for i in range(6):
                eid = f"doc:cap_{i}"
                exp[eid] = 0
                writes.append(
                    EntityWrite(
                        eid,
                        "document",
                        f"Solaris Report {i}",
                        f"Solaris telemetry baseline metrics item {i}.",
                        (INTERNAL_TOKEN_ID,),
                        T1200,
                    )
                )
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="cap-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions=exp,
                    entity_writes=tuple(writes),
                    events=(EventSpec("seeded", ("doc:cap_0",)),),
                ),
            )
            # seq=2 commit so seq=1 becomes a true historical slice
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="cap-2",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:later": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:later",
                            "document",
                            "Unrelated Postscript",
                            "Unrelated later event.",
                            (INTERNAL_TOKEN_ID,),
                            T1300,
                        ),
                    ),
                    events=(EventSpec("added", ("doc:later",)),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)

            # 1. BM25 capped (bm25_live_limit=2, limit=10, enable_vector=False) -> truncated=True!
            bm25_capped = PgHybridRetriever(
                embedding_provider=emb,
                config=RetrievalConfig(bm25_live_limit=2, vec_live_limit=60),
                allow_cache_write=False,
            ).search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    2,
                    T1400,
                    "solaris telemetry",
                    limit=10,
                    enable_vector=False,
                ),
            )
            assert len(bm25_capped.hits) == 2
            assert bm25_capped.truncated is True

            # 2. Vector capped (bm25_live_limit=60 hits 0 docs for query 'solarix', vec_live_limit=2
            #    hits 2 docs via char 3-grams, limit=10) -> truncated MUST be True!
            vec_capped = PgHybridRetriever(
                embedding_provider=emb,
                config=RetrievalConfig(bm25_live_limit=60, vec_live_limit=2),
                allow_cache_write=False,
            ).search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    2,
                    T1400,
                    "solarix",
                    limit=10,
                    enable_vector=True,
                ),
            )
            assert len(vec_capped.hits) == 2
            assert vec_capped.truncated is True

            # 3. P2 #1: Vector-recalled candidate outside BM25 Top-1 STILL receives non-zero
            #    principal-scoped BM25 score when it contains the query terms!
            mixed = PgHybridRetriever(
                embedding_provider=emb,
                config=RetrievalConfig(bm25_live_limit=1, vec_live_limit=6),
                allow_cache_write=False,
            ).search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    2,
                    T1400,
                    "solaris telemetry",
                    limit=10,
                    enable_vector=True,
                ),
            )
            assert len(mixed.hits) >= 4
            assert all(h.bm25_score > 0.0 for h in mixed.hits)

            # 4. Large-company historical slice degradation (slice has 6 rows > max_rows=3):
            #    skips full exact vector scan, returns BM25 Top-200 with exact vec_score > 0,
            #    and honestly sets truncated=True!
            hist_degraded = PgHybridRetriever(
                embedding_provider=emb,
                config=RetrievalConfig(historical_exact_vec_max_rows=3),
                allow_cache_write=False,
            ).search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    1,
                    T1200,
                    "solaris telemetry",
                    limit=10,
                    enable_vector=True,
                ),
            )
            assert len(hist_degraded.hits) == 6
            assert all(h.vec_score > 0.0 for h in hist_degraded.hits)
            assert hist_degraded.truncated is True
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_outer_transaction_cold_miss_fails_closed_and_warm_query_embedding_succeeds(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #3: cold cache miss inside active outer txn fails closed; warm_query_embedding works."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
    unique_model_id = f"pgcompany-outer-tx-{uuid.uuid4().hex[:8]}"
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="otx-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:tx": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:tx",
                            "document",
                            "Transaction Discipline",
                            "Never execute model inference inside an active PostgreSQL txn.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:tx",)),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider(model_id=unique_model_id)
            EmbedWorker(emb).run_once(conn, company_id=wid)
            retriever = PgHybridRetriever(embedding_provider=emb)

            cold_q = RetrievalQuery(
                wid,
                "actor:maya",
                1,
                T1300,
                "model inference active transaction",
                enable_vector=True,
            )

            # 1. Cold query inside active outer READ ONLY txn MUST fail closed (0 provider calls!)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                cur.execute("SELECT 1")
                with pytest.raises(RetrievalError, match="active database transaction"):
                    retriever.search(conn, cold_q)
                with pytest.raises(RetrievalError, match="active database transaction"):
                    retriever.warm_query_embedding(conn, cold_q.query_text, company_id=wid)
            assert retriever.query_cache.stats.provider_calls == 0

            # 2. Warm BEFORE opening the outer READ ONLY txn -> succeeds cleanly!
            _lit, layer = retriever.warm_query_embedding(conn, cold_q.query_text, company_id=wid)
            assert layer == "computed"
            assert retriever.query_cache.stats.provider_calls == 1

            # 3a. Now inside outer READ ONLY txn -> hits L1 LRU with 0 inference
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                cur.execute("SELECT 1")
                res_lru = retriever.search(conn, cold_q)
                assert [h.entity_id for h in res_lru.hits] == ["doc:tx"]
                assert res_lru.timings.query_cache_layer == "lru"

            # 3b. Clear L1 LRU -> inside outer READ ONLY txn hits L2 PG cache with 0 inference!
            retriever.query_cache.clear_local_lru()
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                cur.execute("SELECT 1")
                res_pg = retriever.search(conn, cold_q)
                assert [h.entity_id for h in res_pg.hits] == ["doc:tx"]
                assert res_pg.timings.query_cache_layer == "pg_cache"
            assert retriever.query_cache.stats.provider_calls == 1
    finally:
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as dcur,
        ):
            dcur.execute(
                "DELETE FROM query_embedding_cache WHERE model_id = %s",
                (unique_model_id,),
            )
        company_purger(wid)
