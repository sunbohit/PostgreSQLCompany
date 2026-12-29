"""PG 17 stress, EXPLAIN index-plan, and EmbedWorker fault tests for TC-19."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from psycopg import sql as pg_sql

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.retrieval import EMBEDDING_DIMENSIONS, RetrievalQuery
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbedWorker,
    PgHybridRetriever,
    RetrievalConfig,
)
from pgcompany.retrieval._query_compiler import build_paradedb_query_sql, parse_search_query

WorldFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)


@pytest.mark.pg_integration
def test_high_distractor_200_private_and_superseded_plus_1_visible_limit_10_recall(
    db_cfg: DatabaseConfig,
    meridian_world_factory: WorldFactory,
    world_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #5: 220 high-relevance private/superseded distractors + 1 visible doc -> found!"""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_world_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            priya_tok = toks["actor:priya"]

            # Step 1: 120 high-relevance PRIVATE docs (Priya only) + 100 public docs that will be
            # superseded in Step 2 + 1 lower-frequency VISIBLE target doc!
            writes_1: list[EntityWrite] = []
            exp_1: dict[str, int] = {}
            for i in range(120):
                eid = f"doc:priv_{i:03d}"
                exp_1[eid] = 0
                writes_1.append(
                    EntityWrite(
                        eid,
                        "document",
                        "Aurora Phoenix Audit Report",
                        "aurora phoenix audit aurora phoenix audit critical findings " * 4,
                        (priya_tok,),
                        T1200,
                    )
                )
            for i in range(100):
                eid = f"doc:old_{i:03d}"
                exp_1[eid] = 0
                writes_1.append(
                    EntityWrite(
                        eid,
                        "document",
                        "Aurora Phoenix Draft",
                        "aurora phoenix audit aurora phoenix audit superseded draft " * 3,
                        (INTERNAL_TOKEN_ID,),
                        T1200,
                    )
                )
            exp_1["doc:needle"] = 0
            writes_1.append(
                EntityWrite(
                    "doc:needle",
                    "document",
                    "Quarterly Summary",
                    "Brief single mention of aurora phoenix audit in approved appendix.",
                    (INTERNAL_TOKEN_ID,),
                    T1200,
                )
            )
            commit_command(
                conn,
                KernelCommand(
                    world_id=wid,
                    command_id="dist-1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions=exp_1,
                    entity_writes=tuple(writes_1),
                    events=(EventSpec("seeded_distractors", ("doc:needle",)),),
                ),
            )

            # Step 2: Supersede all 100 doc:old_* drafts with unrelated private v2 rows
            writes_2: list[EntityWrite] = []
            exp_2: dict[str, int] = {}
            for i in range(100):
                eid = f"doc:old_{i:03d}"
                exp_2[eid] = 1
                writes_2.append(
                    EntityWrite(
                        eid,
                        "document",
                        "Archived",
                        "Moved out of scope.",
                        (priya_tok,),
                        T1300,
                    )
                )
            commit_command(
                conn,
                KernelCommand(
                    world_id=wid,
                    command_id="dist-2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions=exp_2,
                    entity_writes=tuple(writes_2),
                    events=(EventSpec("superseded_drafts", ("doc:old_000",)),),
                ),
            )

            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb, batch_size=128).run_once(conn, world_id=wid)
            retriever = PgHybridRetriever(
                embedding_provider=emb,
                config=RetrievalConfig(bm25_live_limit=10, vec_live_limit=10),
            )

            # BM25-only path with LIMIT 10 MUST still recall doc:needle past 220 distractors!
            bm25_only = retriever.search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    2,
                    T1400,
                    "aurora phoenix audit",
                    limit=10,
                    enable_vector=False,
                ),
            )
            assert [h.entity_id for h in bm25_only.hits] == ["doc:needle"]

            # Full hybrid (BM25 + HNSW iterative_scan) with LIMIT 10 MUST also recall doc:needle!
            hybrid = retriever.search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    2,
                    T1400,
                    "aurora phoenix audit",
                    limit=10,
                    enable_vector=True,
                ),
            )
            assert [h.entity_id for h in hybrid.hits] == ["doc:needle"]
            assert hybrid.hits[0].bm25_score > 0.0
            assert hybrid.hits[0].vec_score > 0.0
    finally:
        world_purger(wid)


@pytest.mark.pg_integration
def test_explain_analyze_hot_paths_use_bm25_hnsw_and_pending_embed_indexes(
    db_cfg: DatabaseConfig,
    meridian_world_factory: WorldFactory,
    world_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #5 EXPLAIN proof: BM25, Partial HNSW Iterative Scan, & pending-embed indexes."""
    with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_world_factory(conn)
    try:
        emb = DeterministicHashEmbeddingProvider()
        target_vec = emb.embed_batch(["meridian budget approval"])[0]
        target_lit = "[" + ",".join(f"{v:.6g}" for v in target_vec) + "]"
        other_vec = emb.embed_batch(["unrelated cafeteria menu"])[0]
        other_lit = "[" + ",".join(f"{v:.6g}" for v in other_vec) + "]"
        priya_tok = toks["actor:priya"]

        # Bulk-insert 2,000 live chunks via COPY + 1 pending NULL chunk to trigger realistic plans
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                with cur.copy(
                    """
                    COPY search_chunks (
                        world_id, entity_id, version, chunk_ordinal, entity_type,
                        parent_entity_id, parent_title, owner_actor_id, commit_seq,
                        available_at, acl_tokens, char_start, char_end,
                        title_text, chunk_text, embedding
                    ) FROM STDIN
                    """
                ) as cp:
                    for i in range(1998):
                        is_priv = i < 400
                        tok_arr = f"{{{priya_tok}}}" if is_priv else f"{{{INTERNAL_TOKEN_ID}}}"
                        title = "Meridian Budget" if is_priv else f"Memo {i}"
                        body = (
                            "meridian budget approval confidential"
                            if is_priv
                            else f"Routine operations log entry number {i}."
                        )
                        vec = target_lit if is_priv else other_lit
                        cp.write_row(
                            (
                                str(wid),
                                f"doc:bulk_{i:04d}",
                                1,
                                0,
                                "document",
                                None,
                                "",
                                "actor:priya",
                                1,
                                T1200.isoformat(),
                                tok_arr,
                                0,
                                len(body),
                                title,
                                body,
                                vec,
                            )
                        )
                    # 1 visible matching needle with embedding
                    cp.write_row(
                        (
                            str(wid),
                            "doc:visible_needle",
                            1,
                            0,
                            "document",
                            None,
                            "",
                            "actor:maya",
                            1,
                            T1200.isoformat(),
                            f"{{{INTERNAL_TOKEN_ID}}}",
                            0,
                            40,
                            "Meridian Budget Approval",
                            "Approved meridian budget approval final.",
                            target_lit,
                        )
                    )
                    # 1 pending NULL embedding row for idx_chunks_pending_embed verification
                    cp.write_row(
                        (
                            str(wid),
                            "doc:pending_null",
                            1,
                            0,
                            "document",
                            None,
                            "",
                            "actor:maya",
                            2,
                            T1200.isoformat(),
                            f"{{{INTERNAL_TOKEN_ID}}}",
                            0,
                            20,
                            "Pending",
                            "Awaiting embedding.",
                            None,
                        )
                    )
                cur.execute("UPDATE worlds SET current_commit_seq = 2 WHERE world_id = %s", (wid,))
            conn.commit()

        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as aconn,
            aconn.cursor() as acur,
        ):
            acur.execute("ANALYZE search_chunks")

        with (
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            # 1. BM25 hot path EXPLAIN -> must use ParadeDB Base Scan
            parsed = parse_search_query("meridian budget approval")
            pdb_sql, pdb_params = build_paradedb_query_sql(parsed)
            cur.execute(
                pg_sql.SQL(
                    """
                    EXPLAIN (ANALYZE, BUFFERS)
                    SELECT c.chunk_id, c.entity_id, paradedb.score(c.chunk_id) AS s
                      FROM search_chunks c
                     WHERE c.world_id = %s
                       AND c.chunk_id @@@ {pdb_sql}
                       AND c.superseded_seq IS NULL
                       AND c.available_at <= %s
                       AND c.acl_tokens && %s::int4[]
                     ORDER BY s DESC, c.chunk_id ASC
                     LIMIT 10
                    """
                ).format(pdb_sql=pg_sql.SQL(pdb_sql)),
                (wid, *pdb_params, T1300, [INTERNAL_TOKEN_ID]),
            )
            bm25_plan = "\n".join(r[0] for r in cur.fetchall())
            assert "ParadeDB" in bm25_plan
            assert "Seq Scan" not in bm25_plan

            # 2. Live HNSW Iterative Scan hot path EXPLAIN -> must use HNSW index
            cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
            cur.execute("SET LOCAL hnsw.max_scan_tuples = 20000")
            cur.execute(
                """
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT c.chunk_id, c.entity_id
                  FROM search_chunks c
                 WHERE c.world_id = %s
                   AND c.embedding IS NOT NULL
                   AND c.superseded_seq IS NULL
                   AND c.available_at <= %s
                   AND c.acl_tokens && %s::int4[]
                 ORDER BY c.embedding <=> %s::halfvec ASC
                 LIMIT 10
                """,
                (wid, T1300, [INTERNAL_TOKEN_ID], target_lit),
            )
            hnsw_plan = "\n".join(r[0] for r in cur.fetchall())
            assert "embedding_idx" in hnsw_plan or "idx_chunks_live_hnsw" in hnsw_plan
            assert "Seq Scan" not in hnsw_plan

            # 3. Pending-embed watermark probe -> must use idx_chunks_pending_embed
            cur.execute(
                """
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT MIN(commit_seq)
                  FROM search_chunks
                 WHERE world_id = %s AND embedding IS NULL
                """,
                (wid,),
            )
            pending_plan = "\n".join(r[0] for r in cur.fetchall())
            assert "pending_embed" in pending_plan or "commit_seq_chunk_id_idx" in pending_plan
            assert "Seq Scan" not in pending_plan
    finally:
        world_purger(wid)


@pytest.mark.pg_integration
def test_embed_worker_microbatch_multichunk_partial_watermark_and_failure_backoff(
    db_cfg: DatabaseConfig,
    meridian_world_factory: WorldFactory,
    world_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verify multi-chunk micro-batching, honest partial embed_seq, and failure dead-lettering."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_world_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # seq=1: 3-chunk long document; seq=2: second doc
            long_body = ("Section text about distributed consensus. " * 90).strip()
            commit_command(
                conn,
                KernelCommand(
                    world_id=wid,
                    command_id="emb-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:long": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:long",
                            "document",
                            "Long Spec",
                            long_body,
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                            chunk_size_chars=1_000,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:long",)),),
                ),
            )
            commit_command(
                conn,
                KernelCommand(
                    world_id=wid,
                    command_id="emb-2",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:second": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:second",
                            "document",
                            "Short Note",
                            "Short note body.",
                            (INTERNAL_TOKEN_ID,),
                            T1300,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:second",)),),
                ),
            )

            emb = DeterministicHashEmbeddingProvider()
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT count(*)
                      FROM search_chunks
                     WHERE world_id = %s AND entity_id = 'doc:long'
                    """,
                    (wid,),
                )
                row_cnt = cur.fetchone()
                long_chunk_count = int(row_cnt[0]) if row_cnt is not None else 0
            assert long_chunk_count >= 4

            # Micro-batch of 2 chunks, max_batches=1 -> doc:long partially embedded -> embed_seq=0!
            worker = EmbedWorker(emb, batch_size=2)
            r1 = worker.run_once(conn, world_id=wid, max_batches=1)
            assert r1.chunks_embedded == 2
            assert r1.outbox_rows_completed == 0  # doc:long still has remaining NULL chunks!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT bm25_seq, embed_seq FROM world_index_watermarks WHERE world_id = %s",
                    (wid,),
                )
                assert cur.fetchone() == (2, 0)

            # Second micro-batch still leaves tail chunk of doc:long -> embed_seq stays honestly 0!
            r2 = worker.run_once(conn, world_id=wid, max_batches=1)
            assert r2.chunks_embedded == 2
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT bm25_seq, embed_seq FROM world_index_watermarks WHERE world_id = %s",
                    (wid,),
                )
                assert cur.fetchone() == (2, 0)

            # Drain remaining -> fully caught up at embed_seq == 2
            worker.run_once(conn, world_id=wid, max_batches=10)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT bm25_seq, embed_seq FROM world_index_watermarks WHERE world_id = %s",
                    (wid,),
                )
                assert cur.fetchone() == (2, 2)

            # Failure handling: broken provider marks outbox dead after max_attempts=1
            commit_command(
                conn,
                KernelCommand(
                    world_id=wid,
                    command_id="emb-3",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=2,
                    occurred_at=T1400,
                    tool_name="seed",
                    expected_versions={"doc:fail": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:fail",
                            "document",
                            "Failing Doc",
                            "Will trigger provider error.",
                            (INTERNAL_TOKEN_ID,),
                            T1400,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:fail",)),),
                ),
            )

            class _BrokenProvider:
                model_id = "broken"
                dimensions = EMBEDDING_DIMENSIONS

                def embed_batch(
                    self, texts: Sequence[str], *, world_id: uuid.UUID | None = None
                ) -> tuple[tuple[float, ...], ...]:
                    del texts, world_id
                    raise RuntimeError("simulated embedding backend outage")

            broken_worker = EmbedWorker(_BrokenProvider(), max_attempts=1)
            with pytest.raises(RuntimeError, match="simulated embedding backend outage"):
                broken_worker.run_once(conn, world_id=wid)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT status, attempts
                      FROM outbox
                     WHERE world_id = %s AND commit_seq = 3 AND topic = 'search_embed'
                    """,
                    (wid,),
                )
                assert cur.fetchone() == ("dead", 1)
    finally:
        world_purger(wid)
