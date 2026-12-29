"""Synthetic 10k / 100k document cold/warm PostgreSQL hybrid retrieval benchmark (TC-19 #6).

Usage:
    python scripts/bench_retrieval.py --docs 10000
    python scripts/bench_retrieval.py --docs 100000 --batch-size 128

Outputs per-stage latency breakdowns (embed_ms / sql_ms / rerank_ms / render_ms / total_ms)
for cold, L2 PG cache, L1 LRU, historical slice, and reranked queries, then purges the
synthetic benchmark company cleanly unless ``--keep`` is specified.
"""

from __future__ import annotations

import argparse
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from pgcompany.contracts.config import load_config
from pgcompany.contracts.retrieval import RetrievalQuery, format_halfvec_literal
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_actor_acl
from pgcompany.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbedWorker,
    LexicalCrossRerankProvider,
    PgHybridRetriever,
)

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

_TOPICS: tuple[str, ...] = (
    "meridian delivery timeline review schedule",
    "infrastructure postgres failover runbook",
    "customer onboarding security questionnaire",
    "quarterly revenue forecast variance",
    "supply chain vendor contract renewal",
    "kubernetes deployment rollout policy",
    "engineering hiring calibration rubric",
    "legal compliance data retention policy",
)


def _purge_company(conn: psycopg.Connection[Any], company_id: uuid.UUID, model_id: str) -> None:
    with conn.transaction(), conn.cursor() as cur:
        for table in (
            "search_chunks",
            "company_index_watermarks",
            "principal_token_sets",
            "acl_token_dict",
            "actors",
            "companies",
        ):
            cur.execute(f"DELETE FROM {table} WHERE company_id = %s", (company_id,))  # noqa: S608
        cur.execute("DELETE FROM query_embedding_cache WHERE model_id = %s", (model_id,))


def run_benchmark(
    *,
    config_path: str,
    num_docs: int,
    batch_size: int,
    keep_company: bool,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    company_id = uuid.uuid4()
    model_id = f"pgcompany-bench-{uuid.uuid4().hex[:8]}"
    provider = DeterministicHashEmbeddingProvider(model_id=model_id)

    t_seed_start = time.perf_counter()
    # Precompute topic vectors once + needle vector (deterministic 384-d) for rapid bulk seeding
    topic_vecs = [format_halfvec_literal(v) for v in provider.embed_batch(_TOPICS)]
    needle_text = "Approved contract HP-2601 meridian budget cap review for FY2027."
    needle_vec = format_halfvec_literal(provider.embed_batch([needle_text])[0])

    with (
        psycopg.connect(cfg.database.direct_dsn, connect_timeout=15, autocommit=False) as dconn,
        dconn.transaction(),
        dconn.cursor() as cur,
    ):
        cur.execute(
            """
                INSERT INTO companies (
                    company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, current_commit_seq, sim_clock, horizon_end,
                    schema_version, policy_version, config_json
                ) VALUES (
                    %s, %s, 'knowledge_collab', '0.1.0', 'running',
                    1, 2, %s, %s, 'v1', 'v1', '{}'::jsonb
                )
                """,
            (company_id, f"Bench-{num_docs}", T1430, T1430 + timedelta(days=7)),
        )
        for actor_id, display_name in (("actor:maya", "Maya"), ("actor:priya", "Priya")):
            cur.execute(
                """
                    INSERT INTO actors (
                        company_id, actor_id, actor_kind, display_name, role_title, profile_json
                    ) VALUES (%s, %s, 'internal', %s, 'Analyst', %s)
                    """,
                (company_id, actor_id, display_name, Jsonb({})),
            )
        register_actor_acl(
            cur,
            company_id=company_id,
            actor_id="actor:maya",
            actor_kind="internal",
            policy_seq=0,
        )
        priya_tok = register_actor_acl(
            cur,
            company_id=company_id,
            actor_id="actor:priya",
            actor_kind="internal",
            policy_seq=0,
        )

        with cur.copy(
            """
                COPY search_chunks (
                    company_id, entity_id, version, chunk_ordinal, entity_type,
                    parent_entity_id, parent_title, owner_actor_id, commit_seq,
                    available_at, superseded_seq, superseded_available_at,
                    acl_tokens, char_start, char_end, title_text, chunk_text, embedding
                ) FROM STDIN
                """
        ) as cp:
            # Insert (num_docs - 1) synthetic docs: 15% private, 10% superseded, 75% live public
            for idx in range(num_docs - 1):
                topic_idx = idx % len(_TOPICS)
                is_priv = (idx % 20) < 3
                is_sup = (not is_priv) and ((idx % 20) in (3, 4))
                tok_arr = f"{{{priya_tok}}}" if is_priv else f"{{{INTERNAL_TOKEN_ID}}}"
                title = f"Synthetic Doc {idx} ({_TOPICS[topic_idx].split()[0]})"
                body = f"Record #{idx}: {_TOPICS[topic_idx]} batch reference {idx % 500}."
                cp.write_row(
                    (
                        str(company_id),
                        f"doc:synth_{idx:06d}",
                        1,
                        0,
                        "document",
                        "space:bench",
                        "Bench Space",
                        "actor:priya" if is_priv else "actor:maya",
                        1,
                        T1200.isoformat(),
                        2 if is_sup else None,
                        T1300.isoformat() if is_sup else None,
                        tok_arr,
                        0,
                        len(body),
                        title,
                        body,
                        topic_vecs[topic_idx],
                    )
                )
            # Insert 1 exact visible needle matching HP-2601 & meridian budget
            cp.write_row(
                (
                    str(company_id),
                    "doc:bench_needle",
                    1,
                    0,
                    "document",
                    "space:bench",
                    "Bench Space",
                    "actor:maya",
                    1,
                    T1200.isoformat(),
                    None,
                    None,
                    f"{{{INTERNAL_TOKEN_ID}}}",
                    0,
                    len(needle_text),
                    "Contract HP-2601 Meridian Budget",
                    needle_text,
                    needle_vec,
                )
            )

        cur.execute(
            """
                INSERT INTO company_index_watermarks (company_id, bm25_seq, embed_seq, updated_at)
                VALUES (%s, 2, 2, now())
                """,
            (company_id,),
        )
    seed_ms = (time.perf_counter() - t_seed_start) * 1000.0

    with (
        psycopg.connect(cfg.database.direct_dsn, connect_timeout=15, autocommit=True) as aconn,
        aconn.cursor() as acur,
    ):
        acur.execute("ANALYZE search_chunks")

    retriever = PgHybridRetriever(
        embedding_provider=provider,
        rerank_provider=LexicalCrossRerankProvider(),
    )

    embed_sample_n = min(256, max(batch_size, 64))
    embed_sample_ms = 0.0
    results: list[tuple[str, Any]] = []
    try:
        with psycopg.connect(
            cfg.database.pooled_dsn, connect_timeout=15, autocommit=False
        ) as pconn:
            # Measure real EmbedWorker micro-batch backfill throughput using --batch-size
            with pconn.transaction(), pconn.cursor() as cur:
                for i in range(embed_sample_n):
                    body = f"Pending micro-batch sample #{i}: {_TOPICS[i % len(_TOPICS)]}."
                    cur.execute(
                        """
                        INSERT INTO search_chunks (
                            company_id, entity_id, version, chunk_ordinal, entity_type,
                            parent_entity_id, parent_title, owner_actor_id, commit_seq,
                            available_at, acl_tokens, char_start, char_end,
                            title_text, chunk_text
                        ) VALUES (
                            %s, %s, 1, 0, 'document',
                            'space:bench', 'Bench Space', 'actor:maya', 2,
                            %s, ARRAY[%s]::int4[], 0, %s, %s, %s
                        )
                        """,
                        (
                            company_id,
                            f"doc:embed_sample_{i:04d}",
                            T1300,
                            INTERNAL_TOKEN_ID,
                            len(body),
                            f"Sample {i}",
                            body,
                        ),
                    )
            t_emb_w = time.perf_counter()
            EmbedWorker(provider, batch_size=batch_size).backfill_company_embeddings(
                pconn, company_id=company_id
            )
            embed_sample_ms = (time.perf_counter() - t_emb_w) * 1000.0

            q_live = RetrievalQuery(
                company_id,
                "actor:maya",
                2,
                T1430,
                "meridian delivery timeline review",
                limit=10,
                enable_vector=True,
                enable_rerank=False,
            )
            results.append(("1. Cold Live Hybrid (computed)", retriever.search(pconn, q_live)))
            retriever.query_cache.clear_local_lru()
            results.append(("2. Warm Live Hybrid (PG cache)", retriever.search(pconn, q_live)))
            results.append(("3. Hot Live Hybrid (L1 LRU)", retriever.search(pconn, q_live)))

            q_rerank = RetrievalQuery(
                company_id,
                "actor:maya",
                2,
                T1430,
                "HP-2601 meridian budget FY2027",
                limit=10,
                enable_vector=True,
                enable_rerank=True,
            )
            results.append(("4. Code Phrase + Rerank", retriever.search(pconn, q_rerank)))

            q_hist = RetrievalQuery(
                company_id,
                "actor:maya",
                1,
                T1200,
                "meridian delivery timeline review",
                limit=10,
                enable_vector=True,
                enable_rerank=False,
            )
            results.append(("5. Historical Slice (seq=1)", retriever.search(pconn, q_hist)))
    finally:
        if not keep_company:
            with psycopg.connect(
                cfg.database.direct_dsn, connect_timeout=15, autocommit=False
            ) as cleanup_conn:
                _purge_company(cleanup_conn, company_id, model_id)

    embed_rate = (embed_sample_n / (embed_sample_ms / 1000.0)) if embed_sample_ms > 0 else 0.0
    print(f"=== PostgreSQLCompany Hybrid Retrieval Benchmark ({num_docs:,} docs) ===")
    print(
        f"Seed + COPY + ANALYZE: {seed_ms:.1f} ms | "
        f"EmbedWorker ({embed_sample_n} chunks, batch={batch_size}): "
        f"{embed_sample_ms:.1f} ms ({embed_rate:.0f} chunks/s)"
    )
    print(
        f"{'Scenario':<34} {'Cache':<9} {'Hits':>4} {'Embed':>8} "
        f"{'SQL':>8} {'Rerank':>8} {'Render':>8} {'Total':>8}"
    )
    print("-" * 96)
    summary: dict[str, Any] = {"docs": num_docs, "seed_ms": round(seed_ms, 2), "scenarios": {}}
    for label, res in results:
        t = res.timings
        print(
            f"{label:<34} {t.query_cache_layer:<9} {len(res.hits):>4} "
            f"{t.embed_ms:>7.2f}ms {t.sql_ms:>7.2f}ms {t.rerank_ms:>7.2f}ms "
            f"{t.render_ms:>7.2f}ms {t.total_ms:>7.2f}ms"
        )
        summary["scenarios"][label] = {
            "cache_layer": t.query_cache_layer,
            "hits": len(res.hits),
            "embed_ms": round(t.embed_ms, 3),
            "sql_ms": round(t.sql_ms, 3),
            "rerank_ms": round(t.rerank_ms, 3),
            "render_ms": round(t.render_ms, 3),
            "total_ms": round(t.total_ms, 3),
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark TC-19 PostgreSQL hybrid retrieval.")
    parser.add_argument("--config", default="configs/local.example.yaml")
    parser.add_argument("--docs", type=int, default=10_000, help="Synthetic doc count (e.g. 10000)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--keep", action="store_true", help="Do not delete synthetic company")
    args = parser.parse_args(argv)
    if args.docs < 10:
        raise SystemExit("--docs must be >= 10")
    run_benchmark(
        config_path=args.config,
        num_docs=args.docs,
        batch_size=args.batch_size,
        keep_company=args.keep,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
