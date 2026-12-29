"""PG 17 integration tests for TC-19 hybrid retrieval correctness, privacy, bitemporal & cache."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    UnsupportedBranchError,
)
from pgcompany.contracts.retrieval import RetrievalQuery, SearchFilters
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbedWorker,
    LexicalCrossRerankProvider,
    PgHybridRetriever,
)

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
T1545 = datetime(2026, 9, 15, 15, 45, tzinfo=UTC)
T1605 = datetime(2026, 9, 15, 16, 5, tzinfo=UTC)


@pytest.mark.pg_integration
def test_code_phrase_hp2601_and_fy2027_exact_adjacency_rejects_scattered_tokens(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1: hyphenated/alphanumeric codes HP-2601 & FY2027 match contiguously only."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="space:proj-meridian",
                    group_kind="space",
                    display_name="Project Meridian",
                )
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="code-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:exact": 0, "doc:scattered": 0, "doc:fy_only": 0},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "space:proj-meridian",
                            "actor:maya",
                            "actor",
                            is_active=True,
                            available_at=T1200,
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:exact",
                            "document",
                            "Vendor Contract HP-2601",
                            "Signed contract HP-2601 approved for FY2027 delivery.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                            parent_entity_id="space:proj-meridian",
                            parent_title="Project Meridian",
                        ),
                        EntityWrite(
                            "doc:scattered",
                            "document",
                            "HP Procurement Inventory",
                            "Ordered HP laptops for floor 4; serial batch 2601 in FY 2027.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                            parent_entity_id="space:proj-meridian",
                            parent_title="Project Meridian",
                        ),
                        EntityWrite(
                            "doc:fy_only",
                            "document",
                            "FY2027 Roadmap",
                            "Annual targets for FY2027 without hardware codes.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:exact", "doc:scattered", "doc:fy_only")),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)

            retriever = PgHybridRetriever(
                embedding_provider=emb,
                rerank_provider=LexicalCrossRerankProvider(),
                allow_cache_write=False,
            )
            # Hybrid + Rerank search for HP-2601 MUST return ONLY doc:exact, NEVER doc:scattered
            res_hp = retriever.search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    1,
                    T1300,
                    "HP-2601",
                    enable_vector=True,
                    enable_rerank=True,
                ),
            )
            assert [h.entity_id for h in res_hp.hits] == ["doc:exact"]
            assert res_hp.hits[0].parent_title == "Project Meridian"
            assert res_hp.hits[0].at.char_start == 0
            assert res_hp.hits[0].at.char_end > 0
            assert res_hp.hits[0].rerank_score is not None

            # Search for FY2027 hits doc:exact & doc:fy_only, NEVER 'FY 2027' in doc:scattered
            res_fy = retriever.search(
                conn,
                RetrievalQuery(wid, "actor:maya", 1, T1300, "FY2027", enable_vector=True),
            )
            assert {h.entity_id for h in res_fy.hits} == {"doc:exact", "doc:fy_only"}
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_private_doc_mutation_preserves_byte_identical_hybrid_scores_and_order(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2A: mutating a private doc causes 0 drift in unrelated principal's results."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            priya_tok = toks["actor:priya"]
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="priv-inv-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:pub_a": 0, "doc:pub_b": 0, "doc:secret": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:pub_a",
                            "document",
                            "Meridian Review Plan",
                            "Project Meridian delivery schedule and budget review.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                        EntityWrite(
                            "doc:pub_b",
                            "document",
                            "Meridian Notes",
                            "Short note referencing meridian timeline.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                        EntityWrite(
                            "doc:secret",
                            "document",
                            "Private Finance Cap",
                            "Confidential cap $145,000.",
                            (priya_tok,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:pub_a", "doc:pub_b", "doc:secret")),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider()
            worker = EmbedWorker(emb)
            worker.run_once(conn, company_id=wid)

            retriever = PgHybridRetriever(
                embedding_provider=emb,
                rerank_provider=LexicalCrossRerankProvider(),
                allow_cache_write=False,
            )
            res_before = retriever.search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    1,
                    T1430,
                    "meridian budget review",
                    enable_vector=True,
                    enable_rerank=True,
                ),
            )
            assert [h.entity_id for h in res_before.hits] == ["doc:pub_a", "doc:pub_b"]

            # Heavily mutate Priya's private doc with repeated query terms at seq=2
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="priv-inv-2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:secret": 1},
                    entity_writes=(
                        EntityWrite(
                            "doc:secret",
                            "document",
                            "Meridian Budget Review Secret Cap",
                            ("meridian budget review cap $168,000 " * 25).strip(),
                            (priya_tok,),
                            T1300,
                        ),
                    ),
                    events=(EventSpec("updated", ("doc:secret",)),),
                ),
            )
            worker.run_once(conn, company_id=wid)

            # Querying both live frontier (seq=2) and original slice (seq=1) for Maya MUST yield
            # BYTE-IDENTICAL hits, scores, ordering, and canonical_digest!
            res_after_same_slice = retriever.search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    1,
                    T1430,
                    "meridian budget review",
                    enable_vector=True,
                    enable_rerank=True,
                ),
            )
            assert canonical_json_bytes(res_before.canonical_payload()) == canonical_json_bytes(
                res_after_same_slice.canonical_payload()
            )
            assert res_before.canonical_digest() == res_after_same_slice.canonical_digest()

            res_after_live = retriever.search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    2,
                    T1430,
                    "meridian budget review",
                    enable_vector=True,
                    enable_rerank=True,
                ),
            )
            assert canonical_json_bytes(res_before.hits) == canonical_json_bytes(
                res_after_live.hits
            )
            # Priya herself DOES see the mutated private doc
            priya_res = retriever.search(
                conn,
                RetrievalQuery(wid, "actor:priya", 2, T1430, "meridian budget review"),
            )
            assert "doc:secret" in {h.entity_id for h in priya_res.hits}
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_acl_revocation_takes_effect_immediately_even_while_embed_outbox_lags(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2B: ACL revocation immediately hides old public v1 before embed_worker runs."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            priya_tok = toks["actor:priya"]
            # seq=1: public v1, fully embedded
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="rev-1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:policy": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:policy",
                            "document",
                            "Acquisition Policy",
                            "Public draft acquisition policy alpha.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:policy",)),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)

            retriever = PgHybridRetriever(embedding_provider=emb, allow_cache_write=False)
            before = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 1, T1300, "acquisition policy")
            )
            assert [h.entity_id for h in before.hits] == ["doc:policy"]

            # seq=2: Priya restricts doc:policy to Priya-only. DO NOT RUN EmbedWorker!
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="rev-2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:policy": 1},
                    entity_writes=(
                        EntityWrite(
                            "doc:policy",
                            "document",
                            "Acquisition Policy",
                            "Restricted executive acquisition policy beta.",
                            (priya_tok,),
                            T1300,
                        ),
                    ),
                    events=(EventSpec("revoked", ("doc:policy",)),),
                ),
            )

            # Even with embed_worker lagging (embed_seq=1 < snapshot_seq=2), Maya MUST get 0 hits!
            after_maya = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 2, T1430, "acquisition policy")
            )
            assert after_maya.hits == ()
            assert after_maya.bm25_seq == 2
            assert after_maya.embed_seq == 1

            # Priya immediately finds v2 via synchronous BM25 even before vector backfill
            after_priya = retriever.search(
                conn, RetrievalQuery(wid, "actor:priya", 2, T1430, "acquisition policy")
            )
            assert [(h.entity_id, h.version) for h in after_priya.hits] == [("doc:policy", 2)]
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_bitemporal_historical_slice_blocks_future_and_recalls_historical_versions_and_groups(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #3: historical slice blocks 15:45 records, recalls v1, & rolls back group ACL."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                vault_tok = register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="channel:vault",
                    group_kind="channel",
                    display_name="Vault",
                )
            assert vault_tok is not None

            # seq=1 (12:00): Maya is in channel:vault; doc:spec v1 + vault memo published
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="hist-1",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:spec": 0, "msg:vault_note": 0},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "channel:vault",
                            "actor:maya",
                            "actor",
                            is_active=True,
                            available_at=T1200,
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:spec",
                            "document",
                            "Architecture Spec",
                            "Legacy zephyr architecture target date 2026-09-24.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                        EntityWrite(
                            "msg:vault_note",
                            "message",
                            "Vault Memo",
                            "Confidential vault zephyr encryption key rotation.",
                            (vault_tok,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:spec", "msg:vault_note")),),
                ),
            )
            # seq=2 (14:30): doc:spec v2 (available 15:45!), future minutes (15:45), Maya removed
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="hist-2",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1430,
                    tool_name="seed",
                    expected_versions={"doc:spec": 1, "minutes:late": 0},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "channel:vault",
                            "actor:maya",
                            "actor",
                            is_active=False,
                            available_at=T1545,
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:spec",
                            "document",
                            "Architecture Spec",
                            "Updated zephyr architecture target date 2026-09-28.",
                            (INTERNAL_TOKEN_ID,),
                            T1545,
                        ),
                        EntityWrite(
                            "minutes:late",
                            "minutes",
                            "Late Review Minutes",
                            "Meeting concluded zephyr launch approved at 15:45.",
                            (INTERNAL_TOKEN_ID,),
                            T1545,
                        ),
                    ),
                    events=(EventSpec("advanced", ("doc:spec", "minutes:late")),),
                ),
            )

            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)
            retriever = PgHybridRetriever(embedding_provider=emb, allow_cache_write=False)

            # At (seq=2, as_of=14:30): MUST NOT see minutes:late (15:45); MUST recall doc:spec v1
            # AND msg:vault_note (Maya was STILL in channel:vault at 14:30 before 15:45 removal!)
            res_1430 = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 2, T1430, "zephyr", enable_vector=True)
            )
            by_id_1430 = {h.entity_id: h.version for h in res_1430.hits}
            assert by_id_1430 == {"doc:spec": 1, "msg:vault_note": 1}

            # At (seq=2, as_of=16:05): Maya sees doc:spec v2 + minutes:late, NOT msg:vault_note!
            res_1605 = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 2, T1605, "zephyr", enable_vector=True)
            )
            by_id_1605 = {h.entity_id: h.version for h in res_1605.hits}
            assert by_id_1605 == {"doc:spec": 2, "minutes:late": 1}
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_two_tier_query_embedding_cache_pg_hit_under_2ms_and_bm25_lag_fallback(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #4: PG UNLOGGED cache hit < 2 ms; lagging embed_worker degrades to BM25."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
    unique_model_id = f"pgcompany-cache-test-{uuid.uuid4().hex[:8]}"
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="lag-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:ops": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:ops",
                            "document",
                            "Runbook Failover",
                            "PostgreSQL standby promotion checklist for regional failover.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:ops",)),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider(model_id=unique_model_id)
            retriever = PgHybridRetriever(embedding_provider=emb)

            # 1. EmbedWorker has NOT run yet -> embedding IS NULL -> BM25 fallback + honest lag
            q = RetrievalQuery(wid, "actor:maya", 1, T1300, "standby promotion failover")
            first = retriever.search(conn, q)
            assert [h.entity_id for h in first.hits] == ["doc:ops"]
            assert first.bm25_seq == 1
            assert first.embed_seq == 0  # honestly reports lag < snapshot_seq!
            assert first.timings.query_cache_layer == "computed"
            assert retriever.query_cache.stats.provider_calls == 1

            # 2. Second request hits L1 in-process LRU (< 2 ms)
            second = retriever.search(conn, q)
            assert second.timings.query_cache_layer == "lru"
            assert second.timings.embed_ms < 2.0
            assert retriever.query_cache.stats.lru_hits == 1

            # 3. Clear L1 LRU -> hits L2 PG UNLOGGED query_embedding_cache (< 2 ms!)
            #    Run 3 warm lookups after clearing L1 to eliminate one-off OS/WSL jitter.
            pg_hit_samples: list[float] = []
            for _ in range(3):
                retriever.query_cache.clear_local_lru()
                pg_res = retriever.search(conn, q)
                assert pg_res.timings.query_cache_layer == "pg_cache"
                pg_hit_samples.append(pg_res.timings.embed_ms)
            assert min(pg_hit_samples) < 2.0
            assert retriever.query_cache.stats.pg_hits == 3
            assert retriever.query_cache.stats.provider_calls == 1

            # 4. Run EmbedWorker -> embed_seq catches up to 1 & vec_score becomes positive
            report = EmbedWorker(emb).run_once(conn, company_id=wid)
            assert report.chunks_embedded == 1
            assert report.outbox_rows_completed == 1
            fourth = retriever.search(conn, q)
            assert fourth.bm25_seq == 1
            assert fourth.embed_seq == 1
            assert fourth.hits[0].vec_score > 0.0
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


@pytest.mark.pg_integration
def test_structured_filters_tie_breaking_branch_guard_and_outer_readonly_txn(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verify SearchFilters, chunk_id ASC tie-breaking, logical delete, BranchScope & RO txn."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="space:a",
                    group_kind="space",
                    display_name="Space A",
                )
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="space:b",
                    group_kind="space",
                    display_name="Space B",
                )
            # seq=1: two identical-text docs -> guaranteed tie broken strictly by chunk_id ASC
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="flt-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:tie_1": 0, "doc:tie_2": 0, "msg:note": 0},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "space:a", "actor:maya", "actor", is_active=True, available_at=T1200
                        ),
                        GroupMembershipWrite(
                            "space:b", "actor:maya", "actor", is_active=True, available_at=T1200
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:tie_1",
                            "document",
                            "Identical Title",
                            "Exact same cobalt migration paragraph.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                            parent_entity_id="space:a",
                        ),
                        EntityWrite(
                            "doc:tie_2",
                            "document",
                            "Identical Title",
                            "Exact same cobalt migration paragraph.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                            parent_entity_id="space:b",
                        ),
                        EntityWrite(
                            "msg:note",
                            "message",
                            "Cobalt Message",
                            "Cobalt migration note in message.",
                            (INTERNAL_TOKEN_ID,),
                            T1300,
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:tie_1", "doc:tie_2", "msg:note")),),
                ),
            )
            # seq=2: logical delete msg:note
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="flt-2",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1430,
                    tool_name="seed",
                    expected_versions={"msg:note": 1},
                    entity_writes=(
                        EntityWrite(
                            "msg:note",
                            "message",
                            "Cobalt Message",
                            "",
                            (INTERNAL_TOKEN_ID,),
                            T1430,
                            is_deleted=True,
                        ),
                    ),
                    events=(EventSpec("deleted", ("msg:note",)),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)
            retriever = PgHybridRetriever(embedding_provider=emb, allow_cache_write=False)

            # Tie-breaking: chunk_id ASC & logically deleted msg:note absent at seq=2
            res = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 2, T1430, "cobalt migration")
            )
            assert [h.entity_id for h in res.hits] == ["doc:tie_1", "doc:tie_2"]
            assert res.hits[0].chunk_id < res.hits[1].chunk_id
            assert res.hits[0].fused_score == res.hits[1].fused_score

            # Structured filter: parent_entity_id='space:b'
            res_b = retriever.search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    2,
                    T1430,
                    "cobalt migration",
                    filters=SearchFilters(entity_types=("document",), parent_entity_id="space:b"),
                ),
            )
            assert [h.entity_id for h in res_b.hits] == ["doc:tie_2"]

            # Reserved BranchScope with isolated branch_id fails closed until TC-P1
            with pytest.raises(UnsupportedBranchError):
                retriever.search(
                    conn,
                    RetrievalQuery(
                        wid,
                        "actor:maya",
                        2,
                        T1430,
                        "cobalt",
                        branch=BranchScope(wid, 2, branch_id="rollout-1"),
                    ),
                )

            # Compatibility with outer READ ONLY snapshot transaction (for TC-20 EvidenceBundle)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                cur.execute("SELECT 1")
                ro_res = retriever.search(
                    conn, RetrievalQuery(wid, "actor:maya", 2, T1430, "cobalt migration")
                )
                assert [h.entity_id for h in ro_res.hits] == ["doc:tie_1", "doc:tie_2"]
    finally:
        company_purger(wid)
