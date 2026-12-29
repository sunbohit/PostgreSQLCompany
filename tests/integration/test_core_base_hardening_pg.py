"""Adversarial PG 17 regression suite for harden(core-base): transactions, ACL, co-tenancy & CJK."""

from __future__ import annotations

import asyncio
import random
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
)
from pgcompany.contracts.retrieval import EMBEDDING_DIMENSIONS, RetrievalQuery, SearchFilters
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbedWorker,
    PgHybridRetriever,
    QueryEmbeddingCache,
    RetrievalConfig,
)
from pgcompany.simulation.observe import observe, read_entity_as
from pgcompany.store.pool import create_async_pool
from pgcompany.store.snapshot_fork import fork_company

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
T1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)


@pytest.mark.pg_integration
def test_observe_and_read_entity_close_readonly_txn_and_compose_with_search_and_fork(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Fix #1: observe()/read_entity_as() leave conn IDLE so search() & fork_company() compose."""
    child_wid: uuid.UUID | None = None
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="obs-tx-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:compose": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:compose",
                            "document",
                            "Composable Plan",
                            "Observing then searching then forking on one connection.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:compose",)),),
                ),
            )
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # 1. observe() on an idle autocommit=False connection MUST leave conn IDLE!
            env = observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=1, as_of=T1300
            )
            assert [r.entity_id for r in env.records] == ["doc:compose"]
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # 2. read_entity_as() MUST also leave conn IDLE!
            rec = read_entity_as(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="doc:compose",
                snapshot_seq=1,
                as_of=T1300,
            )
            assert rec.entity_id == "doc:compose"
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # 3. Cold PgHybridRetriever.search() right after observe() succeeds without error!
            retriever = PgHybridRetriever(allow_cache_write=False)
            sres = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 1, T1300, "composable plan")
            )
            assert [h.entity_id for h in sres.hits] == ["doc:compose"]
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # 4. fork_company() right after observe() succeeds cleanly (no leftover READ COMMITTED)
            fres = fork_company(
                conn, parent_company_id=wid, fork_snapshot_seq=1, record_pre_fork_snapshot=False
            )
            child_wid = fres.child_company_id
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # 5. Inside an explicit outer READ ONLY transaction, both still cooperate seamlessly
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                cur.execute("SELECT 1")
                inner_env = observe(
                    conn, company_id=wid, principal_id="actor:maya", snapshot_seq=1, as_of=T1300
                )
                inner_rec = read_entity_as(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id="doc:compose",
                    snapshot_seq=1,
                    as_of=T1300,
                )
                assert [r.entity_id for r in inner_env.records] == ["doc:compose"]
                assert inner_rec.version == 1
    finally:
        if child_wid is not None:
            company_purger(child_wid)
        company_purger(wid)


@pytest.mark.pg_integration
def test_hybrid_search_prunes_unauthorized_parent_and_blocks_private_count_side_channel(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Fixes #2 & #3: search prunes secret parent container & private docs never flip truncated."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            priya_tok = toks["actor:priya"]
            maya_tok = toks["actor:maya"]
            with conn.transaction(), conn.cursor() as cur:
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="space:titan_ma",
                    group_kind="space",
                    display_name="Project Titan Secret M&A",
                )

            # seq=1: Priya joins secret space:titan_ma; doc:shared_child lives inside it but is
            # explicitly shared with non-member Maya, alongside 1 extra public doc (total 2 Maya)
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="prn-1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:shared_child": 0, "doc:maya_second": 0},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "space:titan_ma",
                            "actor:priya",
                            "actor",
                            is_active=True,
                            available_at=T1200,
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:shared_child",
                            "document",
                            "Vendor Diligence Checklist",
                            "Standard diligence checklist for Q4 vendor onboarding.",
                            (priya_tok, maya_tok),
                            T1200,
                            parent_entity_id="space:titan_ma",
                            parent_title="Project Titan Secret M&A",
                        ),
                        EntityWrite(
                            "doc:maya_second",
                            "document",
                            "Vendor Policy",
                            "Routine vendor onboarding compliance guidelines.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:shared_child", "doc:maya_second")),),
                ),
            )
            # seq=2: Priya adds 3 strictly private docs so total company rows (5) > max_rows (2)
            # while Maya's visible count stays 2 <= max_rows (2)!
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="prn-2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:p1": 0, "doc:p2": 0, "doc:p3": 0},
                    entity_writes=tuple(
                        EntityWrite(
                            f"doc:p{i}",
                            "document",
                            f"Secret Deal {i}",
                            "Confidential Titan M&A vendor diligence terms.",
                            (priya_tok,),
                            T1300,
                        )
                        for i in (1, 2, 3)
                    ),
                    events=(EventSpec("added_private", ("doc:p1",)),),
                ),
            )
            # seq=3: advance frontier so seq=1 and seq=2 are both historical slices
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="prn-3",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=2,
                    occurred_at=T1400,
                    tool_name="seed",
                    expected_versions={"doc:p4": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:p4", "document", "Tail", "Private tail.", (priya_tok,), T1400
                        ),
                    ),
                    events=(EventSpec("tail", ("doc:p4",)),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)

            retriever = PgHybridRetriever(
                embedding_provider=emb,
                config=RetrievalConfig(historical_exact_vec_max_rows=2),
                allow_cache_write=False,
            )

            # A. Whole-envelope parent pruning parity between observe() and search()!
            obs_maya = observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=3, as_of=T1400
            )
            obs_child = [r for r in obs_maya.records if r.entity_id == "doc:shared_child"][0]
            assert obs_child.parent_entity_id is None
            assert obs_child.parent_title == ""

            search_maya = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 3, T1400, "vendor diligence checklist")
            )
            hit_child = [h for h in search_maya.hits if h.entity_id == "doc:shared_child"][0]
            assert hit_child.parent_entity_id is None
            assert hit_child.parent_title == ""

            # Unauthorized SearchFilters(parent_entity_id="space:titan_ma") leaks 0 hits (no oracle)
            oracle_probe = retriever.search(
                conn,
                RetrievalQuery(
                    wid,
                    "actor:maya",
                    3,
                    T1400,
                    "vendor diligence checklist",
                    filters=SearchFilters(parent_entity_id="space:titan_ma"),
                ),
            )
            assert oracle_probe.hits == ()

            # Priya (member of space:titan_ma) DOES see the authorized parent container!
            search_priya = retriever.search(
                conn, RetrievalQuery(wid, "actor:priya", 3, T1400, "vendor diligence checklist")
            )
            priya_child = [h for h in search_priya.hits if h.entity_id == "doc:shared_child"][0]
            assert priya_child.parent_entity_id == "space:titan_ma"
            assert priya_child.parent_title == "Project Titan Secret M&A"

            # B. Private-doc count non-interference on historical slice (max_rows=2):
            #    seq=1 (2 visible, 0 private) vs seq=2 (2 visible, 3 private) -> truncated=False
            #    with byte-identical hits!
            hist_1 = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 1, T1400, "vendor onboarding")
            )
            hist_2 = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 2, T1400, "vendor onboarding")
            )
            assert hist_1.truncated is False
            assert hist_2.truncated is False
            assert canonical_json_bytes(hist_1.hits) == canonical_json_bytes(hist_2.hits)
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_atomic_group_add_plus_entity_acl_move_preserves_new_member_memory(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Fix #4: same-command group add + ACL move keeps new member's memory & revokes non-member."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                titan_tok = register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="space:titan_ma",
                    group_kind="space",
                    display_name="Titan M&A",
                )
            assert titan_tok is not None

            # seq=1: public doc:deal visible to both Maya and Daniel
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="mem-ord-1",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:deal": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:deal",
                            "document",
                            "Deal",
                            "Initial draft.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:deal",)),),
                ),
            )
            # Both Maya and Daniel form subjective memories citing doc:deal
            with conn.transaction(), conn.cursor() as cur:
                for actor_id in ("actor:maya", "actor:daniel"):
                    cur.execute(
                        """
                        INSERT INTO actor_memories (
                            memory_id, company_id, actor_id, memory_kind, content_text,
                            confidence, observed_seq, observed_at, source_entity_refs
                        ) VALUES (
                            %s, %s, %s, 'episodic', 'Read Deal draft',
                            0.9, 1, %s, ARRAY['doc:deal']::text[]
                        )
                        """,
                        (uuid.uuid4(), wid, actor_id, T1200),
                    )

            # seq=2: ATOMIC command adds Maya to space:titan_ma AND moves doc:deal to space:titan_ma
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="mem-ord-2",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:deal": 1},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "space:titan_ma",
                            "actor:maya",
                            "actor",
                            is_active=True,
                            available_at=T1300,
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:deal",
                            "document",
                            "Deal",
                            "Restricted to Titan M&A.",
                            (titan_tok,),
                            T1300,
                        ),
                    ),
                    events=(EventSpec("restricted", ("doc:deal",)),),
                ),
                memory_revocation_mode="strict_revoke",
            )

            maya_obs = observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=T1300
            )
            daniel_obs = observe(
                conn, company_id=wid, principal_id="actor:daniel", snapshot_seq=2, as_of=T1300
            )
            assert [(r.entity_id, r.version) for r in maya_obs.records] == [("doc:deal", 2)]
            assert len(maya_obs.memories) == 1  # Maya's memory SURVIVED!
            assert daniel_obs.records == ()
            assert daniel_obs.memories == ()  # Daniel's memory WAS revoked!
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_backfill_multicompany_embed_worker_async_pool_and_concurrent_cache_upsert(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Cover backfill_company_embeddings, run_once(company_id=None), async pool & cache races."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid_a, _ = meridian_company_factory(conn)
        wid_b, _ = meridian_company_factory(conn)
    unique_model = f"pgcompany-conc-cache-{uuid.uuid4().hex[:8]}"

    try:
        # 1. Cross-company EmbedWorker.run_once(company_id=None) with mixed batch -> embed_wid=None
        seen_company_ids: list[uuid.UUID | None] = []
        base_emb = DeterministicHashEmbeddingProvider(model_id=unique_model)

        class _SpyProvider:
            model_id = unique_model
            dimensions = EMBEDDING_DIMENSIONS

            def embed_batch(
                self, texts: Sequence[str], *, company_id: uuid.UUID | None = None
            ) -> tuple[tuple[float, ...], ...]:
                seen_company_ids.append(company_id)
                return base_emb.embed_batch(texts, company_id=company_id)

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            for wid, tag in ((wid_a, "alpha"), (wid_b, "beta")):
                commit_command(
                    conn,
                    KernelCommand(
                        company_id=wid,
                        command_id=f"mw-{tag}",
                        worker_epoch=1,
                        actor_id="actor:maya",
                        actor_kind="internal",
                        origin_kind="seed",
                        observed_seq=0,
                        occurred_at=T1200,
                        tool_name="seed",
                        expected_versions={f"doc:{tag}": 0},
                        entity_writes=(
                            EntityWrite(
                                f"doc:{tag}",
                                "document",
                                f"Title {tag}",
                                f"Content for {tag}.",
                                (INTERNAL_TOKEN_ID,),
                                T1200,
                            ),
                        ),
                        events=(EventSpec("created", (f"doc:{tag}",)),),
                    ),
                )

            rep_global = EmbedWorker(_SpyProvider(), batch_size=16).run_once(
                conn, company_id=None, max_batches=5
            )
            assert rep_global.chunks_embedded == 2
            assert rep_global.outbox_rows_completed == 2
            assert set(rep_global.companies_updated) == {wid_a, wid_b}
            assert seen_company_ids == [None]

            # 2. Direct backfill_company_embeddings() on bulk-inserted NULL chunk (no outbox row!)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO search_chunks (
                        company_id, entity_id, version, chunk_ordinal, entity_type,
                        owner_actor_id, commit_seq, available_at, acl_tokens,
                        char_start, char_end, title_text, chunk_text
                    ) VALUES (
                        %s, 'doc:bulk_null', 1, 0, 'document',
                        'actor:maya', 2, %s, ARRAY[%s]::int4[],
                        0, 14, 'Bulk', 'Backfill test.'
                    )
                    """,
                    (wid_a, T1300, INTERNAL_TOKEN_ID),
                )
                cur.execute(
                    """
                    UPDATE company_index_watermarks
                       SET bm25_seq = 2
                     WHERE company_id = %s
                    """,
                    (wid_a,),
                )
            bf_rep = EmbedWorker(base_emb, batch_size=4).backfill_company_embeddings(
                conn, company_id=wid_a
            )
            assert bf_rep.chunks_embedded == 1
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT bm25_seq, embed_seq FROM company_index_watermarks "
                    "WHERE company_id = %s",
                    (wid_a,),
                )
                assert cur.fetchone() == (2, 2)

            # 3. QueryEmbeddingCache L1 LRU eviction (maxsize=2) falls back to L2 pg_cache
            cache = QueryEmbeddingCache(base_emb, lru_maxsize=2)
            _, l1 = cache.get_or_compute_literal(conn, "query one")
            _, l2 = cache.get_or_compute_literal(conn, "query two")
            _, l3 = cache.get_or_compute_literal(conn, "query three")  # evicts "query one"
            assert (l1, l2, l3) == ("computed", "computed", "computed")
            _, l1_again = cache.get_or_compute_literal(conn, "query one")
            assert l1_again == "pg_cache"

        # 4. 4-thread concurrent cold upsert on query_embedding_cache -> 0 UniqueViolation errors
        barrier = threading.Barrier(4)
        errs: list[BaseException] = []

        def _upsert_worker() -> None:
            try:
                local_cache = QueryEmbeddingCache(base_emb, lru_maxsize=4)
                with psycopg.connect(
                    db_cfg.pooled_dsn, connect_timeout=10, autocommit=False
                ) as tconn:
                    barrier.wait()
                    local_cache.get_or_compute_literal(tconn, "concurrent hot query")
            except BaseException as exc:  # pragma: no cover
                errs.append(exc)

        threads = [threading.Thread(target=_upsert_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        assert errs == []

        # 5. create_async_pool() real async lifecycle + zero idle-in-transaction
        async def _probe_async_pool() -> int:
            pool = create_async_pool(db_cfg)
            await pool.open()
            try:
                async with pool.connection() as aconn, aconn.transaction(), aconn.cursor() as acur:
                    await acur.execute("SET LOCAL TRANSACTION READ ONLY")
                    await acur.execute("SELECT 42")
                    row = await acur.fetchone()
                    assert row is not None
                    return int(row[0])
            finally:
                await pool.close()

        assert asyncio.run(_probe_async_pool(), loop_factory=asyncio.SelectorEventLoop) == 42
    finally:
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as dcur,
        ):
            dcur.execute("DELETE FROM query_embedding_cache WHERE model_id = %s", (unique_model,))
        company_purger(wid_a)
        company_purger(wid_b)


def _find_same_partition_company_id(
    cur: psycopg.Cursor[Any],
    anchor_wid: uuid.UUID,
) -> uuid.UUID:
    """Find a distinct UUID guaranteed to map to the exact same 8-way HASH partition."""
    target_rem: int | None = None
    for rem in range(8):
        cur.execute(
            "SELECT satisfies_hash_partition('search_chunks'::regclass, 8, %s, %s::uuid)",
            (rem, anchor_wid),
        )
        row = cur.fetchone()
        if row is not None and bool(row[0]):
            target_rem = rem
            break
    assert target_rem is not None
    while True:
        cand = uuid.uuid4()
        if cand == anchor_wid:
            continue
        cur.execute(
            "SELECT satisfies_hash_partition('search_chunks'::regclass, 8, %s, %s::uuid)",
            (target_rem, cand),
        )
        row = cur.fetchone()
        if row is not None and bool(row[0]):
            return cand


@pytest.mark.pg_integration
def test_same_hash_partition_co_tenancy_and_randomized_bitemporal_acl_oracle(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Co-tenancy in identical HASH partition + seeded random trace vs independent oracle."""
    rng = random.Random(20261229)  # noqa: S311
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid_a, toks_a = meridian_company_factory(conn)
        with conn.transaction(), conn.cursor() as cur:
            wid_b = _find_same_partition_company_id(cur, wid_a)
            # Provision Company B in the exact same HASH partition as Company A
            cur.execute(
                """
                INSERT INTO companies (
                    company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, sim_clock, horizon_end, schema_version,
                    policy_version, config_json
                ) VALUES (
                    %s, 'Noisy Neighbor', 'knowledge_collab', '0.1.0', 'running',
                    1, %s, %s, 'v1', 'v1', '{}'::jsonb
                )
                """,
                (wid_b, T1300, T1300 + timedelta(days=7)),
            )
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Seed 20 distractor entities in Company B sharing the EXACT same HASH partition!
            b_writes = tuple(
                EntityWrite(
                    f"doc:b_{i}",
                    "document",
                    "Oracle Signal",
                    "oracle_token_xyz neighbor noise",
                    (INTERNAL_TOKEN_ID,),
                    T1200,
                )
                for i in range(20)
            )
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid_b,
                    command_id="b-noise",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={f"doc:b_{i}": 0 for i in range(20)},
                    entity_writes=b_writes,
                    events=(EventSpec("seeded", ("doc:b_0",)),),
                ),
            )

            # Register nested groups in Company A: grp:parent -> grp:child
            with conn.transaction(), conn.cursor() as cur:
                tok_parent = register_group_acl(
                    cur,
                    company_id=wid_a,
                    group_id="grp:parent",
                    group_kind="space",
                    display_name="Parent",
                )
                tok_child = register_group_acl(
                    cur,
                    company_id=wid_a,
                    group_id="grp:child",
                    group_kind="team",
                    display_name="Child",
                )
            assert tok_parent is not None and tok_child is not None

            # Pure-Python naive reference oracle tracking full version & membership histories
            actors_list = ("actor:maya", "actor:priya", "actor:daniel", "actor:ext_claire")
            entity_history: dict[str, list[tuple[int, int, datetime, tuple[int, ...], bool]]] = {}
            group_history: list[tuple[int, datetime, str, str, str, bool]] = []
            current_ver: dict[str, int] = {}
            seq = 0

            # Step 1: link grp:child inside grp:parent
            seq += 1
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid_a,
                    command_id=f"orc-{seq}",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=seq - 1,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "grp:parent", "grp:child", "group", is_active=True, available_at=T1200
                        ),
                    ),
                    events=(EventSpec("linked", ("grp:parent",)),),
                ),
            )
            group_history.append((seq, T1200, "grp:parent", "grp:child", "group", True))

            acl_choices: list[tuple[int, ...]] = [
                (INTERNAL_TOKEN_ID,),
                (toks_a["actor:priya"],),
                (toks_a["actor:maya"], toks_a["actor:ext_claire"]),
                (tok_parent,),
                (tok_child,),
            ]
            entity_pool = [f"doc:r_{i}" for i in range(6)]
            slice_times = [T1200 + timedelta(minutes=10 * m) for m in range(1, 16)]

            for step_idx in range(15):
                seq += 1
                avail_t = slice_times[step_idx]
                if step_idx % 3 == 0:
                    # Toggle random actor membership in grp:child or grp:parent
                    act = rng.choice(["actor:maya", "actor:priya", "actor:daniel"])
                    grp = rng.choice(["grp:child", "grp:parent"])
                    active = rng.choice([True, False])
                    commit_command(
                        conn,
                        KernelCommand(
                            company_id=wid_a,
                            command_id=f"orc-{seq}",
                            worker_epoch=1,
                            actor_id="actor:helena",
                            actor_kind="internal",
                            origin_kind="seed",
                            observed_seq=seq - 1,
                            occurred_at=avail_t,
                            tool_name="seed",
                            expected_versions={},
                            group_membership_writes=(
                                GroupMembershipWrite(
                                    grp, act, "actor", is_active=active, available_at=avail_t
                                ),
                            ),
                            events=(EventSpec("gmw", (grp,)),),
                        ),
                    )
                    group_history.append((seq, avail_t, grp, act, "actor", active))
                else:
                    eid = rng.choice(entity_pool)
                    prev_v = current_ver.get(eid, 0)
                    is_del = prev_v > 0 and rng.random() < 0.2
                    acl = rng.choice(acl_choices)
                    commit_command(
                        conn,
                        KernelCommand(
                            company_id=wid_a,
                            command_id=f"orc-{seq}",
                            worker_epoch=1,
                            actor_id="actor:helena",
                            actor_kind="internal",
                            origin_kind="seed",
                            observed_seq=seq - 1,
                            occurred_at=avail_t,
                            tool_name="seed",
                            expected_versions={eid: prev_v},
                            entity_writes=(
                                EntityWrite(
                                    eid,
                                    "document",
                                    f"Oracle {eid} v{prev_v + 1}",
                                    ""
                                    if is_del
                                    else f"oracle_token_xyz payload {eid} v{prev_v + 1}",
                                    acl,
                                    avail_t,
                                    is_deleted=is_del,
                                ),
                            ),
                            events=(EventSpec("mut", (eid,)),),
                        ),
                    )
                    current_ver[eid] = prev_v + 1
                    entity_history.setdefault(eid, []).append(
                        (seq, prev_v + 1, avail_t, acl, is_del)
                    )

            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid_a)
            retriever = PgHybridRetriever(embedding_provider=emb, allow_cache_write=False)

            def _oracle_expected(principal: str, snap_s: int, as_of_t: datetime) -> dict[str, int]:
                # 1. Resolve principal tokens at (snap_s, as_of_t)
                ptoks: set[int] = {toks_a[principal]}
                if principal != "actor:ext_claire":
                    ptoks.add(INTERNAL_TOKEN_ID)
                latest_gm: dict[tuple[str, str], tuple[int, str, bool]] = {}
                for gseq, gavail, grp, mem, mkind, gact in group_history:
                    if gseq <= snap_s and gavail <= as_of_t:
                        prev = latest_gm.get((grp, mem))
                        if prev is None or gseq > prev[0]:
                            latest_gm[(grp, mem)] = (gseq, mkind, gact)
                active_groups = {
                    grp
                    for (grp, mem), (_s, mkind, gact) in latest_gm.items()
                    if gact and mkind == "actor" and mem == principal
                }
                # Transitive parent expansion
                changed = True
                while changed:
                    changed = False
                    for (p_grp, c_mem), (_s, mkind, gact) in latest_gm.items():
                        if (
                            gact
                            and mkind == "group"
                            and c_mem in active_groups
                            and p_grp not in active_groups
                        ):
                            active_groups.add(p_grp)
                            changed = True
                if "grp:parent" in active_groups:
                    ptoks.add(tok_parent)
                if "grp:child" in active_groups:
                    ptoks.add(tok_child)

                # 2. Lock latest version at (snap_s, as_of_t) FIRST, then check delete + ACL
                expected: dict[str, int] = {}
                for eid, hist in entity_history.items():
                    eligible = [h for h in hist if h[0] <= snap_s and h[2] <= as_of_t]
                    if not eligible:
                        continue
                    _s, ver, _av, acl, is_del = max(eligible, key=lambda item: item[1])
                    if not is_del and (ptoks & set(acl)):
                        expected[eid] = ver
                return expected

            # Verify 12 diverse (principal, snapshot_seq, as_of) slices against reference oracle!
            probe_slices = [
                (rng.choice(actors_list), rng.randint(1, seq), rng.choice(slice_times))
                for _ in range(12)
            ]
            for principal, snap_s, as_of_t in probe_slices:
                expected = _oracle_expected(principal, snap_s, as_of_t)
                obs = observe(
                    conn,
                    company_id=wid_a,
                    principal_id=principal,
                    snapshot_seq=snap_s,
                    as_of=as_of_t,
                )
                assert {r.entity_id: r.version for r in obs.records} == expected

                sres = retriever.search(
                    conn,
                    RetrievalQuery(
                        wid_a,
                        principal,
                        snap_s,
                        as_of_t,
                        "oracle_token_xyz",
                        limit=20,
                        enable_vector=True,
                    ),
                )
                # Zero cross-company bleed from same-partition Company B AND exact oracle parity!
                assert {h.entity_id: h.version for h in sres.hits} == expected
    finally:
        company_purger(wid_b)
        company_purger(wid_a)


@pytest.mark.pg_integration
def test_paradedb_adversarial_cjk_unclosed_quotes_metacharacters_and_utf8_char_spans(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Adversarial ParadeDB queries (CJK, unclosed quotes, metachars, long query, UTF-8 spans)."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            utf8_body = (
                ("中文财务合规前置条款，详细说明审批流程与预算口径。" * 12)
                + "关键条款：查询合同 HP-2601 的审批 🚀 金额 ¥145,000 已核验。"
                + ("补充说明含多字节符号与标点。" * 10)
            )
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="utf8-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:cjk": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:cjk",
                            "document",
                            "合同 HP-2601 审批单",
                            utf8_body,
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                            chunk_size_chars=180,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:cjk",)),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)
            retriever = PgHybridRetriever(embedding_provider=emb, allow_cache_write=False)

            # 1. CJK + hyphenated code recalls doc:cjk with exact Python char_start:char_end span!
            res_cjk = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 1, T1300, "查询合同 HP-2601 的审批")
            )
            assert [h.entity_id for h in res_cjk.hits] == ["doc:cjk"]
            hit = res_cjk.hits[0]
            sliced = utf8_body[hit.at.char_start : hit.at.char_end]
            assert len(sliced) > 0
            assert "HP-2601" in hit.summary_snippet or "HP-2601" in sliced

            # 2. Unclosed double quote -> zero crash, still hits HP-2601
            res_unclosed = retriever.search(
                conn, RetrievalQuery(wid, "actor:maya", 1, T1300, 'check "HP-2601')
            )
            assert [h.entity_id for h in res_unclosed.hits] == ["doc:cjk"]

            # 3. Tantivy / SQL metacharacters -> zero SQL/Tantivy syntax error
            res_meta = retriever.search(
                conn,
                RetrievalQuery(
                    wid, "actor:maya", 1, T1300, "foo:bar AND (baz OR *) [1 TO 9] \\ ';"
                ),
            )
            assert isinstance(res_meta.hits, tuple)

            # 4. Long multi-paragraph query -> zero crash
            long_q = ("合同审批预算条款 " * 30) + "HP-2601"
            res_long = retriever.search(conn, RetrievalQuery(wid, "actor:maya", 1, T1300, long_q))
            assert [h.entity_id for h in res_long.hits] == ["doc:cjk"]
    finally:
        company_purger(wid)
