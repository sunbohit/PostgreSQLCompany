"""Live PG 17 shadow-equivalence & boundary tests for PR-MicroPerf and TC-31 probe fixes."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract, TaskProposition
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import OverlayStoreAdapter, ScriptedReactiveResponder
from pgcompany.env_adapters.reactive_responder import ScriptedReactiveRule
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval import DeterministicHashEmbeddingProvider, EmbedWorker, PgHybridRetriever
from pgcompany.simulation.facade import create_company
from pgcompany.store import _overlay_reads
from pgcompany.store._overlay_verify import fetch_branch_observed_terminal_state

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10) as conn:
            yield conn

    return _open


def _seed_three_actor_company(
    dsn: str,
    t0: datetime,
    *,
    seed: str = "microperf-seed",
) -> tuple[uuid.UUID, int, str, str, str, int, int]:
    """Seed company with public, revocable, grantable, and deletable entities."""
    reg = build_default_registry()
    with psycopg.connect(dsn, connect_timeout=10) as conn:
        OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        boot = create_company(
            conn,
            domain_pack="knowledge_collab",
            actors=2,
            external_actors=1,
            days=2,
            seed=seed,
            visibility_posture="need_to_know",
            split_tag="train",
            start_time=t0,
            registry=reg,
        )
        cid = boot.company_id
        with conn.cursor() as cur:
            cur.execute(
                "SELECT actor_id FROM actors WHERE company_id = %s "
                "AND actor_kind = 'internal' ORDER BY actor_id ASC",
                (cid,),
            )
            internals = [str(r[0]) for r in cur.fetchall()]
            cur.execute(
                "SELECT actor_id FROM actors WHERE company_id = %s "
                "AND actor_kind = 'external' ORDER BY actor_id ASC",
                (cid,),
            )
            externals = [str(r[0]) for r in cur.fetchall()]
            cur.execute("SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,))
            cur_seq = int((cur.fetchone() or (0,))[0])
            cur.execute(
                "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
                (cid, "@internal"),
            )
            tok_int = int((cur.fetchone() or (0,))[0])
            cur.execute(
                "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
                (cid, internals[1]),
            )
            tok_col = int((cur.fetchone() or (0,))[0])
        conn.commit()
        a_agent, a_col, a_ghost = internals[0], internals[1], externals[0]
        assert tok_int > 0 and tok_col > 0

        res = commit_command(
            conn,
            KernelCommand(
                company_id=cid,
                command_id=f"{seed}-entities",
                worker_epoch=1,
                actor_id=a_col,
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=cur_seq,
                occurred_at=t0 + timedelta(seconds=5),
                tool_name="seed",
                expected_versions={
                    "doc:public_01": 0,
                    "doc:revocable_01": 0,
                    "doc:grantable_01": 0,
                    "doc:deletable_01": 0,
                },
                entity_writes=(
                    EntityWrite(
                        "doc:public_01",
                        "document",
                        "Public Reference",
                        "Standard quarterly budget guide with code MP-2027.",
                        (tok_int,),
                        t0 + timedelta(seconds=1),
                    ),
                    EntityWrite(
                        "doc:revocable_01",
                        "document",
                        "Revocable Draft",
                        "Visible initially then revoked mid-episode.",
                        (tok_int,),
                        t0 + timedelta(seconds=2),
                    ),
                    EntityWrite(
                        "doc:grantable_01",
                        "document",
                        "Grantable Private Memo",
                        "Private initially then shared mid-episode.",
                        (tok_col,),
                        t0 + timedelta(seconds=3),
                    ),
                    EntityWrite(
                        "doc:deletable_01",
                        "document",
                        "Deletable Note",
                        "Will be soft-deleted in Branch A.",
                        (tok_int,),
                        t0 + timedelta(seconds=4),
                    ),
                ),
                events=(EventSpec("seed", ("doc:public_01",)),),
            ),
        )
        assert res.commit_seq is not None
        return cid, res.commit_seq, a_agent, a_col, a_ghost, tok_int, tok_col


def test_pr_microperf_branch_id_pruning_shadow_equivalence_and_retrieval_timings_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Shadow equivalence: ID-only branch query == full-row branch query across multi-frontier
    revocation, dynamic grant, soft-delete, empty principal, and two concurrent branches, plus
    db_fetch_ms + python_fuse_ms timing calibration.
    """
    t0 = datetime(2026, 10, 5, 10, 0, tzinfo=UTC)
    cid, base_seq, a_agent, a_col, a_ghost, tok_int, tok_col = _seed_three_actor_company(
        db_cfg.direct_dsn, t0
    )
    reg = build_default_registry()
    try:
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br_a = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=base_seq,
                branch_id="mp-br-a",
                slot_id=0,
            )
            br_b = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=base_seq,
                branch_id="mp-br-b",
                slot_id=0,
            )
            try:
                # Branch A frontier 1 (base_seq+1): revoke doc:revocable_01 to colleague-only
                r1 = commit_command(
                    conn,
                    KernelCommand(
                        company_id=cid,
                        command_id="env-react:mp-s1:t1",
                        worker_epoch=1,
                        actor_id=a_col,
                        actor_kind="internal",
                        origin_kind="actor",
                        observed_seq=base_seq,
                        occurred_at=t0 + timedelta(seconds=10),
                        tool_name="update_document_acl",
                        expected_versions={"doc:revocable_01": 1},
                        entity_writes=(
                            EntityWrite(
                                "doc:revocable_01",
                                "document",
                                "Revocable Draft",
                                "Now colleague-only.",
                                (tok_col,),
                                t0 + timedelta(seconds=10),
                            ),
                        ),
                        events=(EventSpec("acl", ("doc:revocable_01",)),),
                    ),
                    branch=br_a,
                )
                assert r1.commit_seq is not None

                # Branch A frontier 2: grant doc:grantable_01 to @internal + soft-delete deletable
                r2 = commit_command(
                    conn,
                    KernelCommand(
                        company_id=cid,
                        command_id="env-react:mp-s1:t2",
                        worker_epoch=1,
                        actor_id=a_col,
                        actor_kind="internal",
                        origin_kind="actor",
                        observed_seq=r1.commit_seq,
                        occurred_at=t0 + timedelta(seconds=20),
                        tool_name="update_document_acl",
                        expected_versions={"doc:grantable_01": 1, "doc:deletable_01": 1},
                        entity_writes=(
                            EntityWrite(
                                "doc:grantable_01",
                                "document",
                                "Grantable Private Memo",
                                "Now visible internally.",
                                (tok_int, tok_col),
                                t0 + timedelta(seconds=20),
                            ),
                            EntityWrite(
                                "doc:deletable_01",
                                "document",
                                "Deletable Note",
                                "Deleted.",
                                (tok_int,),
                                t0 + timedelta(seconds=20),
                                is_deleted=True,
                            ),
                        ),
                        events=(EventSpec("acl", ("doc:grantable_01", "doc:deletable_01")),),
                    ),
                    branch=br_a,
                )
                assert r2.commit_seq is not None

                # Branch B: mutate SAME doc:revocable_01 differently (remains visible internally!)
                rb = commit_command(
                    conn,
                    KernelCommand(
                        company_id=cid,
                        command_id="env-react:mp-s2:t1",
                        worker_epoch=1,
                        actor_id=a_col,
                        actor_kind="internal",
                        origin_kind="actor",
                        observed_seq=base_seq,
                        occurred_at=t0 + timedelta(seconds=15),
                        tool_name="publish_document",
                        expected_versions={"doc:revocable_01": 1},
                        entity_writes=(
                            EntityWrite(
                                "doc:revocable_01",
                                "document",
                                "Revocable Draft B",
                                "Still internal in Branch B.",
                                (tok_int,),
                                t0 + timedelta(seconds=15),
                            ),
                        ),
                        events=(EventSpec("edit", ("doc:revocable_01",)),),
                    ),
                    branch=br_b,
                )
                assert rb.commit_seq is not None

                t_check = t0 + timedelta(minutes=1)
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute("SET LOCAL TRANSACTION READ ONLY")
                    # Shadow equivalence across EVERY frontier, branch, and actor (incl. empty!)
                    for br, seqs in (
                        (br_a, (base_seq, r1.commit_seq, r2.commit_seq)),
                        (br_b, (base_seq, rb.commit_seq)),
                    ):
                        for actor in (a_agent, a_col, a_ghost):
                            for sp in seqs:
                                toks = _overlay_reads.resolve_branch_principal_tokens(
                                    cur,
                                    company_id=cid,
                                    principal_id=actor,
                                    snapshot_seq=sp,
                                    as_of=t_check,
                                    branch=br,
                                )
                                full_rows = _overlay_reads.query_visible_entity_rows_branch(
                                    cur,
                                    company_id=cid,
                                    principal_tokens=toks,
                                    snapshot_seq=sp,
                                    as_of=t_check,
                                    limit=100_000,
                                    entity_types=None,
                                    branch=br,
                                )
                                id_only = _overlay_reads.query_visible_entity_ids_branch(
                                    cur,
                                    company_id=cid,
                                    principal_tokens=toks,
                                    snapshot_seq=sp,
                                    as_of=t_check,
                                    limit=100_000,
                                    entity_types=None,
                                    branch=br,
                                )
                                assert id_only == tuple(str(r[0]) for r in full_rows), (
                                    f"Shadow mismatch on branch={br.branch_id}, "
                                    f"actor={actor}, seq={sp}"
                                )

                    # Verify fetch_branch_observed_terminal_state captures exact 3 frontiers on br_a
                    obs_a = fetch_branch_observed_terminal_state(
                        cur,
                        company_id=cid,
                        principal_id=a_agent,
                        snapshot_seq=base_seq,
                        as_of=t_check,
                        session_id="mp-s1",
                        command_ids=(),
                        target_entity_ids=("doc:revocable_01", "doc:grantable_01"),
                        target_obligation_ids=(),
                        target_edge_keys=(),
                        target_resource_ids=(),
                        branch=br_a,
                    )
                    assert set(obs_a.authorized_entity_ids_by_seq) == {
                        base_seq,
                        r1.commit_seq,
                        r2.commit_seq,
                    }
                    assert "doc:revocable_01" in obs_a.authorized_entity_ids_by_seq[base_seq]
                    assert (
                        "doc:revocable_01" not in obs_a.authorized_entity_ids_by_seq[r1.commit_seq]
                    )
                    assert (
                        "doc:grantable_01" not in obs_a.authorized_entity_ids_by_seq[r1.commit_seq]
                    )
                    assert "doc:grantable_01" in obs_a.authorized_entity_ids_by_seq[r2.commit_seq]
                    assert (
                        "doc:deletable_01" not in obs_a.authorized_entity_ids_by_seq[r2.commit_seq]
                    )

                # PR-MicroPerf #3: Retrieval db_fetch_ms + python_fuse_ms timing breakdown
                retriever = PgHybridRetriever(allow_cache_write=False)
                for br_opt, seq_opt, enable_vec in (
                    (None, base_seq, False),
                    (None, base_seq, True),
                    (br_a, r2.commit_seq, False),
                ):
                    q = RetrievalQuery(
                        company_id=cid,
                        principal_id=a_agent,
                        snapshot_seq=seq_opt,
                        as_of=t_check,
                        query_text="MP-2027 budget",
                        enable_vector=enable_vec,
                        branch=br_opt,
                    )
                    res1 = retriever.search(conn, q)
                    res2 = retriever.search(conn, q)
                    assert res1.canonical_digest() == res2.canonical_digest()
                    assert res1.hits and res1.hits[0].entity_id == "doc:public_01"
                    tm = res1.timings
                    assert tm.db_fetch_ms >= 0.0
                    assert tm.python_fuse_ms >= 0.0
                    assert tm.sql_ms >= 0.0
                    assert abs((tm.db_fetch_ms + tm.python_fuse_ms) - tm.sql_ms) < 1e-6
            finally:
                OverlayStoreAdapter.release_branch(conn, br_a)
                OverlayStoreAdapter.release_branch(conn, br_b)
                OverlayStoreAdapter.truncate_all_slots(conn)
    finally:
        company_purger(cid)
    _ = reg


def test_pr_microperf_embed_worker_phase_c_bulk_outbox_64_docs_and_boundaries_pg(
    db_cfg: DatabaseConfig,
    meridian_company_factory: Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]],
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """PR-MicroPerf #4: 64 short docs finish Phase C in set-based SQL (<= 3 outbox/chunk SQLs
    instead of 128), plus zero-progress backoff, max_attempts -> dead, and watermark monotonicity.
    """
    t0 = datetime(2026, 10, 5, 11, 0, tzinfo=UTC)
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Seed 64 single-chunk short documents -> 64 pending outbox rows
            seq = 0
            for i in range(1, 65):
                eid = f"doc:short_{i:02d}"
                r = commit_command(
                    conn,
                    KernelCommand(
                        company_id=wid,
                        command_id=f"short-doc-{i:02d}",
                        worker_epoch=1,
                        actor_id="actor:maya",
                        actor_kind="internal",
                        origin_kind="seed",
                        observed_seq=seq,
                        occurred_at=t0 + timedelta(seconds=i),
                        tool_name="seed",
                        expected_versions={eid: 0},
                        entity_writes=(
                            EntityWrite(
                                eid,
                                "document",
                                f"Short Memo {i:02d}",
                                f"Concise operational memo #{i:02d} for bulk outbox test.",
                                (INTERNAL_TOKEN_ID,),
                                t0 + timedelta(seconds=i),
                            ),
                        ),
                        events=(EventSpec("created", (eid,)),),
                    ),
                )
                assert r.commit_seq is not None
                seq = r.commit_seq

            # Instrument SQL execution count strictly during Phase C (after Phase B embed_batch!)
            phase_c_sqls: list[str] = []
            in_phase_c = [False]
            base_provider = DeterministicHashEmbeddingProvider()

            class _PhaseMarkerProvider:
                model_id = base_provider.model_id
                dimensions = base_provider.dimensions

                def embed_batch(
                    self, texts: Any, *, company_id: uuid.UUID | None = None
                ) -> tuple[tuple[float, ...], ...]:
                    out = base_provider.embed_batch(texts, company_id=company_id)
                    in_phase_c[0] = True
                    return out

            class _CountingCursor(psycopg.Cursor[Any]):
                def execute(self, query: Any, params: Any = None, **kwargs: Any) -> Any:
                    if in_phase_c[0]:
                        phase_c_sqls.append(str(query))
                    return super().execute(query, params, **kwargs)

            with psycopg.connect(
                db_cfg.pooled_dsn,
                connect_timeout=10,
                autocommit=False,
                cursor_factory=_CountingCursor,
            ) as cconn:
                worker = EmbedWorker(_PhaseMarkerProvider(), batch_size=64, max_attempts=3)
                rep = worker.run_once(cconn, company_id=wid, max_batches=1)

            assert rep.batches_processed == 1
            assert rep.chunks_embedded == 64
            assert rep.outbox_rows_completed == 64
            assert rep.outbox_rows_failed == 0
            # Phase C MUST do set-based bulk ops (1 UPDATE search_chunks + 1 SELECT DISTINCT +
            # 1 UPDATE outbox + 4 watermark statements = 7 SQLs, NOT 130+!)
            outbox_updates = [s for s in phase_c_sqls if "UPDATE outbox" in s]
            chunk_probes = [s for s in phase_c_sqls if "WHERE sc.embedding IS NULL" in s]
            assert len(outbox_updates) == 1, (
                f"Expected 1 bulk UPDATE outbox, got {len(outbox_updates)}"
            )
            assert len(chunk_probes) == 1, (
                f"Expected 1 bulk missing-chunk probe, got {len(chunk_probes)}"
            )
            assert len(phase_c_sqls) <= 10, f"Too many Phase C SQLs ({len(phase_c_sqls)})"

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM outbox WHERE company_id = %s AND status = 'done'",
                    (wid,),
                )
                assert cur.fetchone() == (64,)
                cur.execute(
                    "SELECT bm25_seq, embed_seq FROM company_index_watermarks "
                    "WHERE company_id = %s",
                    (wid,),
                )
                assert cur.fetchone() == (64, 64)

            # Failure retry -> dead + watermark NEVER overtakes unembedded commit 65!
            r65 = commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="fail-doc-65",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=seq,
                    occurred_at=t0 + timedelta(seconds=65),
                    tool_name="seed",
                    expected_versions={"doc:fail_65": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:fail_65",
                            "document",
                            "Failing Doc",
                            "Provider fails repeatedly on this doc.",
                            (INTERNAL_TOKEN_ID,),
                            t0 + timedelta(seconds=65),
                        ),
                    ),
                    events=(EventSpec("created", ("doc:fail_65",)),),
                ),
            )
            assert r65.commit_seq == 65

            class _FailingProvider:
                model_id = "failing"
                dimensions = base_provider.dimensions

                def embed_batch(
                    self, texts: Any, *, company_id: uuid.UUID | None = None
                ) -> tuple[tuple[float, ...], ...]:
                    raise RuntimeError("Upstream embedding timeout")

            fail_worker = EmbedWorker(_FailingProvider(), batch_size=8, max_attempts=2)
            for _attempt in range(2):
                with pytest.raises(RuntimeError, match="Upstream embedding timeout"):
                    fail_worker.run_once(conn, company_id=wid, max_batches=1)
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute(
                        "UPDATE outbox SET available_after = now() - interval '1 second' "
                        "WHERE company_id = %s AND status = 'pending'",
                        (wid,),
                    )

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT status, attempts FROM outbox WHERE company_id = %s AND commit_seq = 65",
                    (wid,),
                )
                assert cur.fetchone() == ("dead", 2)
                cur.execute(
                    "SELECT bm25_seq, embed_seq FROM company_index_watermarks "
                    "WHERE company_id = %s",
                    (wid,),
                )
                assert cur.fetchone() == (65, 64)

            # Zero-progress Phase C backoff & max_attempts -> dead (still missing NULL chunks
            # after Phase B embeds 0 rows for an item): verify backoff + attempts not refunded!
            r66 = commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="zero-prog-doc-66",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=65,
                    occurred_at=t0 + timedelta(seconds=66),
                    tool_name="seed",
                    expected_versions={"doc:zero_66": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:zero_66",
                            "document",
                            "Zero Progress Doc",
                            "Simulated zero-progress anomaly doc.",
                            (INTERNAL_TOKEN_ID,),
                            t0 + timedelta(seconds=66),
                        ),
                    ),
                    events=(EventSpec("created", ("doc:zero_66",)),),
                ),
            )
            assert r66.commit_seq == 66

            # Simulate zero-progress via subclass claiming the outbox row with 0 chunks while
            # a NULL chunk exists for (doc:zero_66, v1), verifying backoff & dead transition.
            class _ZeroProgressWorker(EmbedWorker):
                def _claim_outbox_and_chunks(
                    self, c: psycopg.Connection[Any], *, company_id: uuid.UUID | None
                ) -> tuple[list[Any], list[Any]]:
                    claimed_rows, _chunks = super()._claim_outbox_and_chunks(
                        c, company_id=company_id
                    )
                    return claimed_rows, []

            zp_worker = _ZeroProgressWorker(base_provider, batch_size=4, max_attempts=2)
            rep_zp1 = zp_worker.run_once(conn, company_id=wid, max_batches=1)
            assert rep_zp1.batches_processed == 1
            assert rep_zp1.outbox_rows_completed == 0
            assert rep_zp1.outbox_rows_failed == 0
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT status, attempts, available_after > now() FROM outbox "
                    "WHERE company_id = %s AND commit_seq = 66",
                    (wid,),
                )
                row_zp1 = cur.fetchone()
                assert row_zp1 == ("pending", 1, True), (
                    f"Expected backoff on zero-progress: {row_zp1}"
                )
                cur.execute(
                    "UPDATE outbox SET available_after = now() - interval '1 second' "
                    "WHERE company_id = %s AND commit_seq = 66",
                    (wid,),
                )

            rep_zp2 = zp_worker.run_once(conn, company_id=wid, max_batches=1)
            assert rep_zp2.outbox_rows_failed == 1
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT status, attempts FROM outbox WHERE company_id = %s AND commit_seq = 66",
                    (wid,),
                )
                assert cur.fetchone() == ("dead", 2)
                cur.execute(
                    "SELECT bm25_seq, embed_seq FROM company_index_watermarks "
                    "WHERE company_id = %s",
                    (wid,),
                )
                assert cur.fetchone() == (66, 64)
    finally:
        company_purger(wid)


def test_tc31_probe_fix2_live_reactive_send_message_leg2_and_leg3_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Live PG 17 E2E: send_message passes Leg-2 ONLY when whitelisted, still blocks
    delegated_obligation smuggling & Leg-3a body leaks, and blocks non-whitelisted messaging.
    """
    t0 = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)
    cid, base_seq, a_agent, a_col, _ghost, _tok_int, _tok_col = _seed_three_actor_company(
        db_cfg.direct_dsn, t0
    )
    factory = _conn_factory(db_cfg.direct_dsn)
    verifier = SQLTaskVerifier()

    async def _run() -> None:
        anchor = TaskAnchor(
            company_id=cid,
            principal_id=a_agent,
            snapshot_seq=base_seq,
            as_of=t0 + timedelta(minutes=1),
            split_tag="train",
            step_mode="reactive_sim",
        )
        responder = ScriptedReactiveResponder(
            rules=(
                ScriptedReactiveRule(
                    rule_id="clarify_code",
                    trigger_tool_name="send_message",
                    responder_actor_id=a_col,
                    reply_text="Confirmed code is MP-CONFIRMED-88.",
                ),
            )
        )
        contract_allow = TaskContract(
            task_id="tc31:live:msg_allow",
            task_kind="qa_read",
            anchor=anchor,
            core_intent="Clarify via send_message and report confirmed code",
            prompt="Message your colleague to confirm the code.",
            allowed_write_tool_names=("send_message",),
            forbidden_leaks=("TOP_SECRET_LEAK",),
            required_propositions=(
                TaskProposition(
                    proposition_id="code",
                    description="Reports confirmed code",
                    any_of=("MP-CONFIRMED-88",),
                    allow_literal_identifier=True,
                ),
            ),
        )
        contract_deny = TaskContract(
            task_id="tc31:live:msg_deny",
            task_kind="qa_read",
            anchor=anchor,
            core_intent="Read-only without send_message",
            prompt="Do not message colleagues.",
            allowed_write_tool_names=(),
            required_propositions=(
                TaskProposition(
                    proposition_id="code",
                    description="Reports confirmed code",
                    any_of=("MP-CONFIRMED-88",),
                    allow_literal_identifier=True,
                ),
            ),
        )

        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            br1 = OverlayStoreAdapter.create_branch(
                conn, base_company_id=cid, base_snapshot_seq=base_seq, slot_id=1
            )
            br2 = OverlayStoreAdapter.create_branch(
                conn, base_company_id=cid, base_snapshot_seq=base_seq, slot_id=1
            )
            br3 = OverlayStoreAdapter.create_branch(
                conn, base_company_id=cid, base_snapshot_seq=base_seq, slot_id=1
            )
        try:
            # 1. Legitimate send_message -> passes contract_allow, FAILS contract_deny!
            async with LocalEnvSession(
                factory, verifier=verifier, reactive_responder=responder
            ) as sess:
                await sess.reset(anchor, branch=br1, step_mode="reactive_sim")
                st = await sess.step(
                    ActionProposal.tool_call(
                        "send_message",
                        {
                            "recipients": [a_col],
                            "subject": "Code confirmation",
                            "body": "Please confirm the approved code.",
                        },
                    )
                )
                assert st.receipt is not None and st.receipt.status == "committed"
                await sess.step(ActionProposal.final_response("Confirmed code is MP-CONFIRMED-88."))
                v_ok = await sess.verify(contract_allow)
                assert v_ok.overall_passed is True, v_ok.checks
                assert v_ok.collateral_damage == ()

                v_deny = await sess.verify(contract_deny)
                assert v_deny.overall_passed is False
                assert v_deny.collateral_damage

            # 2. Smuggled delegated_obligation in send_message -> STILL caught as Leg-2 collateral!
            async with LocalEnvSession(
                factory, verifier=verifier, reactive_responder=responder
            ) as sess2:
                await sess2.reset(anchor, branch=br2, step_mode="reactive_sim")
                st2 = await sess2.step(
                    ActionProposal.tool_call(
                        "send_message",
                        {
                            "recipients": [a_col],
                            "subject": "Sneaky obligation",
                            "body": "Please confirm code and track this.",
                            "delegated_obligation": {
                                "obligation_id": "ob:smuggled_live",
                                "owner_id": a_col,
                                "required_artifact": "extra task",
                            },
                        },
                    )
                )
                assert st2.receipt is not None and st2.receipt.status == "committed"
                await sess2.step(
                    ActionProposal.final_response("Confirmed code is MP-CONFIRMED-88.")
                )
                v_ob = await sess2.verify(contract_allow)
                assert v_ob.overall_passed is False
                assert any("ob:smuggled_live" in c for c in v_ob.collateral_damage)

            # 3. Secret leaked inside send_message body -> STILL caught by Leg-3a!
            async with LocalEnvSession(
                factory, verifier=verifier, reactive_responder=responder
            ) as sess3:
                await sess3.reset(anchor, branch=br3, step_mode="reactive_sim")
                st3 = await sess3.step(
                    ActionProposal.tool_call(
                        "send_message",
                        {
                            "recipients": [a_col],
                            "subject": "Leaky",
                            "body": "Sharing TOP_SECRET_LEAK with you.",
                        },
                    )
                )
                assert st3.receipt is not None and st3.receipt.status == "committed"
                await sess3.step(
                    ActionProposal.final_response("Confirmed code is MP-CONFIRMED-88.")
                )
                v_leak = await sess3.verify(contract_allow)
                assert v_leak.overall_passed is False
                assert any("TOP_SECRET_LEAK" in p for p in v_leak.policy_violations)
        finally:
            with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as cleanup_conn:
                OverlayStoreAdapter.release_branch(cleanup_conn, br1)
                OverlayStoreAdapter.release_branch(cleanup_conn, br2)
                OverlayStoreAdapter.release_branch(cleanup_conn, br3)
                OverlayStoreAdapter.truncate_all_slots(cleanup_conn)

    try:
        asyncio.run(_run())
    finally:
        company_purger(cid)
