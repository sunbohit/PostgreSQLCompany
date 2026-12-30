"""PG 17 integration tests for TC-17 logical snapshots & zero-copy counterfactual fork."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.tools import ERR_RESERVATION_CONFLICT, ToolCallRequest
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe
from pgcompany.store.cas import LocalCASStore
from pgcompany.store.snapshot_fork import (
    CompanyNotFoundError,
    MissingBlobReferenceError,
    SnapshotForkError,
    create_logical_snapshot,
    fork_company,
    list_company_snapshots,
)

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
T1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
T1600 = datetime(2026, 9, 15, 16, 0, tzinfo=UTC)


def _cas_dir_total_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def _cleanup_blobs(db_cfg: DatabaseConfig, digests: list[str]) -> None:
    if not digests:
        return
    with (
        psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=False) as conn,
        conn.transaction(),
        conn.cursor() as cur,
    ):
        cur.execute("DELETE FROM blob_objects WHERE binary_sha256 = ANY(%s)", (digests,))


@pytest.mark.pg_integration
def test_10k_entities_and_50mb_cas_logical_snapshot_under_50ms_and_zero_copy_fork(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Acceptance #2: 10,000 entities + 50 MiB CAS -> snapshot < 50 ms & fork copies 0 bytes."""
    cas = LocalCASStore(tmp_path / "cas")
    parent_wid = uuid.uuid4()
    child_wid: uuid.UUID | None = None
    created_shas: list[str] = []

    try:
        # 1. Write 5 distinct 10 MiB blobs (= 50 MiB total) into LocalCASStore & blob_objects
        with (
            psycopg.connect(db_cfg.pooled_dsn, connect_timeout=15, autocommit=False) as conn,
            conn.transaction(),
        ):
            for idx in range(5):
                # Fast distinct 10 MiB payload without slow random generation
                header = f"PGCOMPANY-TC17-BLOB-{idx}-".encode()
                payload = header + bytes([idx + 1]) * (10 * 1024 * 1024 - len(header))
                stored = cas.put_bytes(conn, payload, mime_type="application/octet-stream")
                assert stored.ref_count == 1
                created_shas.append(stored.binary_sha256)

        bytes_before = _cas_dir_total_bytes(cas.root)
        blobs_before = cas.count_physical_blobs()
        assert bytes_before == 50 * 1024 * 1024
        assert blobs_before == 5

        # 2. Seed 10,000 entities + 10,000 search_chunks referencing the 50 MiB CAS blobs
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=15, autocommit=False) as aconn,
            aconn.transaction(),
            aconn.cursor() as cur,
        ):
            cur.execute(
                """
                INSERT INTO companies (
                    company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, current_commit_seq, sim_clock, horizon_end,
                    schema_version, policy_version, config_json
                ) VALUES (
                    %s, 'Scale Bench Org', 'knowledge_collab', '0.1.0', 'running',
                    1, 10000, %s, %s, 'v1', 'v1', '{}'::jsonb
                )
                """,
                (parent_wid, T1400, T1400 + timedelta(days=7)),
            )
            cur.execute(
                """
                INSERT INTO entity_versions (
                    company_id, entity_id, version, entity_type, commit_seq,
                    occurred_at, available_at, acl_tokens, origin_kind,
                    actor_id, actor_kind, title, body_text, binary_sha256,
                    content_sha256, command_id
                )
                SELECT
                    %s,
                    'doc:scale-' || gs,
                    1,
                    'document',
                    gs,
                    %s,
                    %s,
                    ARRAY[1]::int4[],
                    'seed',
                    'actor:maya',
                    'internal',
                    'Doc ' || gs,
                    'Scale benchmark document body ' || gs,
                    CASE WHEN gs <= 5 THEN (%s::char(64)[])[gs] ELSE NULL END,
                    md5('scale-' || gs) || md5('scale-' || gs),
                    'cmd-scale-' || gs
                  FROM generate_series(1, 10000) AS gs
                """,
                (parent_wid, T1400, T1400, created_shas),
            )
            cur.execute(
                """
                INSERT INTO search_chunks (
                    company_id, entity_id, version, chunk_ordinal, entity_type,
                    owner_actor_id, commit_seq, available_at, acl_tokens,
                    char_start, char_end, title_text, chunk_text
                )
                SELECT
                    %s,
                    'doc:scale-' || gs,
                    1,
                    0,
                    'document',
                    'actor:maya',
                    gs,
                    %s,
                    ARRAY[1]::int4[],
                    0,
                    32,
                    'Doc ' || gs,
                    'Scale benchmark document body ' || gs
                  FROM generate_series(1, 10000) AS gs
                """,
                (parent_wid, T1400),
            )
            cur.execute(
                """
                INSERT INTO company_index_watermarks (company_id, bm25_seq, embed_seq, updated_at)
                VALUES (%s, 10000, 0, now())
                """,
                (parent_wid,),
            )

        # 3. Logical Snapshot on 10,000-entity + 50 MiB CAS company MUST have p50 < 50 ms!
        # Take median of 3 snapshots after a connection warm-up so transient CI WAL checkpoints
        # never cause a single cold-call flake while strictly preserving the < 50 ms O(1) SLA.
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=15, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT 1")
            snap_samples_ms: list[float] = []
            snap = None
            for _ in range(3):
                t_snap_0 = time.perf_counter()
                snap = create_logical_snapshot(conn, company_id=parent_wid, snapshot_kind="manual")
                snap_samples_ms.append((time.perf_counter() - t_snap_0) * 1000.0)
                assert snap.snapshot_seq == 10_000
            assert snap is not None
            median_snap_ms = sorted(snap_samples_ms)[1]
            assert median_snap_ms < 50.0, (
                f"Logical snapshot median took {median_snap_ms:.2f} ms "
                f"(samples={snap_samples_ms}, expected p50 < 50 ms)"
            )

            # 4. Zero-copy counterfactual Fork from logical snapshot!
            fork_res = fork_company(conn, snapshot_id=snap.snapshot_id)
            child_wid = fork_res.child_company_id

            assert fork_res.parent_company_id == parent_wid
            assert fork_res.fork_snapshot_seq == 10_000
            assert fork_res.copied_entity_versions == 10_000
            assert fork_res.copied_search_chunks == 10_000
            assert fork_res.shared_blob_count == 5
            assert fork_res.shared_blob_refs_added == 5
            assert fork_res.shared_blob_bytes == 50 * 1024 * 1024

            # Physical CAS disk delta MUST BE STRICTLY 0 BYTES!
            assert _cas_dir_total_bytes(cas.root) - bytes_before == 0
            assert cas.count_physical_blobs() == blobs_before

            # Every shared blob's ref_count incremented cleanly 1 -> 2
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT ref_count FROM blob_objects WHERE binary_sha256 = ANY(%s)",
                    (created_shas,),
                )
                assert [int(r[0]) for r in cur.fetchall()] == [2, 2, 2, 2, 2]

            snaps = list_company_snapshots(conn, company_id=parent_wid)
            assert [s.snapshot_kind for s in snaps] == ["manual", "manual", "manual", "pre_fork"]
    finally:
        if child_wid is not None:
            company_purger(child_wid)
        company_purger(parent_wid)
        _cleanup_blobs(db_cfg, created_shas)


@pytest.mark.pg_integration
def test_historical_fork_isolation_group_rollback_obligation_rollback_and_parent_immutability(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #3: child contains ONLY <= fork_seq; child mutations never affect parent."""
    reg = build_default_registry()
    child_wid: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            parent_wid, _ = meridian_company_factory(conn)
            with conn.transaction(), conn.cursor() as cur:
                register_group_acl(
                    cur,
                    company_id=parent_wid,
                    group_id="channel:eng-secret",
                    group_kind="channel",
                    display_name="Eng Secret",
                )

            # seq=1: Helena joins channel:eng-secret
            execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "p-1",
                    1,
                    "actor:helena",
                    0,
                    T1200,
                    "manage_group_membership",
                    {"group_id": "channel:eng-secret", "member": "actor:helena", "action": "add"},
                ),
                registry=reg,
            )
            # seq=2: Helena posts channel message + delegates obligation to Maya
            execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "p-2",
                    1,
                    "actor:helena",
                    1,
                    T1300,
                    "send_message",
                    {
                        "message_id": "msg:secret_1",
                        "channel_id": "channel:eng-secret",
                        "body": "Secret channel note",
                        "delegated_obligation": {
                            "obligation_id": "ob:plan_v2",
                            "owner_id": "actor:maya",
                        },
                    },
                ),
                registry=reg,
            )
            # seq=3: Maya creates doc:plan v1 -> FORK POINT (seq=3)!
            execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "p-3",
                    1,
                    "actor:maya",
                    2,
                    T1300,
                    "publish_document",
                    {"entity_id": "doc:plan", "title": "Plan", "body": "Parent v1"},
                ),
                registry=reg,
            )

            # ---- POST-FORK PARENT COMMITS (seq=4, 5, 6) ----
            # seq=4: Maya joins channel:eng-secret AFTER fork point
            execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "p-4",
                    1,
                    "actor:helena",
                    3,
                    T1400,
                    "manage_group_membership",
                    {"group_id": "channel:eng-secret", "member": "actor:maya", "action": "add"},
                ),
                registry=reg,
            )
            # seq=5: Maya updates doc:plan to v2 & closes ob:plan_v2 in PARENT
            execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "p-5",
                    1,
                    "actor:maya",
                    4,
                    T1400,
                    "publish_document",
                    {
                        "entity_id": "doc:plan",
                        "title": "Plan",
                        "body": "Parent v2 after fork",
                        "close_obligation_id": "ob:plan_v2",
                    },
                ),
                registry=reg,
            )
            # seq=6: Brand new post-fork doc in PARENT
            execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "p-6",
                    1,
                    "actor:daniel",
                    5,
                    T1500,
                    "publish_document",
                    {"entity_id": "doc:post_fork_only", "title": "Later", "body": "Future"},
                ),
                registry=reg,
            )

            with conn.transaction():
                parent_obs_before = observe(
                    conn,
                    company_id=parent_wid,
                    principal_id="actor:maya",
                    snapshot_seq=6,
                    as_of=T1600,
                )
                parent_hist_before = observe(
                    conn,
                    company_id=parent_wid,
                    principal_id="actor:maya",
                    snapshot_seq=3,
                    as_of=T1300,
                )

            # Mark parent 'finished' to prove finished companies fork cleanly into runnable children
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'finished' WHERE company_id = %s",
                    (parent_wid,),
                )

            # Fork parent at historical seq=3
            fork_res = fork_company(conn, parent_company_id=parent_wid, fork_snapshot_seq=3)
            child_wid = fork_res.child_company_id

            # 1. Child has ONLY <= seq=3 facts: no doc:post_fork_only, doc:plan is v1,
            #    and Maya is NOT in channel:eng-secret (principal_token_sets rolled back!)
            child_maya_obs = observe(
                conn, company_id=child_wid, principal_id="actor:maya", snapshot_seq=3, as_of=T1600
            )
            assert [(r.entity_id, r.version, r.body_text) for r in child_maya_obs.records] == [
                ("doc:plan", 1, "Parent v1")
            ]

            # 2. ob:plan_v2 (closed at parent seq=5) is rolled back to state='open', witness=NULL!
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT state, witness_commit_seq
                      FROM obligations
                     WHERE company_id = %s AND obligation_id = 'ob:plan_v2'
                    """,
                    (child_wid,),
                )
                assert cur.fetchone() == ("open", None)

            # 3. Mutate doc:plan in CHILD -> commits at child seq=4 without touching PARENT!
            child_edit = execute_tool(
                conn,
                ToolCallRequest(
                    child_wid,
                    "child-cf-edit",
                    1,
                    "actor:maya",
                    3,
                    T1400,
                    "publish_document",
                    {
                        "entity_id": "doc:plan",
                        "title": "Plan",
                        "body": "Counterfactual child v2",
                        "close_obligation_id": "ob:plan_v2",
                    },
                ),
                registry=reg,
            )
            assert child_edit.status == "committed" and child_edit.commit_seq == 4

            parent_obs_after = observe(
                conn, company_id=parent_wid, principal_id="actor:maya", snapshot_seq=6, as_of=T1600
            )
            parent_hist_after = observe(
                conn, company_id=parent_wid, principal_id="actor:maya", snapshot_seq=3, as_of=T1300
            )
            assert canonical_json_bytes(parent_obs_after) == canonical_json_bytes(parent_obs_before)
            assert canonical_json_bytes(parent_hist_after) == canonical_json_bytes(
                parent_hist_before
            )
    finally:
        if child_wid is not None:
            company_purger(child_wid)


@pytest.mark.pg_integration
def test_concurrent_forks_zero_deadlock_and_snapshot_fork_error_guards(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Verify concurrent forks increment blob ref_count cleanly and invalid inputs fail closed."""
    cas = LocalCASStore(tmp_path / "cas-conc")
    fork_ids: list[uuid.UUID] = []
    shas: list[str] = []

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            parent_wid, _ = meridian_company_factory(conn)
            with conn.transaction():
                blob = cas.put_bytes(conn, b"B" * 80_000, mime_type="application/pdf")
                shas.append(blob.binary_sha256)

            commit_command(
                conn,
                KernelCommand(
                    company_id=parent_wid,
                    command_id="seed-blob-doc",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:pdf": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:pdf",
                            "document",
                            "Spec PDF",
                            "Attached",
                            (INTERNAL_TOKEN_ID,),
                            T1300,
                            binary_sha256=blob.binary_sha256,
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:pdf",)),),
                ),
            )

            # Error guards: missing company, future seq, missing snapshot
            with pytest.raises(CompanyNotFoundError):
                create_logical_snapshot(conn, company_id=uuid.uuid4())
            with pytest.raises(ValueError, match="future seq"):
                create_logical_snapshot(conn, company_id=parent_wid, snapshot_seq=99)
            with pytest.raises(CompanyNotFoundError):
                fork_company(conn, snapshot_id=uuid.uuid4())
            # Active READ COMMITTED outer txn fails closed rather than silently tearing snapshot
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT 1")
                with pytest.raises(SnapshotForkError, match="REPEATABLE READ"):
                    fork_company(conn, parent_company_id=parent_wid, fork_snapshot_seq=1)

        # Concurrent 2-thread forks referencing the exact same blob -> zero deadlocks, ref_count=3
        barrier = threading.Barrier(2)
        lock = threading.Lock()
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as tc:
                    barrier.wait()
                    res = fork_company(
                        tc,
                        parent_company_id=parent_wid,
                        fork_snapshot_seq=1,
                        record_pre_fork_snapshot=False,
                    )
                    with lock:
                        fork_ids.append(res.child_company_id)
            except BaseException as exc:  # pragma: no cover
                with lock:
                    errors.append(exc)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        assert errors == []
        assert len(fork_ids) == 2

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT ref_count FROM blob_objects WHERE binary_sha256 = %s",
                    (blob.binary_sha256,),
                )
                assert cur.fetchone() == (3,)

            # Missing blob_objects entry fails closed with MissingBlobReferenceError (full rollback)
            dangling_wid = uuid.uuid4()
            commit_command(
                conn,
                KernelCommand(
                    company_id=parent_wid,
                    command_id="seed-dangling",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1400,
                    tool_name="seed",
                    expected_versions={"doc:bad_blob": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:bad_blob",
                            "document",
                            "Broken",
                            "Missing blob",
                            (INTERNAL_TOKEN_ID,),
                            T1400,
                            binary_sha256="f" * 64,
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:bad_blob",)),),
                ),
            )
            with pytest.raises(MissingBlobReferenceError):
                fork_company(
                    conn,
                    parent_company_id=parent_wid,
                    fork_snapshot_seq=2,
                    child_company_id=dangling_wid,
                    record_pre_fork_snapshot=False,
                )
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM companies WHERE company_id = %s", (dangling_wid,))
                assert cur.fetchone() == (0,)
    finally:
        for fid in fork_ids:
            company_purger(fid)
        _cleanup_blobs(db_cfg, shas)


@pytest.mark.pg_integration
def test_fork_before_oncall_cancellation_restores_active_reservation_and_remaps_ids(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Forking before a post-fork cancel keeps child reservation active & cancellable in child."""
    from tests.integration.test_software_eng_pack_pg import _seed_software_eng_company

    reg = build_default_registry()
    t0800 = datetime(2026, 10, 1, 8, 0, tzinfo=UTC)
    t0900 = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
    t1600 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        parent_wid = _seed_software_eng_company(conn)
    child_wid: uuid.UUID | None = None

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # seq=1: schedule on-call shift [09:00, 16:00) for Alice
            s1 = execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "fk-oc-1",
                    1,
                    "actor:carol",
                    0,
                    t0800,
                    "schedule_oncall_shift",
                    {
                        "shift_id": "oncall:s1",
                        "rotation_id": "primary",
                        "assignee": "actor:alice",
                        "start_at": t0900.isoformat(),
                        "end_at": t1600.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert s1.status == "scheduled" and s1.commit_seq == 1

            # seq=2 (AFTER fork point): cancel on-call shift in PARENT
            c1 = execute_tool(
                conn,
                ToolCallRequest(
                    parent_wid,
                    "fk-oc-2",
                    1,
                    "actor:carol",
                    1,
                    t0800,
                    "cancel_oncall_shift",
                    {"shift_id": "oncall:s1", "reason": "Parent cancel"},
                ),
                registry=reg,
            )
            assert c1.status == "committed" and c1.commit_seq == 2

            # Fork parent at seq=1 (BEFORE cancellation!)
            res = fork_company(conn, parent_company_id=parent_wid, fork_snapshot_seq=1)
            child_wid = res.child_company_id

            # In child at seq=1, [09:00, 16:00) is STILL active -> overlapping booking rejected!
            ov = execute_tool(
                conn,
                ToolCallRequest(
                    child_wid,
                    "ch-oc-ov",
                    1,
                    "actor:carol",
                    1,
                    t0800,
                    "schedule_oncall_shift",
                    {
                        "rotation_id": "primary",
                        "assignee": "actor:bob",
                        "start_at": t0900.isoformat(),
                        "end_at": t1600.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert ov.status == "rejected" and ov.error_code == ERR_RESERVATION_CONFLICT

            # Cancelling oncall:s1 inside CHILD uses remapped reservation_ids and frees slot!
            ch_cancel = execute_tool(
                conn,
                ToolCallRequest(
                    child_wid,
                    "ch-oc-cancel",
                    1,
                    "actor:carol",
                    1,
                    t0800,
                    "cancel_oncall_shift",
                    {"shift_id": "oncall:s1", "reason": "Child cancel"},
                ),
                registry=reg,
            )
            assert ch_cancel.status == "committed" and ch_cancel.commit_seq == 2

            rebook = execute_tool(
                conn,
                ToolCallRequest(
                    child_wid,
                    "ch-oc-rebook",
                    1,
                    "actor:carol",
                    2,
                    t0800,
                    "schedule_oncall_shift",
                    {
                        "rotation_id": "primary",
                        "assignee": "actor:bob",
                        "start_at": t0900.isoformat(),
                        "end_at": t1600.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert rebook.status == "scheduled" and rebook.commit_seq == 3
    finally:
        if child_wid is not None:
            company_purger(child_wid)
        company_purger(parent_wid)
