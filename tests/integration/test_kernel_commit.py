"""Live PostgreSQL 17 integration tests for TC-06 five-in-one ACID Company Kernel commits."""

from __future__ import annotations

import os
import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg import sql
from tests.integration.conftest import purge_test_company

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    CommandConflictError,
    CommandReceipt,
    CompanyNotWritableError,
    EdgeWrite,
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
    OutboxWrite,
    ReservationConflictError,
    ReservationSpec,
    StaleEpochError,
    UnsupportedBranchError,
    VersionConflictError,
)
from pgcompany.kernel.commit import commit_command

_CREATED_COMPANIES: list[uuid.UUID] = []


@pytest.fixture(autouse=True)
def _purge_kernel_commit_companies() -> Iterator[None]:
    """Guarantee every company created in test_kernel_commit.py is purged on teardown."""
    _CREATED_COMPANIES.clear()
    try:
        yield
    finally:
        cfg = _db_config()
        for wid in list(_CREATED_COMPANIES):
            purge_test_company(cfg, wid)
        _CREATED_COMPANIES.clear()


def _db_config() -> DatabaseConfig:
    defaults = DatabaseConfig()
    return DatabaseConfig(
        direct_dsn=os.environ.get("PGCOMPANY_TEST_DIRECT_DSN", defaults.direct_dsn),
        pooled_dsn=os.environ.get("PGCOMPANY_TEST_POOLED_DSN", defaults.pooled_dsn),
    )


def _create_company(
    conn: psycopg.Connection[tuple[object, ...]],
    *,
    epoch: int = 1,
    lifecycle_state: str = "running",
) -> uuid.UUID:
    company_id = uuid.uuid4()
    now = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO companies (
                company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                current_epoch, sim_clock, horizon_end, schema_version, policy_version, config_json
            ) VALUES (
                %s, 'Northstar Advisory', 'knowledge_collab', '0.1.0', %s,
                %s, %s, %s, 'v1', 'v1', '{}'::jsonb
            )
            """,
            (company_id, lifecycle_state, epoch, now, now + timedelta(days=7)),
        )
    _CREATED_COMPANIES.append(company_id)
    return company_id


@pytest.mark.pg_integration
def test_five_in_one_commit_idempotent_retry_and_tampered_conflict() -> None:
    cfg = _db_config()
    t1 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    res_id = uuid.uuid4()

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        company_id = _create_company(conn)
        cmd = KernelCommand(
            company_id=company_id,
            command_id="cmd-meridian-001",
            worker_epoch=1,
            actor_id="actor:maya",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=0,
            occurred_at=t1,
            tool_name="publish_document",
            expected_versions={"doc:meridian_plan": 0},
            entity_writes=(
                EntityWrite(
                    entity_id="doc:meridian_plan",
                    entity_type="document",
                    title="Project Meridian Plan",
                    body_text="Initial review date is 2026-09-24; budget pending.",
                    acl_tokens=(1, 10, 11),
                    available_at=t1,
                ),
            ),
            edge_writes=(
                EdgeWrite(
                    src_entity_id="doc:meridian_plan",
                    edge_kind="belongs_to",
                    dst_entity_id="space:proj-meridian",
                    available_at=t1,
                ),
            ),
            obligation_writes=(
                ObligationWrite(
                    obligation_id="ob:update-date",
                    owner_id="actor:maya",
                    requester_id="actor:daniel",
                    source_entity_id="doc:meridian_plan",
                    obligation_kind="task",
                    state="open",
                    due_at=t1 + timedelta(hours=3),
                    required_artifact="doc:meridian_plan:v2",
                ),
            ),
            outbox_writes=(
                OutboxWrite(
                    topic="notify_actor",
                    dedup_key="cmd-meridian-001:notify:daniel",
                    payload={"to": "actor:daniel", "ref": "doc:meridian_plan"},
                ),
            ),
            events=(
                EventSpec("document_published", ("doc:meridian_plan",), {"version": 1}),
                EventSpec("obligation_opened", ("ob:update-date",), {"owner": "actor:maya"}),
            ),
            reservations=(
                ReservationSpec(
                    reservation_id=res_id,
                    resource_id="actor:maya",
                    start_at=t1,
                    end_at=t1 + timedelta(minutes=15),
                    activity_kind="desktop_work",
                    owner_event_id="evt-001",
                ),
            ),
            sim_cost_minutes=15.0,
        )

        # 1. First publish succeeds atomically across all tables
        r1 = commit_command(conn, cmd)
        assert r1.replayed is False
        assert r1.commit_seq == 1
        assert r1.event_ordinals == (0, 1)
        assert r1.written_versions == {"doc:meridian_plan": 1}

        # 2. Retry with identical command_id & payload returns original receipt (zero extra outbox)
        r_retry = commit_command(conn, cmd)
        assert r_retry.replayed is True
        assert r_retry.commit_seq == 1
        assert r_retry.payload_sha256 == r1.payload_sha256
        assert r_retry.written_versions == {"doc:meridian_plan": 1}

        # Verify failover-safe idempotency: bump epoch to 2 and retry with worker_epoch=2
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "UPDATE companies SET current_epoch = 2 WHERE company_id = %s", (company_id,)
            )
        cmd_after_failover = KernelCommand(
            company_id=cmd.company_id,
            command_id=cmd.command_id,
            worker_epoch=2,
            actor_id=cmd.actor_id,
            actor_kind=cmd.actor_kind,
            origin_kind=cmd.origin_kind,
            observed_seq=cmd.observed_seq,
            occurred_at=cmd.occurred_at,
            tool_name=cmd.tool_name,
            expected_versions=cmd.expected_versions,
            entity_writes=cmd.entity_writes,
            edge_writes=cmd.edge_writes,
            obligation_writes=cmd.obligation_writes,
            outbox_writes=cmd.outbox_writes,
            events=cmd.events,
            reservations=cmd.reservations,
            sim_cost_minutes=cmd.sim_cost_minutes,
        )
        r_failover_retry = commit_command(conn, cmd_after_failover)
        assert r_failover_retry.replayed is True
        assert r_failover_retry.commit_seq == 1

        # 3. Same command_id with tampered content raises CommandConflictError
        tampered = KernelCommand(
            company_id=company_id,
            command_id="cmd-meridian-001",
            worker_epoch=2,
            actor_id="actor:maya",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=0,
            occurred_at=t1,
            tool_name="publish_document",
            expected_versions={"doc:meridian_plan": 0},
            entity_writes=(
                EntityWrite(
                    entity_id="doc:meridian_plan",
                    entity_type="document",
                    title="Project Meridian Plan",
                    body_text="TAMPERED BODY",
                    acl_tokens=(1, 10, 11),
                    available_at=t1,
                ),
            ),
            events=(EventSpec("document_published", ("doc:meridian_plan",)),),
        )
        with pytest.raises(CommandConflictError):
            commit_command(conn, tampered)

        # Verify exact row counts (zero duplicate rows, zero sequence gaps)
        with conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s", (company_id,)
            )
            assert cur.fetchone() == (1,)
            cur.execute("SELECT COUNT(*) FROM entity_versions WHERE company_id = %s", (company_id,))
            assert cur.fetchone() == (1,)
            cur.execute("SELECT COUNT(*) FROM search_chunks WHERE company_id = %s", (company_id,))
            assert cur.fetchone() == (1,)
            cur.execute("SELECT COUNT(*) FROM events WHERE company_id = %s", (company_id,))
            assert cur.fetchone() == (2,)
            cur.execute("SELECT COUNT(*) FROM outbox WHERE company_id = %s", (company_id,))
            # 1 auto search_embed + 1 caller notify_actor = 2
            assert cur.fetchone() == (2,)
            cur.execute("SELECT COUNT(*) FROM action_ledger WHERE company_id = %s", (company_id,))
            assert cur.fetchone() == (1,)
            cur.execute(
                "SELECT bm25_seq FROM company_index_watermarks WHERE company_id = %s", (company_id,)
            )
            assert cur.fetchone() == (1,)
        conn.rollback()


@pytest.mark.pg_integration
def test_concurrent_optimistic_lock_race_allows_exactly_one_winner() -> None:
    cfg = _db_config()
    t1 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t2 = datetime(2026, 9, 15, 14, 15, tzinfo=UTC)

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as setup_conn:
        company_id = _create_company(setup_conn)
        commit_command(
            setup_conn,
            KernelCommand(
                company_id=company_id,
                command_id="cmd-seed-v1",
                worker_epoch=1,
                actor_id="actor:maya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=t1,
                tool_name="publish_document",
                expected_versions={"doc:meridian_plan": 0},
                entity_writes=(
                    EntityWrite(
                        entity_id="doc:meridian_plan",
                        entity_type="document",
                        title="Plan v1",
                        body_text="Review: 2026-09-24",
                        acl_tokens=(1, 10),
                        available_at=t1,
                    ),
                ),
                events=(EventSpec("doc_published", ("doc:meridian_plan",)),),
            ),
        )

    barrier = threading.Barrier(2)
    outcomes: list[CommandReceipt | Exception] = []
    lock = threading.Lock()

    def _racer(cmd_id: str, actor: str, body: str) -> None:
        with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as c:
            barrier.wait()
            try:
                rec = commit_command(
                    c,
                    KernelCommand(
                        company_id=company_id,
                        command_id=cmd_id,
                        worker_epoch=1,
                        actor_id=actor,
                        actor_kind="internal",
                        origin_kind="actor",
                        observed_seq=1,
                        occurred_at=t2,
                        tool_name="publish_document",
                        expected_versions={"doc:meridian_plan": 1},
                        entity_writes=(
                            EntityWrite(
                                entity_id="doc:meridian_plan",
                                entity_type="document",
                                title="Plan v2",
                                body_text=body,
                                acl_tokens=(1, 10),
                                available_at=t2,
                            ),
                        ),
                        outbox_writes=(
                            OutboxWrite("notify_actor", f"{cmd_id}:notify", {"actor": actor}),
                        ),
                        events=(EventSpec("doc_published", ("doc:meridian_plan",)),),
                    ),
                )
                with lock:
                    outcomes.append(rec)
            except Exception as exc:  # noqa: BLE001
                with lock:
                    outcomes.append(exc)

    th_a = threading.Thread(target=_racer, args=("cmd-race-a", "actor:maya", "Review: 2026-09-28"))
    th_b = threading.Thread(
        target=_racer, args=("cmd-race-b", "actor:daniel", "Review: 2026-09-29")
    )
    th_a.start()
    th_b.start()
    th_a.join(timeout=10)
    th_b.join(timeout=10)

    winners = [o for o in outcomes if isinstance(o, CommandReceipt)]
    conflicts = [o for o in outcomes if isinstance(o, VersionConflictError)]
    assert len(winners) == 1
    assert len(conflicts) == 1
    assert winners[0].commit_seq == 2
    assert winners[0].written_versions == {"doc:meridian_plan": 2}
    assert conflicts[0].expected_version == 1
    assert conflicts[0].actual_version == 2

    with (
        psycopg.connect(cfg.pooled_dsn, connect_timeout=5) as verify_conn,
        verify_conn.cursor() as cur,
    ):
        cur.execute(
            "SELECT version, superseded_seq FROM entity_versions "
            "WHERE company_id = %s AND entity_id = 'doc:meridian_plan' ORDER BY version",
            (company_id,),
        )
        assert cur.fetchall() == [(1, 2), (2, None)]
        cur.execute(
            "SELECT version, superseded_seq FROM search_chunks "
            "WHERE company_id = %s AND entity_id = 'doc:meridian_plan' ORDER BY version",
            (company_id,),
        )
        assert cur.fetchall() == [(1, 2), (2, None)]
        # Seed had 1 auto outbox; winning race commit had 1 auto + 1 notify = 3 total; loser wrote 0
        cur.execute("SELECT COUNT(*) FROM outbox WHERE company_id = %s", (company_id,))
        assert cur.fetchone() == (3,)


@pytest.mark.pg_integration
def test_multi_entity_atomic_lock_and_logical_delete_search_chunk_consistency() -> None:
    cfg = _db_config()
    t1 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t2 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        company_id = _create_company(conn)

        # Create two entities atomically (e.g., PO + Inventory lot)
        r1 = commit_command(
            conn,
            KernelCommand(
                company_id=company_id,
                command_id="cmd-multi-create",
                worker_epoch=1,
                actor_id="actor:maya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=0,
                occurred_at=t1,
                tool_name="issue_po_and_deduct_stock",
                expected_versions={"lot:inv-9": 0, "po:42": 0},
                entity_writes=(
                    EntityWrite("po:42", "purchase_order", "PO-42", "Order 10 units", (1,), t1),
                    EntityWrite("lot:inv-9", "inventory_lot", "Lot-9", "Remaining 90", (1,), t1),
                ),
                events=(EventSpec("po_issued", ("po:42", "lot:inv-9")),),
            ),
        )
        assert r1.written_versions == {"lot:inv-9": 1, "po:42": 1}

        # Stale version on lot:inv-9 must reject BOTH entities (zero partial update on po:42)
        with pytest.raises(VersionConflictError) as exc_info:
            commit_command(
                conn,
                KernelCommand(
                    company_id=company_id,
                    command_id="cmd-multi-stale",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=1,
                    occurred_at=t2,
                    tool_name="revise_po",
                    expected_versions={"po:42": 1, "lot:inv-9": 0},
                    entity_writes=(
                        EntityWrite("po:42", "purchase_order", "PO-42 v2", "Rev", (1,), t2),
                        EntityWrite("lot:inv-9", "inventory_lot", "Lot-9 v2", "Rem 80", (1,), t2),
                    ),
                    events=(EventSpec("po_revised", ("po:42", "lot:inv-9")),),
                ),
            )
        assert exc_info.value.entity_id == "lot:inv-9"

        with conn.cursor() as cur:
            cur.execute(
                "SELECT MAX(version) FROM entity_versions "
                "WHERE company_id = %s AND entity_id = 'po:42'",
                (company_id,),
            )
            assert cur.fetchone() == (1,)

        # Logical delete of po:42 must supersede prior search_chunks AND insert zero new chunks
        r_del = commit_command(
            conn,
            KernelCommand(
                company_id=company_id,
                command_id="cmd-delete-po42",
                worker_epoch=1,
                actor_id="actor:maya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=1,
                occurred_at=t2,
                tool_name="delete_po",
                expected_versions={"po:42": 1},
                entity_writes=(
                    EntityWrite(
                        entity_id="po:42",
                        entity_type="purchase_order",
                        title="PO-42",
                        body_text="",
                        acl_tokens=(1,),
                        available_at=t2,
                        is_deleted=True,
                    ),
                ),
                events=(EventSpec("po_deleted", ("po:42",)),),
            ),
        )
        assert r_del.commit_seq == 2
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM search_chunks "
                "WHERE company_id = %s AND entity_id = 'po:42' AND superseded_seq IS NULL",
                (company_id,),
            )
            assert cur.fetchone() == (0,)
            cur.execute(
                "SELECT version, superseded_seq FROM search_chunks "
                "WHERE company_id = %s AND entity_id = 'po:42'",
                (company_id,),
            )
            assert cur.fetchall() == [(1, 2)]
            # Deleted entity must not emit a search_embed outbox message for v2
            cur.execute(
                "SELECT COUNT(*) FROM outbox "
                "WHERE company_id = %s AND commit_seq = 2 AND topic = 'search_embed'",
                (company_id,),
            )
            assert cur.fetchone() == (0,)


@pytest.mark.pg_integration
def test_stale_epoch_finished_company_and_crash_before_commit_rollback() -> None:
    cfg = _db_config()
    t1 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        company_id = _create_company(conn, epoch=2)
        base_cmd = KernelCommand(
            company_id=company_id,
            command_id="cmd-stale-zombie",
            worker_epoch=1,
            actor_id="actor:maya",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=0,
            occurred_at=t1,
            tool_name="publish_document",
            expected_versions={"doc:a": 0},
            entity_writes=(EntityWrite("doc:a", "document", "A", "body", (1,), t1),),
            events=(EventSpec("doc_published", ("doc:a",)),),
        )

        # 1. Zombie writer carrying epoch=1 (< current_epoch=2) rejected at storage layer
        with pytest.raises(StaleEpochError) as stale_exc:
            commit_command(conn, base_cmd)
        assert stale_exc.value.worker_epoch == 1
        assert stale_exc.value.current_epoch == 2

        # 2. Mismatched isolated BranchScope rejected fail-closed
        with pytest.raises(UnsupportedBranchError):
            commit_command(
                conn,
                base_cmd,
                branch=BranchScope(uuid.uuid4(), 0, branch_id="rollout-1"),
            )

        # 3. Crash right before COMMIT leaves zero rows in all tables
        crash_cmd = KernelCommand(
            company_id=company_id,
            command_id="cmd-crash-before-commit",
            worker_epoch=2,
            actor_id="actor:maya",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=0,
            occurred_at=t1,
            tool_name="publish_document",
            expected_versions={"doc:crash": 0},
            entity_writes=(
                EntityWrite("doc:crash", "document", "Crash", "should rollback", (1,), t1),
            ),
            outbox_writes=(OutboxWrite("notify_actor", "cmd-crash:notify", {"x": 1}),),
            events=(EventSpec("doc_published", ("doc:crash",)),),
        )

        def _inject_crash() -> None:
            raise RuntimeError("Injected crash immediately before COMMIT")

        with pytest.raises(RuntimeError, match="Injected crash"):
            commit_command(conn, crash_cmd, _before_commit_hook=_inject_crash)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s", (company_id,)
            )
            assert cur.fetchone() == (0,)
            for tbl in (
                "entity_versions",
                "search_chunks",
                "events",
                "action_ledger",
                "outbox",
                "command_receipts",
            ):
                cur.execute(
                    sql.SQL("SELECT COUNT(*) FROM {} WHERE company_id = %s").format(
                        sql.Identifier(tbl)
                    ),
                    (company_id,),
                )
                assert cur.fetchone() == (0,), f"Expected 0 leaked rows in {tbl} after rollback"

        # 4. Finished company rejects writes
        finished_wid = _create_company(conn, epoch=1, lifecycle_state="finished")
        with pytest.raises(CompanyNotWritableError):
            commit_command(
                conn,
                KernelCommand(
                    company_id=finished_wid,
                    command_id="cmd-write-finished",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=0,
                    occurred_at=t1,
                    tool_name="publish_document",
                    events=(EventSpec("noop"),),
                ),
            )


@pytest.mark.pg_integration
def test_half_open_reservations_overlap_rejection_and_cancel_release() -> None:
    cfg = _db_config()
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
    r1_id = uuid.uuid4()
    r2_id = uuid.uuid4()
    r3_id = uuid.uuid4()
    r4_id = uuid.uuid4()

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        company_id = _create_company(conn)

        # Book [14:00, 14:30) and adjacent [14:30, 15:00) -> both succeed
        commit_command(
            conn,
            KernelCommand(
                company_id=company_id,
                command_id="cmd-res-1",
                worker_epoch=1,
                actor_id="actor:kenji",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=0,
                occurred_at=t1400,
                tool_name="schedule_meeting",
                reservations=(
                    ReservationSpec(r1_id, "actor:maya", t1400, t1430, "meeting", "evt-r1"),
                    ReservationSpec(r2_id, "actor:maya", t1430, t1500, "desktop_work", "evt-r2"),
                ),
                events=(EventSpec("meetings_reserved"),),
            ),
        )

        # Overlapping [14:15, 14:45) must raise ReservationConflictError with zero leaked rows
        with pytest.raises(ReservationConflictError):
            commit_command(
                conn,
                KernelCommand(
                    company_id=company_id,
                    command_id="cmd-res-overlap",
                    worker_epoch=1,
                    actor_id="actor:kenji",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=1,
                    occurred_at=t1400,
                    tool_name="schedule_meeting",
                    reservations=(
                        ReservationSpec(
                            r3_id,
                            "actor:maya",
                            t1400 + timedelta(minutes=15),
                            t1430 + timedelta(minutes=15),
                            "meeting",
                            "evt-r3",
                        ),
                    ),
                    events=(EventSpec("meeting_overlap"),),
                ),
            )

        # Cancel r1 [14:00, 14:30) and re-book [14:00, 14:30) -> succeeds while keeping audit row
        commit_command(
            conn,
            KernelCommand(
                company_id=company_id,
                command_id="cmd-res-cancel-rebook",
                worker_epoch=1,
                actor_id="actor:kenji",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=1,
                occurred_at=t1400,
                tool_name="reschedule_meeting",
                cancel_reservation_ids=(r1_id,),
                reservations=(
                    ReservationSpec(r4_id, "actor:maya", t1400, t1430, "offscreen_venue", "evt-r4"),
                ),
                events=(EventSpec("meeting_rescheduled"),),
            ),
        )

        with conn.cursor() as cur:
            cur.execute(
                "SELECT is_active FROM resource_reservations WHERE reservation_id = %s",
                (r1_id,),
            )
            assert cur.fetchone() == (False,)
            cur.execute(
                "SELECT COUNT(*) FROM resource_reservations "
                "WHERE company_id = %s AND is_active = TRUE",
                (company_id,),
            )
            assert cur.fetchone() == (2,)


@pytest.mark.pg_integration
def test_obligation_first_witness_preserved_and_edge_supersede_by_src_kind() -> None:
    cfg = _db_config()
    t1 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t2 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        company_id = _create_company(conn)

        # seq=1: close obligation with witness=1 and assign reports_to -> actor:daniel
        commit_command(
            conn,
            KernelCommand(
                company_id=company_id,
                command_id="cmd-ob-close-1",
                worker_epoch=1,
                actor_id="actor:maya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=0,
                occurred_at=t1,
                tool_name="close_task",
                obligation_writes=(
                    ObligationWrite(
                        obligation_id="ob:meridian-plan",
                        owner_id="actor:maya",
                        requester_id="actor:daniel",
                        source_entity_id="doc:meridian_plan",
                        obligation_kind="task",
                        state="done",
                        close_with_witness=True,
                    ),
                ),
                edge_writes=(EdgeWrite("actor:maya", "reports_to", "actor:daniel", t1),),
                events=(EventSpec("obligation_done", ("ob:meridian-plan",)),),
            ),
        )

        # seq=2: touching a closed obligation must preserve original witness_commit_seq=1;
        #        supersede_by_src_kind supersedes old reports_to -> daniel when moving to helena.
        commit_command(
            conn,
            KernelCommand(
                company_id=company_id,
                command_id="cmd-ob-retouch-2",
                worker_epoch=1,
                actor_id="actor:helena",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=1,
                occurred_at=t2,
                tool_name="reorg_and_audit",
                obligation_writes=(
                    ObligationWrite(
                        obligation_id="ob:meridian-plan",
                        owner_id="actor:maya",
                        requester_id="actor:daniel",
                        source_entity_id="doc:meridian_plan",
                        obligation_kind="task",
                        state="done",
                        close_with_witness=True,
                    ),
                ),
                edge_writes=(
                    EdgeWrite(
                        "actor:maya",
                        "reports_to",
                        "actor:helena",
                        t2,
                        supersede_by_src_kind=True,
                    ),
                ),
                events=(EventSpec("manager_changed", ("actor:maya", "actor:helena")),),
            ),
        )

        with conn.cursor() as cur:
            cur.execute(
                "SELECT witness_commit_seq FROM obligations "
                "WHERE company_id = %s AND obligation_id = 'ob:meridian-plan'",
                (company_id,),
            )
            assert cur.fetchone() == (1,)

            cur.execute(
                "SELECT dst_entity_id, superseded_seq FROM entity_edges "
                "WHERE company_id = %s AND src_entity_id = 'actor:maya' "
                "AND edge_kind = 'reports_to' ORDER BY commit_seq",
                (company_id,),
            )
            assert cur.fetchall() == [("actor:daniel", 2), ("actor:helena", None)]
