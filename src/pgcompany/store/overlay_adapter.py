"""Pooled ``UNLOGGED`` Overlay Branch Store Adapter (TC-P1 / Plan 04).

Provides zero-WAL, zero-per-rollout-DDL high-concurrency logical branching over any frozen
base company ``(base_company_id, base_snapshot_seq)``:
- Pre-created 8-slot ``UNLOGGED`` list partitions (migration ``0010_unlogged_overlay_pool``)
  eliminate ``CREATE/DROP TABLE`` catalog lock contention and ``pg_class`` bloat.
- Every rollout write locks ONLY its own ``(slot_id, branch_id)`` row in
  ``branch_overlay_registry`` — NEVER locks or mutates ``companies`` or any base table.
- Batch-level O(1) ``truncate_slot(conn, slot_id)`` physically clears all 12 leaf partitions
  with zero vacuum overhead, safely callable by least-privilege ``pgcompany_app``.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg import sql

from pgcompany.contracts.branch import OVERLAY_SLOT_COUNT, BranchScope
from pgcompany.contracts.kernel import (
    ActorKind,
    CommandConflictError,
    CommandReceipt,
    CompanyNotWritableError,
    KernelCommand,
    OriginKind,
    UnsupportedBranchError,
)
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.store import _overlay_reads, _overlay_tail_writes, _overlay_writes

OVERLAY_TABLES: tuple[str, ...] = (
    "branch_overlay_registry",
    "branch_entity_versions",
    "branch_search_chunks",
    "branch_group_memberships",
    "branch_entity_edges",
    "branch_obligations",
    "branch_resource_reservations",
    "branch_actor_memories",
    "branch_command_receipts",
    "branch_action_ledger",
    "branch_events",
    "branch_visibility_receipts",
)


@dataclass(frozen=True)
class OverlaySlotStats:
    """Physical occupancy report for one pre-created ``UNLOGGED`` overlay slot."""

    slot_id: int
    active_branches: int
    released_branches: int
    row_counts_by_table: dict[str, int]
    total_rows: int


def _validate_slot_id(slot_id: int) -> int:
    if type(slot_id) is not int or not (0 <= slot_id < OVERLAY_SLOT_COUNT):
        raise ValueError(
            f"slot_id must be an integer in [0, {OVERLAY_SLOT_COUNT - 1}], got {slot_id!r}"
        )
    return slot_id


def commit_branch_command(
    conn: psycopg.Connection[Any],
    command: KernelCommand,
    *,
    branch: BranchScope,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    extra_result: dict[str, Any] | None = None,
    _before_commit_hook: Callable[[], None] | None = None,
) -> CommandReceipt:
    """Atomically commit ``KernelCommand`` into the isolated ``UNLOGGED`` overlay branch.

    Executes inside a single short PostgreSQL transaction (< 5 ms target) with ZERO row locks
    on ``companies`` and ZERO writes to any base company table.
    """
    iso = _overlay_reads.validate_branch_for_company(branch, command.company_id)
    if iso is None or iso.branch_id is None:
        raise UnsupportedBranchError("commit_branch_command() requires an isolated BranchScope")
    if command.revoked_actor_ids:
        raise UnsupportedBranchError(
            "Actor-wide departure revocation (revoked_actor_ids) is not supported in ephemeral "
            "UNLOGGED overlay rollouts"
        )
    if command.intervention_write is not None or command.config_patch:
        raise UnsupportedBranchError(
            "Control-plane interventions and config patches cannot execute inside an overlay branch"
        )

    payload_digest = command.payload_sha256()

    with conn.transaction(), conn.cursor() as cur:
        # 1-3. Pipeline base verification, branch row lock, idempotency & version checks (1 RTT!)
        with conn.pipeline():
            c_base = conn.execute(
                "SELECT current_epoch, lifecycle_state, current_commit_seq "
                "FROM companies WHERE company_id = %s",
                (command.company_id,),
            )
            c_lock = conn.execute(
                """
                INSERT INTO branch_overlay_registry (
                    slot_id, branch_id, base_company_id, base_snapshot_seq,
                    current_commit_seq, status
                )
                VALUES (%s, %s, %s, %s, %s, 'active')
                ON CONFLICT (slot_id, branch_id)
                DO UPDATE SET updated_at = now()
                RETURNING base_company_id, base_snapshot_seq, current_commit_seq, status
                """,
                (
                    iso.slot_id,
                    iso.branch_id,
                    command.company_id,
                    iso.base_snapshot_seq,
                    iso.base_snapshot_seq,
                ),
            )
            c_rec = conn.execute(
                """
                SELECT payload_sha256, status, commit_seq, error_code, result_json
                  FROM (
                      SELECT 0 AS prio, payload_sha256, status, commit_seq, error_code, result_json
                        FROM branch_command_receipts
                       WHERE slot_id = %s AND branch_id = %s
                         AND company_id = %s AND command_id = %s
                      UNION ALL
                      SELECT 1 AS prio, payload_sha256, status, commit_seq, error_code, result_json
                        FROM command_receipts
                       WHERE company_id = %s AND command_id = %s
                         AND (commit_seq IS NULL OR commit_seq <= %s)
                  ) merged
                 ORDER BY prio ASC
                 LIMIT 1
                """,
                (
                    iso.slot_id,
                    iso.branch_id,
                    command.company_id,
                    command.command_id,
                    command.company_id,
                    command.command_id,
                    iso.base_snapshot_seq,
                ),
            )
            ordered_ver_ids = sorted(command.expected_versions.keys())
            c_vers = (
                conn.execute(
                    """
                    SELECT DISTINCT ON (entity_id) entity_id, version, prio, available_at
                      FROM (
                          SELECT 0 AS prio, entity_id, version, available_at
                            FROM branch_entity_versions
                           WHERE slot_id = %s AND branch_id = %s AND company_id = %s
                             AND entity_id = ANY(%s) AND superseded_seq IS NULL
                          UNION ALL
                          SELECT 1 AS prio, entity_id, version, available_at
                            FROM entity_versions
                           WHERE company_id = %s AND entity_id = ANY(%s) AND commit_seq <= %s
                      ) merged
                     ORDER BY entity_id ASC, prio ASC, version DESC
                    """,
                    (
                        iso.slot_id,
                        iso.branch_id,
                        command.company_id,
                        ordered_ver_ids,
                        command.company_id,
                        ordered_ver_ids,
                        iso.base_snapshot_seq,
                    ),
                )
                if ordered_ver_ids
                else None
            )

        _overlay_writes.validate_pipelined_base_and_branch(
            base_row=c_base.fetchone(),
            branch_row=c_lock.fetchone(),
            company_id=command.company_id,
            worker_epoch=command.worker_epoch,
            branch=iso,
        )
        existing = _overlay_writes.parse_existing_branch_receipt(
            receipt_row=c_rec.fetchone(),
            company_id=command.company_id,
            command_id=command.command_id,
            payload_sha256=payload_digest,
        )
        if existing is not None:
            return existing

        existing_in_branch_ids, prev_available_at_by_eid = (
            _overlay_writes.validate_pipelined_expected_versions(
                version_rows=c_vers.fetchall() if c_vers is not None else (),
                expected_versions=command.expected_versions,
            )
        )

        # 4. Advance per-branch monotonic commit_seq (starts at base_snapshot_seq)
        commit_seq = _overlay_writes.advance_branch_commit_seq(cur, branch=iso)

        # 5. Apply isolated UNLOGGED writes (entities + chunks + groups + strict_revoke + resv)
        written_versions = _overlay_writes.apply_branch_entity_writes(
            cur,
            command=command,
            commit_seq=commit_seq,
            branch=iso,
            existing_in_branch_ids=existing_in_branch_ids,
            prev_available_at_by_eid=prev_available_at_by_eid,
        )
        if command.group_membership_writes:
            _overlay_writes.apply_branch_group_memberships(
                cur,
                company_id=command.company_id,
                commit_seq=commit_seq,
                writes=command.group_membership_writes,
                branch=iso,
                memory_revocation_mode=memory_revocation_mode,
            )

        if memory_revocation_mode == "strict_revoke":
            for ew in command.entity_writes:
                if command.expected_versions[ew.entity_id] > 0:
                    _overlay_writes.invalidate_branch_revoked_entity_memories(
                        cur,
                        company_id=command.company_id,
                        entity_id=ew.entity_id,
                        new_acl_tokens=ew.acl_tokens,
                        is_deleted=ew.is_deleted,
                        commit_seq=commit_seq,
                        effective_at=ew.available_at,
                        branch=iso,
                    )

        cancelled_res_count = 0
        if command.cancel_reservation_ids:
            cancelled_res_count = _overlay_tail_writes.cancel_branch_reservations(
                cur,
                company_id=command.company_id,
                reservation_ids=command.cancel_reservation_ids,
                commit_seq=commit_seq,
                branch=iso,
            )
        if command.reservations:
            _overlay_tail_writes.reserve_branch_resources(
                cur,
                company_id=command.company_id,
                reservations=command.reservations,
                commit_seq=commit_seq,
                branch=iso,
            )

        event_ordinals = tuple(range(len(command.events)))
        written_ob_ids = sorted({ob.obligation_id for ob in command.obligation_writes})
        # Ephemeral frozen-company rollouts intentionally suppress sim_event_queue enqueueing
        # so the frozen base company's discrete-event queue is never mutated.
        result_payload: dict[str, Any] = {
            "commit_seq": commit_seq,
            "event_ordinals": list(event_ordinals),
            "written_versions": written_versions,
            "written_obligation_ids": written_ob_ids,
            "outbox_count": 0,
            **(
                {"scheduled_events_suppressed": len(command.scheduled_events)}
                if command.scheduled_events
                else {}
            ),
            **(
                {"cancelled_reservation_count": cancelled_res_count}
                if command.cancel_reservation_ids
                else {}
            ),
            **(extra_result or {}),
        }
        receipt = CommandReceipt(
            company_id=command.company_id,
            command_id=command.command_id,
            payload_sha256=payload_digest,
            status=command.status,
            commit_seq=commit_seq,
            error_code=None,
            event_ordinals=event_ordinals,
            written_versions=written_versions,
            result=result_payload,
            replayed=False,
        )

        with conn.pipeline():
            _overlay_tail_writes.apply_branch_edges_and_obligations(
                cur,
                company_id=command.company_id,
                commit_seq=commit_seq,
                edges=command.edge_writes,
                obligations=command.obligation_writes,
                branch=iso,
            )
            _overlay_tail_writes.insert_branch_audit_tail(
                cur,
                command=command,
                commit_seq=commit_seq,
                payload_sha256=payload_digest,
                receipt=receipt,
                events=command.events,
                branch=iso,
            )

        if _before_commit_hook is not None:
            _before_commit_hook()

    return receipt


def record_branch_rejected_action(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    command_id: str,
    actor_id: str,
    actor_kind: ActorKind,
    origin_kind: OriginKind,
    tool_name: str,
    occurred_at: datetime,
    error_code: str,
    payload_sha256: str,
    is_measurable_act: bool,
    branch: BranchScope,
) -> None:
    """Persist a rejected tool audit row strictly inside ``branch_action_ledger``."""
    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    if iso is None or iso.branch_id is None:
        raise UnsupportedBranchError("Expected isolated BranchScope for rejected action audit")
    with conn.transaction(), conn.cursor() as cur:
        _overlay_tail_writes.insert_branch_rejected_action(
            cur,
            company_id=company_id,
            command_id=command_id,
            actor_id=actor_id,
            actor_kind=actor_kind,
            origin_kind=origin_kind,
            tool_name=tool_name,
            occurred_at=occurred_at,
            error_code=error_code,
            payload_sha256=payload_sha256,
            is_measurable_act=is_measurable_act,
            branch=iso,
        )


def record_branch_visibility_receipt(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    version: int,
    receipt_kind: str,
    at_sim_time: datetime,
    commit_seq: int,
    branch: BranchScope,
) -> None:
    """Record a visibility receipt strictly in ``branch_visibility_receipts``."""
    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    if iso is None or iso.branch_id is None:
        raise UnsupportedBranchError("Expected isolated BranchScope for visibility receipt")
    with conn.transaction(), conn.cursor() as cur:
        _overlay_tail_writes.insert_branch_visibility_receipt(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            version=version,
            receipt_kind=receipt_kind,
            at_sim_time=at_sim_time,
            commit_seq=commit_seq,
            branch=iso,
        )


class OverlayStoreAdapter:
    """High-level lifecycle manager for pooled ``UNLOGGED`` overlay slots and rollout batches."""

    @staticmethod
    def create_branch(
        conn: psycopg.Connection[Any],
        *,
        base_company_id: UUID,
        base_snapshot_seq: int,
        branch_id: str | None = None,
        slot_id: int = 0,
    ) -> BranchScope:
        """Register one isolated ``BranchScope`` inside pre-created slot ``slot_id``."""
        _validate_slot_id(slot_id)
        bid = branch_id or f"br-{uuid.uuid4().hex[:16]}"
        scope = BranchScope(
            base_company_id=base_company_id,
            base_snapshot_seq=base_snapshot_seq,
            branch_id=bid,
            slot_id=slot_id,
        )
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT lifecycle_state, current_commit_seq FROM companies WHERE company_id = %s",
                (base_company_id,),
            )
            crow = cur.fetchone()
            if crow is None:
                raise CompanyNotWritableError(f"Base company {base_company_id} does not exist")
            if str(crow[0]) not in _overlay_writes.OVERLAY_BASE_ALLOWED_STATES:
                raise CompanyNotWritableError(
                    f"Base company {base_company_id} in state {crow[0]!r} cannot be branched"
                )
            if base_snapshot_seq > int(crow[1]):
                raise ValueError(
                    f"base_snapshot_seq={base_snapshot_seq} exceeds "
                    f"base current_commit_seq={crow[1]}"
                )
            cur.execute(
                """
                INSERT INTO branch_overlay_registry (
                    slot_id, branch_id, base_company_id, base_snapshot_seq,
                    current_commit_seq, status
                ) VALUES (%s, %s, %s, %s, %s, 'active')
                """,
                (slot_id, bid, base_company_id, base_snapshot_seq, base_snapshot_seq),
            )
        return scope

    @staticmethod
    def create_batch_branches(
        conn: psycopg.Connection[Any],
        *,
        base_company_id: UUID,
        base_snapshot_seq: int,
        count: int,
        slot_id: int = 0,
        prefix: str = "rollout",
    ) -> tuple[BranchScope, ...]:
        """Register ``count`` isolated branches in a single batch transaction (0 DDL)."""
        _validate_slot_id(slot_id)
        if type(count) is not int or count < 1:
            raise ValueError("count must be an integer >= 1")
        batch_nonce = uuid.uuid4().hex[:8]
        scopes = tuple(
            BranchScope(
                base_company_id=base_company_id,
                base_snapshot_seq=base_snapshot_seq,
                branch_id=f"{prefix}-{batch_nonce}-{idx:04d}",
                slot_id=slot_id,
            )
            for idx in range(count)
        )
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT lifecycle_state, current_commit_seq FROM companies WHERE company_id = %s",
                (base_company_id,),
            )
            crow = cur.fetchone()
            if crow is None:
                raise CompanyNotWritableError(f"Base company {base_company_id} does not exist")
            if str(crow[0]) not in _overlay_writes.OVERLAY_BASE_ALLOWED_STATES:
                raise CompanyNotWritableError(
                    f"Base company {base_company_id} in state {crow[0]!r} cannot be branched"
                )
            if base_snapshot_seq > int(crow[1]):
                raise ValueError(
                    f"base_snapshot_seq={base_snapshot_seq} exceeds "
                    f"base current_commit_seq={crow[1]}"
                )
            cur.executemany(
                """
                INSERT INTO branch_overlay_registry (
                    slot_id, branch_id, base_company_id, base_snapshot_seq,
                    current_commit_seq, status
                ) VALUES (%s, %s, %s, %s, %s, 'active')
                """,
                [
                    (
                        s.slot_id,
                        s.branch_id,
                        s.base_company_id,
                        s.base_snapshot_seq,
                        s.base_snapshot_seq,
                    )
                    for s in scopes
                ],
            )
        return scopes

    @staticmethod
    def release_branch(conn: psycopg.Connection[Any], branch: BranchScope) -> None:
        """Mark one branch as ``'released'`` (verifying ``base_company_id`` ownership)."""
        if not branch.is_isolated or branch.branch_id is None:
            return
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                UPDATE branch_overlay_registry
                   SET status = 'released', updated_at = now()
                 WHERE slot_id = %s
                   AND branch_id = %s
                   AND base_company_id = %s
                RETURNING status
                """,
                (branch.slot_id, branch.branch_id, branch.base_company_id),
            )
            if cur.fetchone() is None:
                cur.execute(
                    """
                    SELECT base_company_id
                      FROM branch_overlay_registry
                     WHERE slot_id = %s AND branch_id = %s
                    """,
                    (branch.slot_id, branch.branch_id),
                )
                owner = cur.fetchone()
                if owner is not None and owner[0] != branch.base_company_id:
                    raise CommandConflictError(
                        f"Cannot release branch ({branch.slot_id}, {branch.branch_id!r}): "
                        f"owned by company {owner[0]}, not {branch.base_company_id}"
                    )

    @staticmethod
    def truncate_slot(
        conn: psycopg.Connection[Any],
        slot_id: int,
        *,
        force: bool = False,
    ) -> None:
        """O(1) batch-level ``TRUNCATE`` of one pre-created ``UNLOGGED`` slot (0 vacuum bloat)."""
        _validate_slot_id(slot_id)
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT pgcompany_truncate_overlay_slot(%s::int2, %s::boolean)",
                (slot_id, force),
            )

    @staticmethod
    def truncate_all_slots(conn: psycopg.Connection[Any], *, force: bool = False) -> None:
        """O(1) ``TRUNCATE`` across all ``OVERLAY_SLOT_COUNT`` slots via per-slot transactions."""
        for sid in range(OVERLAY_SLOT_COUNT):
            OverlayStoreAdapter.truncate_slot(conn, sid, force=force)

    @staticmethod
    def slot_stats(conn: psycopg.Connection[Any], slot_id: int) -> OverlaySlotStats:
        """Inspect physical row counts inside one pre-created overlay slot."""
        _validate_slot_id(slot_id)
        counts: dict[str, int] = {}
        active = 0
        released = 0
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            cur.execute(
                """
                SELECT status, COUNT(*)::int
                  FROM branch_overlay_registry
                 WHERE slot_id = %s
                 GROUP BY status
                """,
                (slot_id,),
            )
            for st, cnt in cur.fetchall():
                if st == "active":
                    active = int(cnt)
                elif st == "released":
                    released = int(cnt)
            for tbl in OVERLAY_TABLES:
                cur.execute(
                    sql.SQL("SELECT COUNT(*)::int FROM {} WHERE slot_id = %s").format(
                        sql.Identifier(tbl)
                    ),
                    (slot_id,),
                )
                row = cur.fetchone()
                counts[tbl] = int(row[0]) if row is not None else 0
        return OverlaySlotStats(
            slot_id=slot_id,
            active_branches=active,
            released_branches=released,
            row_counts_by_table=counts,
            total_rows=sum(counts.values()),
        )

    @staticmethod
    def total_overlay_rows(conn: psycopg.Connection[Any]) -> int:
        """Return total physical rows across all 12 overlay tables and all 8 slots."""
        total = 0
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            for tbl in OVERLAY_TABLES:
                cur.execute(sql.SQL("SELECT COUNT(*)::int FROM {}").format(sql.Identifier(tbl)))
                row = cur.fetchone()
                total += int(row[0]) if row is not None else 0
        return total

    @classmethod
    @contextmanager
    def batch_scope(
        cls,
        conn_factory: Callable[[], Any],
        *,
        base_company_id: UUID,
        base_snapshot_seq: int,
        count: int,
        slot_id: int = 0,
        prefix: str = "rollout",
    ) -> Iterator[tuple[BranchScope, ...]]:
        """Allocate ``count`` branches in ``slot_id`` and guarantee O(1) ``TRUNCATE`` on exit."""
        with conn_factory() as conn:
            branches = cls.create_batch_branches(
                conn,
                base_company_id=base_company_id,
                base_snapshot_seq=base_snapshot_seq,
                count=count,
                slot_id=slot_id,
                prefix=prefix,
            )
        try:
            yield branches
        finally:
            with conn_factory() as conn:
                cls.truncate_slot(conn, slot_id, force=True)


__all__ = [
    "OVERLAY_SLOT_COUNT",
    "OVERLAY_TABLES",
    "OverlaySlotStats",
    "OverlayStoreAdapter",
    "commit_branch_command",
    "record_branch_rejected_action",
    "record_branch_visibility_receipt",
]
