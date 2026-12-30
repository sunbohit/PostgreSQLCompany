"""Tail write helpers (reservations, edges, obligations, audit) for UNLOGGED Overlay (TC-P1).

Deliberately excluded from ``_STORE_READONLY_MODULES`` (write-capable storage module).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg import errors as pg_errors
from psycopg.types.json import Jsonb
from psycopg.types.range import Range

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import (
    ActorKind,
    CommandReceipt,
    EdgeWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
    OriginKind,
    ReservationConflictError,
    ReservationSpec,
)
from pgcompany.store import _overlay_reads
from pgcompany.store._overlay_writes import require_branch_id


def lock_and_verify_active_branch(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    branch: BranchScope,
) -> None:
    """Lock ``branch_overlay_registry`` row (canonical lock order #1) and verify ``active``."""
    bid = require_branch_id(branch)
    cur.execute(
        """
        SELECT base_company_id, base_snapshot_seq, current_commit_seq, status
          FROM branch_overlay_registry
         WHERE slot_id = %s AND branch_id = %s
           FOR KEY SHARE
        """,
        (branch.slot_id, bid),
    )
    _overlay_reads.validate_active_branch_registry_row(
        cur.fetchone(),
        company_id=company_id,
        branch=branch,
    )


def cancel_branch_reservations(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    reservation_ids: Sequence[UUID],
    commit_seq: int,
    branch: BranchScope,
) -> int:
    bid = require_branch_id(branch)
    cancelled = 0
    for rid in reservation_ids:
        cur.execute(
            """
            UPDATE branch_resource_reservations
               SET is_active = FALSE,
                   cancelled_commit_seq = %s
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND reservation_id = %s AND is_active = TRUE
            """,
            (commit_seq, branch.slot_id, bid, company_id, rid),
        )
        if cur.rowcount > 0:
            cancelled += 1
            continue
        # Check if an active base reservation exists at base_snapshot_seq -> write branch tombstone
        cur.execute(
            """
            SELECT resource_id, occupied_range, activity_kind, owner_event_id, created_commit_seq
              FROM resource_reservations
             WHERE company_id = %s AND reservation_id = %s
               AND created_commit_seq <= %s
               AND (
                   is_active = TRUE
                   OR (cancelled_commit_seq IS NOT NULL AND cancelled_commit_seq > %s)
               )
            """,
            (company_id, rid, branch.base_snapshot_seq, branch.base_snapshot_seq),
        )
        base_row = cur.fetchone()
        if base_row is not None:
            cur.execute(
                """
                INSERT INTO branch_resource_reservations (
                    slot_id, branch_id, reservation_id, company_id, resource_id,
                    occupied_range, activity_kind, owner_event_id, is_active,
                    created_commit_seq, cancelled_commit_seq
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, FALSE, %s, %s)
                ON CONFLICT (slot_id, branch_id, reservation_id)
                DO UPDATE SET
                    is_active = FALSE,
                    cancelled_commit_seq = EXCLUDED.cancelled_commit_seq
                """,
                (
                    branch.slot_id,
                    bid,
                    rid,
                    company_id,
                    str(base_row[0]),
                    base_row[1],
                    str(base_row[2]),
                    str(base_row[3]),
                    int(base_row[4]),
                    commit_seq,
                ),
            )
            cancelled += 1
    return cancelled


def reserve_branch_resources(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    reservations: Sequence[ReservationSpec],
    commit_seq: int,
    branch: BranchScope,
) -> None:
    """Insert reservations into ``branch_resource_reservations`` checking ``base ⊕ branch``."""
    bid = require_branch_id(branch)
    ordered = sorted(reservations, key=lambda r: (r.resource_id, r.start_at, str(r.reservation_id)))
    for spec in ordered:
        # 1. Reject overlap against active non-cancelled base reservations at base_snapshot_seq
        cur.execute(
            """
            SELECT 1
              FROM resource_reservations rr
             WHERE rr.company_id = %s
               AND rr.resource_id = %s
               AND rr.created_commit_seq <= %s
               AND (
                   rr.is_active = TRUE
                   OR (rr.cancelled_commit_seq IS NOT NULL AND rr.cancelled_commit_seq > %s)
               )
               AND rr.occupied_range && tstzrange(%s, %s, '[)')
               AND NOT EXISTS (
                   SELECT 1 FROM branch_resource_reservations br
                    WHERE br.slot_id = %s AND br.branch_id = %s
                      AND br.reservation_id = rr.reservation_id
                      AND br.is_active = FALSE
               )
             LIMIT 1
            """,
            (
                company_id,
                spec.resource_id,
                branch.base_snapshot_seq,
                branch.base_snapshot_seq,
                spec.start_at,
                spec.end_at,
                branch.slot_id,
                bid,
            ),
        )
        if cur.fetchone() is not None:
            raise ReservationConflictError(spec.resource_id, spec.start_at, spec.end_at)

        # 2. Insert into branch_resource_reservations (per-slot partial GiST guards intra-branch!)
        try:
            cur.execute(
                """
                INSERT INTO branch_resource_reservations (
                    slot_id, branch_id, reservation_id, company_id, resource_id,
                    occupied_range, activity_kind, owner_event_id, is_active,
                    created_commit_seq
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, TRUE, %s)
                """,
                (
                    branch.slot_id,
                    bid,
                    spec.reservation_id,
                    company_id,
                    spec.resource_id,
                    Range(spec.start_at, spec.end_at, bounds="[)"),
                    spec.activity_kind,
                    spec.owner_event_id,
                    commit_seq,
                ),
            )
        except pg_errors.ExclusionViolation as exc:
            raise ReservationConflictError(spec.resource_id, spec.start_at, spec.end_at) from exc


def apply_branch_edges_and_obligations(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    commit_seq: int,
    edges: Sequence[EdgeWrite],
    obligations: Sequence[ObligationWrite],
    branch: BranchScope,
) -> None:
    bid = require_branch_id(branch)
    for edge in edges:
        cur.execute(
            """
            UPDATE branch_entity_edges
               SET superseded_seq = %s,
                   superseded_available_at = %s
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND src_entity_id = %s AND edge_kind = %s AND dst_entity_id = %s
               AND superseded_seq IS NULL
            """,
            (
                commit_seq,
                edge.available_at,
                branch.slot_id,
                bid,
                company_id,
                edge.src_entity_id,
                edge.edge_kind,
                edge.dst_entity_id,
            ),
        )
        cur.execute(
            """
            INSERT INTO branch_entity_edges (
                slot_id, branch_id, company_id, src_entity_id, edge_kind, dst_entity_id,
                commit_seq, available_at, is_active, metadata_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                branch.slot_id,
                bid,
                company_id,
                edge.src_entity_id,
                edge.edge_kind,
                edge.dst_entity_id,
                commit_seq,
                edge.available_at,
                edge.is_active,
                Jsonb(edge.metadata),
            ),
        )

    for ob in obligations:
        witness = commit_seq if ob.close_with_witness else None
        cur.execute(
            """
            INSERT INTO branch_obligations (
                slot_id, branch_id, company_id, obligation_id, owner_id, requester_id,
                source_entity_id, obligation_kind, state, due_at, required_artifact,
                witness_commit_seq, cadence_json, updated_commit_seq
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (slot_id, branch_id, obligation_id)
            DO UPDATE SET
                owner_id = EXCLUDED.owner_id,
                requester_id = EXCLUDED.requester_id,
                source_entity_id = EXCLUDED.source_entity_id,
                obligation_kind = EXCLUDED.obligation_kind,
                state = EXCLUDED.state,
                due_at = EXCLUDED.due_at,
                required_artifact = EXCLUDED.required_artifact,
                witness_commit_seq = COALESCE(
                    EXCLUDED.witness_commit_seq, branch_obligations.witness_commit_seq
                ),
                cadence_json = COALESCE(EXCLUDED.cadence_json, branch_obligations.cadence_json),
                updated_commit_seq = EXCLUDED.updated_commit_seq,
                updated_at = now()
            """,
            (
                branch.slot_id,
                bid,
                company_id,
                ob.obligation_id,
                ob.owner_id,
                ob.requester_id,
                ob.source_entity_id,
                ob.obligation_kind,
                ob.state,
                ob.due_at,
                ob.required_artifact,
                witness,
                Jsonb(ob.cadence) if ob.cadence is not None else None,
                commit_seq,
            ),
        )


def insert_branch_audit_tail(
    cur: psycopg.Cursor[Any],
    *,
    command: KernelCommand,
    commit_seq: int,
    payload_sha256: str,
    receipt: CommandReceipt,
    events: Sequence[EventSpec],
    branch: BranchScope,
) -> None:
    bid = require_branch_id(branch)
    for ordinal, ev in enumerate(events):
        cur.execute(
            """
            INSERT INTO branch_events (
                slot_id, branch_id, company_id, commit_seq, event_ordinal, command_id,
                actor_id, origin_kind, event_type, entity_refs, payload_json, occurred_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                branch.slot_id,
                bid,
                command.company_id,
                commit_seq,
                ordinal,
                command.command_id,
                command.actor_id,
                command.origin_kind,
                ev.event_type,
                list(ev.entity_refs),
                Jsonb(ev.payload),
                command.occurred_at,
            ),
        )
    cur.execute(
        """
        INSERT INTO branch_action_ledger (
            slot_id, branch_id, company_id, command_id, actor_id, actor_kind, origin_kind,
            tool_name, action_status, is_measurable_act, commit_seq, occurred_at,
            error_code, payload_sha256
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            branch.slot_id,
            bid,
            command.company_id,
            command.command_id,
            command.actor_id,
            command.actor_kind,
            command.origin_kind,
            command.tool_name,
            command.status,
            command.is_measurable_act,
            commit_seq,
            command.occurred_at,
            receipt.error_code,
            payload_sha256,
        ),
    )
    cur.execute(
        """
        INSERT INTO branch_command_receipts (
            slot_id, branch_id, company_id, command_id, payload_sha256, status,
            commit_seq, error_code, result_json
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            branch.slot_id,
            bid,
            command.company_id,
            command.command_id,
            payload_sha256,
            receipt.status,
            commit_seq,
            receipt.error_code,
            Jsonb(receipt.result),
        ),
    )


def insert_branch_rejected_action(
    cur: psycopg.Cursor[Any],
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
    bid = require_branch_id(branch)
    lock_and_verify_active_branch(cur, company_id=company_id, branch=branch)
    cur.execute(
        """
        INSERT INTO branch_action_ledger (
            slot_id, branch_id, company_id, command_id, actor_id, actor_kind, origin_kind,
            tool_name, action_status, is_measurable_act, commit_seq, occurred_at,
            error_code, payload_sha256
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'rejected', %s, NULL, %s, %s, %s)
        """,
        (
            branch.slot_id,
            bid,
            company_id,
            command_id,
            actor_id,
            actor_kind,
            origin_kind,
            tool_name,
            is_measurable_act,
            occurred_at,
            error_code,
            payload_sha256,
        ),
    )


def insert_branch_visibility_receipt(
    cur: psycopg.Cursor[Any],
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
    bid = require_branch_id(branch)
    lock_and_verify_active_branch(cur, company_id=company_id, branch=branch)
    cur.execute(
        """
        INSERT INTO branch_visibility_receipts (
            slot_id, branch_id, company_id, principal_id, entity_id, version,
            receipt_kind, at_sim_time, commit_seq
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (slot_id, branch_id, principal_id, entity_id, version, receipt_kind)
        DO NOTHING
        """,
        (
            branch.slot_id,
            bid,
            company_id,
            principal_id,
            entity_id,
            version,
            receipt_kind,
            at_sim_time,
            commit_seq,
        ),
    )
