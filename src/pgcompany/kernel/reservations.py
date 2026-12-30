"""Half-open ``[start_at, end_at)`` resource reservation operations (TC-06 / TC-14).

Backed physically by PostgreSQL ``EXCLUDE USING gist (...) WHERE (is_active)`` on
``resource_reservations`` so overlapping bookings are impossible even under concurrency,
while cancelling a future booking (``is_active = FALSE``) immediately frees its window.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import (
    ActorKind,
    CommandConflictError,
    CompanyNotWritableError,
    EventSpec,
    KernelCommand,
    OriginKind,
    ReservationSpec,
    StaleEpochError,
)
from pgcompany.contracts.simulation import ReservationRecord
from pgcompany.store import kernel_repo, sim_queue_repo, tool_queries


def intervals_overlap(
    left_start: datetime,
    left_end: datetime,
    right_start: datetime,
    right_end: datetime,
) -> bool:
    """Pure half-open ``[start, end)`` overlap test: adjacent ``[a, b)`` & ``[b, c)`` is False."""
    if not (left_start < left_end):
        raise ValueError("Left interval must satisfy start < end")
    if not (right_start < right_end):
        raise ValueError("Right interval must satisfy start < end")
    return left_start < right_end and right_start < left_end


def reserve_resources(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    reservations: Sequence[ReservationSpec],
    commit_seq: int = 0,
) -> None:
    """Insert active resource reservations in deterministic resource order."""
    ordered = sorted(reservations, key=lambda r: (r.resource_id, r.start_at, str(r.reservation_id)))
    for spec in ordered:
        kernel_repo.insert_reservation_row(
            cur, company_id=company_id, spec=spec, commit_seq=commit_seq
        )


def cancel_reservations(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    reservation_ids: Sequence[UUID],
    commit_seq: int | None = None,
) -> int:
    """Deactivate active reservations while retaining causal cancellation seq."""
    cancelled = 0
    for res_id in reservation_ids:
        if kernel_repo.deactivate_reservation_row(
            cur, company_id=company_id, reservation_id=res_id, commit_seq=commit_seq
        ):
            cancelled += 1
    return cancelled


def list_active_reservations(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    resource_ids: Sequence[str] | None = None,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> tuple[ReservationRecord, ...]:
    """Return active ``[start_at, end_at)`` reservations (filtered by resources/window)."""
    return sim_queue_repo.query_active_reservations(
        cur,
        company_id=company_id,
        resource_ids=resource_ids,
        window_start=window_start,
        window_end=window_end,
    )


def is_resource_available(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    resource_id: str,
    start_at: datetime,
    end_at: datetime,
) -> bool:
    """Check whether ``resource_id`` is completely free over half-open ``[start_at, end_at)``."""
    overlapping = sim_queue_repo.query_active_reservations(
        cur,
        company_id=company_id,
        resource_ids=(resource_id,),
        window_start=start_at,
        window_end=end_at,
    )
    return len(overlapping) == 0


def cancel_future_reservations(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    reservation_ids: Sequence[UUID],
    as_of: datetime,
    command_id: str | None = None,
    actor_id: str = "system",
    actor_kind: ActorKind = "system",
    origin_kind: OriginKind = "system",
    allowed_lifecycle_states: Sequence[str] = sim_queue_repo.DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> int:
    """Atomically cancel ONLY future/ongoing active reservations (``end_at > as_of``) via the
    Company Kernel ``commit_command()`` pipeline.

    Allocates a strictly newer ``commit_seq`` (preserving bitemporal history and historical
    ``fork_company()`` snapshots) and records immutable ``events`` / ``action_ledger`` /
    ``command_receipts`` audit rows. Returns ``0`` without bumping ``commit_seq`` if none of
    the supplied reservations are active and strictly after ``as_of``.
    """
    if as_of.tzinfo is None:
        raise ValueError("cancel_future_reservations() requires timezone-aware as_of")
    unique_ids = tuple(sorted(set(reservation_ids), key=str))
    req_digest = canonical_sha256(
        {
            "reservation_ids": [str(rid) for rid in unique_ids],
            "as_of": as_of.astimezone(UTC).isoformat(),
        }
    )

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        company_meta = tool_queries.fetch_company_tool_meta(cur, company_id=company_id)
        if company_meta is None:
            raise CompanyNotWritableError(f"Company {company_id} does not exist")
        _domain_pack, lifecycle_state, current_epoch, current_seq = company_meta
        if current_epoch != worker_epoch:
            raise StaleEpochError(company_id, worker_epoch, current_epoch)
        if lifecycle_state not in allowed_lifecycle_states:
            raise CompanyNotWritableError(
                f"Company {company_id} is in lifecycle_state={lifecycle_state!r} "
                f"(allowed: {tuple(allowed_lifecycle_states)})"
            )

        if command_id is not None:
            existing_row = tool_queries.fetch_command_receipt_row(
                cur, company_id=company_id, command_id=command_id
            )
            if existing_row is not None:
                stored_res = dict(existing_row[3]) if isinstance(existing_row[3], dict) else {}
                if stored_res.get("_cancel_req_sha256") != req_digest:
                    raise CommandConflictError(
                        f"command_id={command_id!r} already committed for different "
                        "cancel_future_reservations payload"
                    )
                return int(stored_res.get("cancelled_reservation_count", 0))

        eligible_ids = sim_queue_repo.fetch_eligible_future_reservation_ids(
            cur,
            company_id=company_id,
            reservation_ids=unique_ids,
            as_of=as_of,
        )

    if not eligible_ids:
        return 0

    from pgcompany.kernel.commit import commit_command

    eff_cmd_id = command_id or f"cancel_future_res:{uuid.uuid4().hex}"
    cmd = KernelCommand(
        company_id=company_id,
        command_id=eff_cmd_id,
        worker_epoch=worker_epoch,
        actor_id=actor_id,
        actor_kind=actor_kind,
        origin_kind=origin_kind,
        observed_seq=current_seq,
        occurred_at=as_of,
        tool_name="cancel_future_reservations",
        expected_versions={},
        cancel_reservation_ids=eligible_ids,
        events=(
            EventSpec(
                event_type="reservations_cancelled",
                payload={
                    "reservation_ids": [str(rid) for rid in eligible_ids],
                    "as_of": as_of.astimezone(UTC).isoformat(),
                },
            ),
        ),
        is_measurable_act=False,
    )
    receipt = commit_command(
        conn,
        cmd,
        allowed_lifecycle_states=allowed_lifecycle_states,
        extra_result={"_cancel_req_sha256": req_digest},
    )
    return int(receipt.result.get("cancelled_reservation_count", 0))


__all__ = [
    "cancel_future_reservations",
    "cancel_reservations",
    "intervals_overlap",
    "is_resource_available",
    "list_active_reservations",
    "reserve_resources",
]
