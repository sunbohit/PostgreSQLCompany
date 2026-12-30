"""Half-open ``[start_at, end_at)`` resource reservation operations (TC-06 / TC-14).

Backed physically by PostgreSQL ``EXCLUDE USING gist (...) WHERE (is_active)`` on
``resource_reservations`` so overlapping bookings are impossible even under concurrency,
while cancelling a future booking (``is_active = FALSE``) immediately frees its window.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.kernel import ReservationSpec
from pgcompany.contracts.simulation import ReservationRecord
from pgcompany.store import kernel_repo, sim_queue_repo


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
    allowed_lifecycle_states: Sequence[str] = sim_queue_repo.DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> int:
    """Fenced transaction cancelling ONLY future/ongoing active reservations (``end_at > as_of``).

    Releasing ``is_active = FALSE`` immediately frees the ``tstzrange`` GiST exclusion slot so
    the same ``[start, end)`` window can be re-booked.
    """
    with conn.transaction(), conn.cursor() as cur:
        _epoch, current_seq, _clock, _horizon = sim_queue_repo.lock_company_clock_and_epoch(
            cur,
            company_id=company_id,
            worker_epoch=worker_epoch,
            allowed_states=allowed_lifecycle_states,
        )
        return sim_queue_repo.cancel_future_reservation_rows(
            cur,
            company_id=company_id,
            reservation_ids=reservation_ids,
            as_of=as_of,
            commit_seq=current_seq,
        )


__all__ = [
    "cancel_future_reservations",
    "cancel_reservations",
    "intervals_overlap",
    "is_resource_available",
    "list_active_reservations",
    "reserve_resources",
]
