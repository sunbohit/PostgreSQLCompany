"""Half-open ``[start_at, end_at)`` resource reservation operations (TC-06).

Backed physically by PostgreSQL ``EXCLUDE USING gist (...) WHERE (is_active)`` on
``resource_reservations`` so overlapping bookings are impossible even under concurrency.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.kernel import ReservationSpec
from pgcompany.store import kernel_repo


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
    """Deactivate future/active reservations while retaining causal cancellation seq."""
    cancelled = 0
    for res_id in reservation_ids:
        if kernel_repo.deactivate_reservation_row(
            cur, company_id=company_id, reservation_id=res_id, commit_seq=commit_seq
        ):
            cancelled += 1
    return cancelled
