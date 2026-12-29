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
    world_id: UUID,
    reservations: Sequence[ReservationSpec],
) -> None:
    """Insert active resource reservations in deterministic resource order."""
    ordered = sorted(reservations, key=lambda r: (r.resource_id, r.start_at, str(r.reservation_id)))
    for spec in ordered:
        kernel_repo.insert_reservation_row(cur, world_id=world_id, spec=spec)


def cancel_reservations(
    cur: psycopg.Cursor[Any],
    *,
    world_id: UUID,
    reservation_ids: Sequence[UUID],
) -> int:
    """Deactivate future/active reservations while retaining audit history."""
    cancelled = 0
    for res_id in reservation_ids:
        if kernel_repo.deactivate_reservation_row(cur, world_id=world_id, reservation_id=res_id):
            cancelled += 1
    return cancelled
