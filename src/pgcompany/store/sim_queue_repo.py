"""PostgreSQL repository for ``sim_event_queue``, virtual clock & resource intervals (TC-14).

Intentionally excluded from ``_STORE_READONLY_MODULES`` in ``scripts/check_architecture.py``
so ``agents/``, ``evaluation/``, and ``operations/`` cannot mutate the discrete event queue
or virtual clock directly. Belongs to ``pgcompany.store`` (imports only ``contracts.*`` and
``store.*``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb
from psycopg.types.range import Range

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import CompanyNotWritableError, StaleEpochError
from pgcompany.contracts.simulation import (
    VALID_PHASES,
    BarrierOrderingError,
    ClockRegressionError,
    ReservationRecord,
    SimEvent,
    SimEventConflictError,
    SimEventStatus,
)

DEFAULT_SCHEDULER_WRITABLE_STATES: tuple[str, ...] = ("running", "initializing")


def _require_aware(dt: datetime, field_name: str) -> None:
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware")


def _event_canonical_digest(
    *,
    scheduled_time: datetime,
    phase: int,
    event_kind: str,
    actor_id: str | None,
    payload: Mapping[str, Any],
) -> str:
    return canonical_sha256(
        {
            "scheduled_time": scheduled_time.astimezone(UTC).isoformat(),
            "phase": phase,
            "event_kind": event_kind,
            "actor_id": actor_id,
            "payload": dict(payload),
        }
    )


def _row_to_sim_event(row: tuple[Any, ...], *, replayed: bool = False) -> SimEvent:
    return SimEvent(
        company_id=UUID(str(row[0])),
        scheduled_time=row[1],
        phase=int(row[2]),
        reserved_seq=int(row[3]),
        event_kind=str(row[4]),
        actor_id=str(row[5]) if row[5] is not None else None,
        dedup_token=str(row[6]),
        payload=dict(row[7]) if isinstance(row[7], dict) else {},
        status=cast(SimEventStatus, str(row[8])),
        created_commit_seq=int(row[9]),
        completed_commit_seq=int(row[10]) if row[10] is not None else None,
        replayed=replayed,
    )


def lock_company_clock_and_epoch(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    allowed_states: Sequence[str] = DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> tuple[int, int, datetime, datetime]:
    """Lock ``companies`` row, enforce fencing epoch & writable state.

    Returns ``(current_epoch, current_commit_seq, sim_clock, horizon_end)``.
    """
    cur.execute(
        """
        SELECT current_epoch, current_commit_seq, lifecycle_state, sim_clock, horizon_end
          FROM companies
         WHERE company_id = %s
           FOR UPDATE
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        raise CompanyNotWritableError(f"Company {company_id} does not exist")
    current_epoch = int(row[0])
    current_commit_seq = int(row[1])
    lifecycle_state = str(row[2])
    sim_clock: datetime = row[3]
    horizon_end: datetime = row[4]

    if current_epoch != worker_epoch:
        raise StaleEpochError(company_id, worker_epoch, current_epoch)
    if lifecycle_state not in allowed_states:
        raise CompanyNotWritableError(
            f"Company {company_id} is in lifecycle_state={lifecycle_state!r} "
            f"(allowed: {tuple(allowed_states)})"
        )
    return current_epoch, current_commit_seq, sim_clock, horizon_end


def allocate_event_seqs(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    count: int,
) -> tuple[int, ...]:
    """Allocate ``count`` monotonic ``reserved_seq`` values from ``companies.next_event_seq``.

    Caller MUST hold ``FOR UPDATE`` on the ``companies`` row. Uses ``GREATEST`` with existing
    ``MAX(reserved_seq)`` so cloned/forked or migrated rows can never collide.
    """
    if count <= 0:
        return ()
    cur.execute(
        """
        UPDATE companies
           SET next_event_seq = GREATEST(
                   next_event_seq,
                   COALESCE(
                       (SELECT MAX(reserved_seq) FROM sim_event_queue WHERE company_id = %s),
                       0
                   )
               ) + %s
         WHERE company_id = %s
        RETURNING next_event_seq
        """,
        (company_id, count, company_id),
    )
    row = cur.fetchone()
    if row is None:
        raise CompanyNotWritableError(f"Company {company_id} not found during event seq alloc")
    end_seq = int(row[0])
    start_seq = end_seq - count + 1
    return tuple(range(start_seq, end_seq + 1))


def enqueue_sim_event(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    scheduled_time: datetime,
    phase: int,
    event_kind: str,
    dedup_token: str,
    payload: Mapping[str, Any] | None = None,
    actor_id: str | None = None,
    reserved_seq: int | None = None,
    allowed_states: Sequence[str] = DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> SimEvent:
    """Idempotently enqueue one discrete event in ``sim_event_queue`` with monotonic seq."""
    _require_aware(scheduled_time, "scheduled_time")
    if phase not in VALID_PHASES:
        raise ValueError(f"Unsupported phase={phase!r}; expected one of {VALID_PHASES}")
    if not event_kind.strip():
        raise ValueError("event_kind must be non-empty")
    if not dedup_token.strip():
        raise ValueError("dedup_token must be non-empty")
    if reserved_seq is not None and (type(reserved_seq) is not int or reserved_seq < 1):
        raise ValueError(f"reserved_seq must be positive int or None, got {reserved_seq!r}")

    clean_payload = dict(payload) if payload is not None else {}
    _epoch, commit_seq, sim_clock, _horizon_end = lock_company_clock_and_epoch(
        cur,
        company_id=company_id,
        worker_epoch=worker_epoch,
        allowed_states=allowed_states,
    )

    # Idempotency check on (company_id, dedup_token) BEFORE allocating a new reserved_seq
    cur.execute(
        """
        SELECT company_id, scheduled_time, phase, reserved_seq, event_kind,
               actor_id, dedup_token, payload_json, status,
               created_commit_seq, completed_commit_seq
          FROM sim_event_queue
         WHERE company_id = %s AND dedup_token = %s
        """,
        (company_id, dedup_token),
    )
    existing = cur.fetchone()
    if existing is not None:
        existing_ev = _row_to_sim_event(existing, replayed=True)
        existing_dig = _event_canonical_digest(
            scheduled_time=existing_ev.scheduled_time,
            phase=existing_ev.phase,
            event_kind=existing_ev.event_kind,
            actor_id=existing_ev.actor_id,
            payload=existing_ev.payload,
        )
        new_dig = _event_canonical_digest(
            scheduled_time=scheduled_time,
            phase=phase,
            event_kind=event_kind,
            actor_id=actor_id,
            payload=clean_payload,
        )
        if existing_dig != new_dig:
            raise SimEventConflictError(
                f"dedup_token={dedup_token!r} already exists in sim_event_queue with different "
                "canonical event content"
            )
        return existing_ev

    if scheduled_time < sim_clock:
        raise ClockRegressionError(
            f"Cannot enqueue event {dedup_token!r} at {scheduled_time.isoformat()} "
            f"before current sim_clock {sim_clock.isoformat()}"
        )

    if reserved_seq is None:
        assigned_seq = allocate_event_seqs(cur, company_id=company_id, count=1)[0]
    else:
        assigned_seq = reserved_seq
        cur.execute(
            """
            UPDATE companies
               SET next_event_seq = GREATEST(next_event_seq, %s)
             WHERE company_id = %s
            """,
            (assigned_seq, company_id),
        )

    cur.execute(
        """
        INSERT INTO sim_event_queue (
            company_id, scheduled_time, phase, reserved_seq,
            event_kind, actor_id, dedup_token, payload_json, status,
            created_commit_seq
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s)
        """,
        (
            company_id,
            scheduled_time,
            phase,
            assigned_seq,
            event_kind,
            actor_id,
            dedup_token,
            Jsonb(clean_payload),
            commit_seq,
        ),
    )
    return SimEvent(
        company_id=company_id,
        scheduled_time=scheduled_time,
        phase=phase,
        reserved_seq=assigned_seq,
        event_kind=event_kind,
        actor_id=actor_id,
        dedup_token=dedup_token,
        payload=clean_payload,
        status="pending",
        created_commit_seq=commit_seq,
        completed_commit_seq=None,
        replayed=False,
    )


def recover_in_flight_events(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    allowed_states: Sequence[str] = DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> int:
    """Requeue crashed ``in_flight`` rows back to ``pending`` without touching ``done`` rows."""
    lock_company_clock_and_epoch(
        cur,
        company_id=company_id,
        worker_epoch=worker_epoch,
        allowed_states=allowed_states,
    )
    cur.execute(
        """
        UPDATE sim_event_queue
           SET status = 'pending'
         WHERE company_id = %s
           AND status = 'in_flight'
        """,
        (company_id,),
    )
    return int(cur.rowcount)


def fetch_company_clock_and_horizon(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, datetime, datetime]:
    """Read ``(current_commit_seq, sim_clock, horizon_end)`` in a read-only transaction."""
    cur.execute(
        """
        SELECT current_commit_seq, sim_clock, horizon_end
          FROM companies
         WHERE company_id = %s
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        raise CompanyNotWritableError(f"Company {company_id} does not exist")
    return int(row[0]), row[1], row[2]


def peek_next_due_timestamp(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    up_to: datetime | None = None,
) -> datetime | None:
    """O(log N) lookup of earliest unresolved timestamp via ``idx_sim_event_queue_pending``."""
    if up_to is not None:
        _require_aware(up_to, "up_to")
        cur.execute(
            """
            SELECT scheduled_time
              FROM sim_event_queue
             WHERE company_id = %s
               AND status IN ('pending', 'in_flight')
               AND scheduled_time <= %s
             ORDER BY scheduled_time ASC
             LIMIT 1
            """,
            (company_id, up_to),
        )
    else:
        cur.execute(
            """
            SELECT scheduled_time
              FROM sim_event_queue
             WHERE company_id = %s
               AND status IN ('pending', 'in_flight')
             ORDER BY scheduled_time ASC
             LIMIT 1
            """,
            (company_id,),
        )
    row = cur.fetchone()
    if row is None:
        return None
    val: datetime = row[0]
    return val


def count_pending_events(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    up_to: datetime | None = None,
) -> int:
    if up_to is not None:
        _require_aware(up_to, "up_to")
        cur.execute(
            """
            SELECT count(*)
              FROM sim_event_queue
             WHERE company_id = %s
               AND status IN ('pending', 'in_flight')
               AND scheduled_time <= %s
            """,
            (company_id, up_to),
        )
    else:
        cur.execute(
            """
            SELECT count(*)
              FROM sim_event_queue
             WHERE company_id = %s
               AND status IN ('pending', 'in_flight')
            """,
            (company_id,),
        )
    row = cur.fetchone()
    return int(row[0]) if row is not None else 0


def peek_earliest_unresolved_phase_at(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    scheduled_time: datetime,
) -> tuple[int, SimEventStatus, int] | None:
    """Return ``(phase, status, reserved_seq)`` of the earliest unresolved event at ``T``.

    Prioritizes ``in_flight`` ahead of ``pending`` within the same ``phase`` so unrecovered
    in-flight rows are immediately surfaced instead of being masked by later phases.
    """
    _require_aware(scheduled_time, "scheduled_time")
    cur.execute(
        """
        SELECT phase, status, reserved_seq
          FROM sim_event_queue
         WHERE company_id = %s
           AND scheduled_time = %s
           AND status IN ('pending', 'in_flight')
         ORDER BY phase ASC,
                  CASE WHEN status = 'in_flight' THEN 0 ELSE 1 END ASC,
                  reserved_seq ASC
         LIMIT 1
        """,
        (company_id, scheduled_time),
    )
    row = cur.fetchone()
    if row is None:
        return None
    return int(row[0]), cast(SimEventStatus, str(row[1])), int(row[2])


def advance_sim_clock_if_clear(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    target_time: datetime,
    allowed_states: Sequence[str] = DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> tuple[datetime, datetime]:
    """Atomically advance ``companies.sim_clock`` to ``target_time`` ONLY if no earlier
    unresolved ``pending`` / ``in_flight`` events exist (DB-level Causal Barrier guard).

    Returns ``(prev_sim_clock, target_time)``.
    """
    _require_aware(target_time, "target_time")
    _epoch, _seq, prev_clock, _horizon_end = lock_company_clock_and_epoch(
        cur,
        company_id=company_id,
        worker_epoch=worker_epoch,
        allowed_states=allowed_states,
    )
    if target_time < prev_clock:
        raise ClockRegressionError(
            f"Cannot regress sim_clock from {prev_clock.isoformat()} to {target_time.isoformat()}"
        )
    cur.execute(
        """
        SELECT scheduled_time, phase, reserved_seq, status
          FROM sim_event_queue
         WHERE company_id = %s
           AND status IN ('pending', 'in_flight')
           AND scheduled_time < %s
         ORDER BY scheduled_time ASC, phase ASC, reserved_seq ASC
         LIMIT 1
        """,
        (company_id, target_time),
    )
    blocker = cur.fetchone()
    if blocker is not None:
        raise BarrierOrderingError(
            f"Cannot advance sim_clock to {target_time.isoformat()}: unresolved "
            f"{blocker[3]!r} event exists at ({blocker[0].isoformat()}, "
            f"phase={blocker[1]}, seq={blocker[2]})"
        )
    if target_time > prev_clock:
        cur.execute(
            """
            UPDATE companies
               SET sim_clock = %s,
                   updated_at = now()
             WHERE company_id = %s
               AND current_epoch = %s
            """,
            (target_time, company_id, worker_epoch),
        )
    return prev_clock, target_time


def claim_due_phase_batch(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    scheduled_time: datetime,
    phase: int,
    allowed_states: Sequence[str] = DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> tuple[int, tuple[SimEvent, ...]]:
    """Claim all ``pending`` rows at ``(company_id, scheduled_time, phase)`` in ``reserved_seq``
    order, transitioning them to ``in_flight`` inside a fenced transaction.

    Refuses if any unresolved event exists strictly earlier in ``(scheduled_time, phase)`` order.
    """
    _require_aware(scheduled_time, "scheduled_time")
    if phase not in VALID_PHASES:
        raise ValueError(f"Unsupported phase={phase!r}")
    _epoch, current_commit_seq, sim_clock, _horizon_end = lock_company_clock_and_epoch(
        cur,
        company_id=company_id,
        worker_epoch=worker_epoch,
        allowed_states=allowed_states,
    )
    if scheduled_time < sim_clock:
        raise ClockRegressionError(
            f"Cannot claim phase batch at {scheduled_time.isoformat()} "
            f"< current sim_clock {sim_clock.isoformat()}"
        )

    cur.execute(
        """
        SELECT scheduled_time, phase, reserved_seq, status
          FROM sim_event_queue
         WHERE company_id = %s
           AND status IN ('pending', 'in_flight')
           AND (
                scheduled_time < %s
                OR (scheduled_time = %s AND phase < %s)
                OR (scheduled_time = %s AND phase = %s AND status = 'in_flight')
           )
         ORDER BY scheduled_time ASC, phase ASC, reserved_seq ASC
         LIMIT 1
        """,
        (company_id, scheduled_time, scheduled_time, phase, scheduled_time, phase),
    )
    blocker = cur.fetchone()
    if blocker is not None:
        raise BarrierOrderingError(
            f"Cannot claim ({scheduled_time.isoformat()}, phase={phase}): unresolved "
            f"{blocker[3]!r} event at ({blocker[0].isoformat()}, phase={blocker[1]}, "
            f"seq={blocker[2]}) must converge or be recovered first"
        )

    cur.execute(
        """
        UPDATE sim_event_queue
           SET status = 'in_flight'
         WHERE company_id = %s
           AND scheduled_time = %s
           AND phase = %s
           AND status = 'pending'
        RETURNING company_id, scheduled_time, phase, reserved_seq, event_kind,
                  actor_id, dedup_token, payload_json, status,
                  created_commit_seq, completed_commit_seq
        """,
        (company_id, scheduled_time, phase),
    )
    rows = cur.fetchall()
    claimed = sorted((_row_to_sim_event(r) for r in rows), key=lambda e: e.reserved_seq)
    return current_commit_seq, tuple(claimed)


def revert_in_flight_batch_to_pending(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    dedup_tokens: Sequence[str],
    allowed_states: Sequence[str] = DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> int:
    """Revert a halted barrier's ``in_flight`` rows back to ``pending`` (zero partial commits)."""
    if not dedup_tokens:
        return 0
    lock_company_clock_and_epoch(
        cur,
        company_id=company_id,
        worker_epoch=worker_epoch,
        allowed_states=allowed_states,
    )
    cur.execute(
        """
        UPDATE sim_event_queue
           SET status = 'pending'
         WHERE company_id = %s
           AND dedup_token = ANY(%s)
           AND status = 'in_flight'
        """,
        (company_id, list(dedup_tokens)),
    )
    return int(cur.rowcount)


def mark_sim_event_status(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    dedup_token: str,
    new_status: SimEventStatus,
    completed_commit_seq: int | None = None,
    allowed_states: Sequence[str] = DEFAULT_SCHEDULER_WRITABLE_STATES,
) -> bool:
    """Fenced transition of an ``in_flight`` (or ``pending``) event to ``done`` or ``missed``."""
    if new_status not in ("done", "missed"):
        raise ValueError(f"mark_sim_event_status requires 'done' or 'missed', got {new_status!r}")
    lock_company_clock_and_epoch(
        cur,
        company_id=company_id,
        worker_epoch=worker_epoch,
        allowed_states=allowed_states,
    )
    cur.execute(
        """
        UPDATE sim_event_queue
           SET status = %s,
               completed_commit_seq = COALESCE(%s, completed_commit_seq)
         WHERE company_id = %s
           AND dedup_token = %s
           AND status IN ('pending', 'in_flight')
        """,
        (new_status, completed_commit_seq, company_id, dedup_token),
    )
    return int(cur.rowcount) > 0


def list_sim_events(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    statuses: Sequence[SimEventStatus] | None = None,
) -> tuple[SimEvent, ...]:
    """List ``sim_event_queue`` rows in strict ``(scheduled_time, phase, reserved_seq)`` order."""
    if statuses is not None:
        cur.execute(
            """
            SELECT company_id, scheduled_time, phase, reserved_seq, event_kind,
                   actor_id, dedup_token, payload_json, status,
                   created_commit_seq, completed_commit_seq
              FROM sim_event_queue
             WHERE company_id = %s
               AND status = ANY(%s)
             ORDER BY scheduled_time ASC, phase ASC, reserved_seq ASC
            """,
            (company_id, list(statuses)),
        )
    else:
        cur.execute(
            """
            SELECT company_id, scheduled_time, phase, reserved_seq, event_kind,
                   actor_id, dedup_token, payload_json, status,
                   created_commit_seq, completed_commit_seq
              FROM sim_event_queue
             WHERE company_id = %s
             ORDER BY scheduled_time ASC, phase ASC, reserved_seq ASC
            """,
            (company_id,),
        )
    return tuple(_row_to_sim_event(r) for r in cur.fetchall())


def query_active_reservations(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    resource_ids: Sequence[str] | None = None,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> tuple[ReservationRecord, ...]:
    """Query active half-open ``[start_at, end_at)`` reservations using PG ``&&`` overlap."""
    clauses = ["company_id = %s", "is_active = TRUE"]
    params: list[Any] = [company_id]
    if resource_ids is not None:
        if not resource_ids:
            return ()
        clauses.append("resource_id = ANY(%s)")
        params.append(list(resource_ids))
    if window_start is not None or window_end is not None:
        if window_start is None or window_end is None:
            raise ValueError("window_start and window_end must both be supplied together")
        _require_aware(window_start, "window_start")
        _require_aware(window_end, "window_end")
        if not (window_start < window_end):
            raise ValueError("Reservation query window requires window_start < window_end")
        clauses.append("occupied_range && %s")
        params.append(Range[datetime](window_start, window_end, bounds="[)"))

    where_sql = " AND ".join(clauses)
    cur.execute(
        f"""
        SELECT reservation_id, company_id, resource_id,
               lower(occupied_range), upper(occupied_range),
               activity_kind, owner_event_id, is_active,
               created_commit_seq, cancelled_commit_seq
          FROM resource_reservations
         WHERE {where_sql}
         ORDER BY lower(occupied_range) ASC, resource_id ASC, reservation_id ASC
        """,  # noqa: S608
        tuple(params),
    )
    out: list[ReservationRecord] = []
    for row in cur.fetchall():
        out.append(
            ReservationRecord(
                reservation_id=UUID(str(row[0])),
                company_id=UUID(str(row[1])),
                resource_id=str(row[2]),
                start_at=row[3],
                end_at=row[4],
                activity_kind=str(row[5]),
                owner_event_id=str(row[6]),
                is_active=bool(row[7]),
                created_commit_seq=int(row[8]),
                cancelled_commit_seq=int(row[9]) if row[9] is not None else None,
            )
        )
    return tuple(out)


def fetch_eligible_future_reservation_ids(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    reservation_ids: Sequence[UUID],
    as_of: datetime,
) -> tuple[UUID, ...]:
    """Return active reservation IDs whose ``upper(occupied_range) > as_of`` (sorted)."""
    _require_aware(as_of, "as_of")
    if not reservation_ids:
        return ()
    cur.execute(
        """
        SELECT reservation_id
          FROM resource_reservations
         WHERE company_id = %s
           AND reservation_id = ANY(%s)
           AND is_active = TRUE
           AND upper(occupied_range) > %s
         ORDER BY reservation_id ASC
        """,
        (company_id, list(reservation_ids), as_of),
    )
    return tuple(UUID(str(r[0])) for r in cur.fetchall())
