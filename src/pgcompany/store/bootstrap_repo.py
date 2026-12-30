"""PostgreSQL transactional repository for 5-step Bootstrap, Work Supply & Continuation (TC-15).

Excluded from ``_STORE_READONLY_MODULES`` in ``scripts/check_architecture.py`` so ``agents/``,
``evaluation/``, and ``operations/`` cannot bypass ``simulation.bootstrap`` / ``kernel``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, cast
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from pgcompany.contracts.bootstrap import (
    DeliveryMetricsReport,
    ObligationLedgerEntry,
)
from pgcompany.contracts.kernel import ActorKind, ObligationKind

_WITH_RECURSIVE_CYCLE_CHECK_SQL = """
WITH RECURSIVE reporting_walk(start_actor, cur_actor, depth, path, is_cycle) AS (
    SELECT e.src_entity_id,
           e.dst_entity_id,
           1,
           ARRAY[e.src_entity_id, e.dst_entity_id]::text[],
           (e.src_entity_id = e.dst_entity_id)
      FROM entity_edges e
     WHERE e.company_id = %s
       AND e.edge_kind = 'reports_to'
       AND e.superseded_seq IS NULL
       AND e.is_active = TRUE
    UNION ALL
    SELECT rw.start_actor,
           e.dst_entity_id,
           rw.depth + 1,
           rw.path || e.dst_entity_id,
           (e.dst_entity_id = ANY(rw.path))
      FROM reporting_walk rw
      JOIN entity_edges e
        ON e.company_id = %s
       AND e.edge_kind = 'reports_to'
       AND e.superseded_seq IS NULL
       AND e.is_active = TRUE
       AND e.src_entity_id = rw.cur_actor
     WHERE NOT rw.is_cycle
       AND rw.depth < 128
)
SELECT path
  FROM reporting_walk
 WHERE is_cycle = TRUE
 ORDER BY array_length(path, 1) ASC, path ASC
 LIMIT 1
"""


def insert_company_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    org_name: str,
    domain_pack: str,
    domain_pack_ver: str,
    lifecycle_state: str,
    sim_clock: datetime,
    horizon_end: datetime,
    schema_version: str,
    policy_version: str,
    config_json: Mapping[str, Any],
) -> None:
    cur.execute(
        """
        INSERT INTO companies (
            company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
            current_epoch, current_commit_seq, sim_clock, horizon_end,
            schema_version, policy_version, config_json
        ) VALUES (%s, %s, %s, %s, %s, 1, 0, %s, %s, %s, %s, %s)
        """,
        (
            company_id,
            org_name,
            domain_pack,
            domain_pack_ver,
            lifecycle_state,
            sim_clock,
            horizon_end,
            schema_version,
            policy_version,
            Jsonb(dict(config_json)),
        ),
    )
    cur.execute(
        """
        INSERT INTO company_index_watermarks (company_id, bm25_seq, embed_seq)
        VALUES (%s, 0, 0)
        ON CONFLICT (company_id) DO NOTHING
        """,
        (company_id,),
    )


def upsert_actor_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    actor_kind: ActorKind,
    display_name: str,
    role_title: str,
    timezone: str,
    work_schedule_json: Mapping[str, Any],
    profile_json: Mapping[str, Any],
    is_active: bool = True,
) -> None:
    cur.execute(
        """
        INSERT INTO actors (
            company_id, actor_id, actor_kind, display_name, role_title,
            timezone, work_schedule_json, profile_json, is_active
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (company_id, actor_id)
        DO UPDATE SET
            display_name = EXCLUDED.display_name,
            role_title = EXCLUDED.role_title,
            timezone = EXCLUDED.timezone,
            work_schedule_json = EXCLUDED.work_schedule_json,
            profile_json = EXCLUDED.profile_json,
            is_active = EXCLUDED.is_active
        """,
        (
            company_id,
            actor_id,
            actor_kind,
            display_name,
            role_title,
            timezone,
            Jsonb(dict(work_schedule_json)),
            Jsonb(dict(profile_json)),
            is_active,
        ),
    )


def update_actor_role_title(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    role_title: str,
) -> None:
    cur.execute(
        "UPDATE actors SET role_title = %s WHERE company_id = %s AND actor_id = %s",
        (role_title, company_id, actor_id),
    )


def deactivate_actor_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
) -> None:
    cur.execute(
        "UPDATE actors SET is_active = FALSE WHERE company_id = %s AND actor_id = %s",
        (company_id, actor_id),
    )


def set_company_lifecycle_state(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    new_state: str,
) -> None:
    cur.execute(
        """
        UPDATE companies
           SET lifecycle_state = %s,
               updated_at = now()
         WHERE company_id = %s
           AND current_epoch = %s
        """,
        (new_state, company_id, worker_epoch),
    )


def update_company_horizon_and_config(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    sim_clock: datetime,
    horizon_end: datetime,
    config_json: Mapping[str, Any],
) -> None:
    cur.execute(
        """
        UPDATE companies
           SET sim_clock = %s,
               horizon_end = %s,
               config_json = %s,
               updated_at = now()
         WHERE company_id = %s
        """,
        (sim_clock, horizon_end, Jsonb(dict(config_json)), company_id),
    )


def detect_reporting_cycle_sql(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[str, ...] | None:
    """Verify reporting-tree acyclicity directly in PostgreSQL via ``WITH RECURSIVE``."""
    cur.execute(_WITH_RECURSIVE_CYCLE_CHECK_SQL, (company_id, company_id))
    row = cur.fetchone()
    if row is None:
        return None
    return tuple(str(x) for x in row[0])


def fetch_company_config_and_clock(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[datetime, datetime, int, str, dict[str, Any]] | None:
    """Return ``(sim_clock, horizon_end, current_commit_seq, lifecycle_state, config_json)``."""
    cur.execute(
        """
        SELECT sim_clock, horizon_end, current_commit_seq, lifecycle_state, config_json
          FROM companies
         WHERE company_id = %s
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    cfg = dict(row[4]) if isinstance(row[4], dict) else {}
    return row[0], row[1], int(row[2]), str(row[3]), cfg


def fetch_actor_work_schedules(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    only_active: bool = True,
) -> dict[str, tuple[str, dict[str, Any]]]:
    """Return ``actor_id -> (timezone, work_schedule_json)`` for a company."""
    if only_active:
        cur.execute(
            "SELECT actor_id, timezone, work_schedule_json "
            "FROM actors WHERE company_id = %s AND is_active = TRUE",
            (company_id,),
        )
    else:
        cur.execute(
            "SELECT actor_id, timezone, work_schedule_json FROM actors WHERE company_id = %s",
            (company_id,),
        )
    out: dict[str, tuple[str, dict[str, Any]]] = {}
    for aid, tz_name, ws in cur.fetchall():
        out[str(aid)] = (str(tz_name), dict(ws) if isinstance(ws, dict) else {})
    return out


def fetch_actor_active_group_ids(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
) -> tuple[str, ...]:
    cur.execute(
        """
        SELECT group_id
          FROM group_memberships
         WHERE company_id = %s
           AND member_id = %s
           AND member_kind = 'actor'
           AND superseded_seq IS NULL
           AND is_active = TRUE
         ORDER BY group_id ASC
        """,
        (company_id, actor_id),
    )
    return tuple(str(r[0]) for r in cur.fetchall())


def list_obligations_by_kind(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    kinds: Sequence[ObligationKind] | None = None,
    states: Sequence[str] | None = None,
) -> tuple[ObligationLedgerEntry, ...]:
    clauses = ["company_id = %s"]
    params: list[Any] = [company_id]
    if kinds is not None:
        clauses.append("obligation_kind = ANY(%s)")
        params.append(list(kinds))
    if states is not None:
        clauses.append("state = ANY(%s)")
        params.append(list(states))
    cur.execute(
        f"""
        SELECT obligation_id, owner_id, requester_id, source_entity_id,
               obligation_kind, state, due_at, required_artifact,
               witness_commit_seq, cadence_json
          FROM obligations
         WHERE {" AND ".join(clauses)}
         ORDER BY obligation_id ASC
        """,  # noqa: S608
        tuple(params),
    )
    entries: list[ObligationLedgerEntry] = []
    for r in cur.fetchall():
        entries.append(
            ObligationLedgerEntry(
                obligation_id=str(r[0]),
                owner_id=str(r[1]),
                requester_id=str(r[2]),
                source_entity_id=str(r[3]),
                obligation_kind=cast(ObligationKind, str(r[4])),
                state=str(r[5]),
                due_at=r[6],
                required_artifact=str(r[7]) if r[7] is not None else None,
                witness_commit_seq=int(r[8]) if r[8] is not None else None,
                cadence=dict(r[9]) if isinstance(r[9], dict) else {},
            )
        )
    return tuple(entries)


def update_routine_cadence_state(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    obligation_id: str,
    next_due_at: datetime | None,
    cadence_json: Mapping[str, Any],
) -> None:
    """Roll a recurring Routine obligation's ``cadence_json`` & ``due_at`` (stays ``open``)."""
    cur.execute(
        """
        UPDATE obligations
           SET due_at = %s,
               cadence_json = %s,
               updated_at = now()
         WHERE company_id = %s
           AND obligation_id = %s
           AND obligation_kind = 'routine'
        """,
        (next_due_at, Jsonb(dict(cadence_json)), company_id, obligation_id),
    )


def increment_routine_cycles_completed(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    obligation_id: str,
    completed_at: datetime,
    commit_seq: int | None = None,
) -> bool:
    """Atomically increment ``cadence_json.cycles_completed`` on a recurring Routine."""
    cur.execute(
        """
        UPDATE obligations
           SET cadence_json = COALESCE(cadence_json, '{}'::jsonb) || jsonb_build_object(
                   'cycles_completed',
                   COALESCE((cadence_json->>'cycles_completed')::int, 0) + 1,
                   'last_completed_at', %s::text,
                   'last_completed_commit_seq', %s::bigint
               ),
               updated_at = now()
         WHERE company_id = %s
           AND obligation_id = %s
           AND obligation_kind = 'routine'
        """,
        (completed_at.isoformat(), commit_seq, company_id, obligation_id),
    )
    return int(cur.rowcount) > 0


def fetch_obligation_by_id(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    obligation_id: str,
) -> ObligationLedgerEntry | None:
    """Fetch a single obligation row by ``(company_id, obligation_id)``."""
    cur.execute(
        """
        SELECT obligation_id, owner_id, requester_id, source_entity_id,
               obligation_kind, state, due_at, required_artifact,
               witness_commit_seq, cadence_json
          FROM obligations
         WHERE company_id = %s
           AND obligation_id = %s
        """,
        (company_id, obligation_id),
    )
    r = cur.fetchone()
    if r is None:
        return None
    return ObligationLedgerEntry(
        obligation_id=str(r[0]),
        owner_id=str(r[1]),
        requester_id=str(r[2]),
        source_entity_id=str(r[3]),
        obligation_kind=cast(ObligationKind, str(r[4])),
        state=str(r[5]),
        due_at=r[6],
        required_artifact=str(r[7]) if r[7] is not None else None,
        witness_commit_seq=int(r[8]) if r[8] is not None else None,
        cadence=dict(r[9]) if isinstance(r[9], dict) else {},
    )


def fetch_charter_entity_id(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> str:
    """Return the company's charter ``entity_id`` (falling back to ``'doc:org_charter'``)."""
    cur.execute(
        """
        SELECT entity_id
          FROM entity_versions
         WHERE company_id = %s
           AND entity_type = 'charter'
           AND superseded_seq IS NULL
           AND is_deleted = FALSE
         ORDER BY commit_seq ASC
         LIMIT 1
        """,
        (company_id,),
    )
    row = cur.fetchone()
    return str(row[0]) if row is not None else "doc:org_charter"


def fetch_active_reporting_map(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> dict[str, str]:
    """Return live active ``reports_to`` map ``src_actor_id -> dst_manager_id``."""
    cur.execute(
        """
        SELECT src_entity_id, dst_entity_id
          FROM entity_edges
         WHERE company_id = %s
           AND edge_kind = 'reports_to'
           AND superseded_seq IS NULL
           AND is_active = TRUE
         ORDER BY src_entity_id ASC
        """,
        (company_id,),
    )
    return {str(r[0]): str(r[1]) for r in cur.fetchall()}


def fetch_snapshot_as_of_clock(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    snapshot_seq: int,
    fallback_clock: datetime,
) -> datetime:
    """Resolve the authoritative simulation clock corresponding to ``snapshot_seq``."""
    cur.execute(
        """
        SELECT sim_clock
          FROM company_snapshots
         WHERE company_id = %s
           AND snapshot_seq = %s
         ORDER BY created_at DESC
         LIMIT 1
        """,
        (company_id, snapshot_seq),
    )
    srow = cur.fetchone()
    if srow is not None and srow[0] is not None:
        return cast(datetime, srow[0])

    cur.execute(
        """
        SELECT MAX(occurred_at)
          FROM events
         WHERE company_id = %s
           AND commit_seq <= %s
        """,
        (company_id, snapshot_seq),
    )
    erow = cur.fetchone()
    if erow is not None and erow[0] is not None:
        return cast(datetime, erow[0])
    return fallback_clock


def query_delivery_metrics(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    as_of: datetime,
) -> DeliveryMetricsReport:
    """Compute strictly separated one-shot delivery metrics vs Routine maintenance metrics."""
    # One-shot deliverables: explicitly EXCLUDE obligation_kind = 'routine'!
    cur.execute(
        """
        SELECT count(*) AS total,
               count(*) FILTER (WHERE state = 'done') AS done_cnt,
               count(*) FILTER (WHERE state = 'open') AS open_cnt,
               count(*) FILTER (WHERE state = 'waiting') AS waiting_cnt,
               count(*) FILTER (WHERE state = 'missed') AS missed_cnt,
               count(*) FILTER (WHERE state = 'cancelled') AS cancelled_cnt,
               count(*) FILTER (
                   WHERE state IN ('open', 'waiting')
                     AND due_at IS NOT NULL
                     AND due_at < %s
               ) AS overdue_cnt
          FROM obligations
         WHERE company_id = %s
           AND obligation_kind <> 'routine'
        """,
        (as_of, company_id),
    )
    row = cur.fetchone()
    oneshot_total = int(row[0]) if row else 0
    oneshot_done = int(row[1]) if row else 0
    oneshot_open = int(row[2]) if row else 0
    oneshot_waiting = int(row[3]) if row else 0
    oneshot_missed = int(row[4]) if row else 0
    oneshot_cancelled = int(row[5]) if row else 0
    oneshot_overdue = int(row[6]) if row else 0

    denom = max(0, oneshot_total - oneshot_cancelled)
    comp_rate = round(oneshot_done / denom, 4) if denom > 0 else 0.0
    overdue_rate = round((oneshot_overdue + oneshot_missed) / denom, 4) if denom > 0 else 0.0

    # Recurring routines counted ONLY in their own ledger
    cur.execute(
        """
        SELECT count(*) AS r_total,
               count(*) FILTER (WHERE state IN ('open', 'waiting')) AS r_active,
               COALESCE(
                   SUM(COALESCE((cadence_json->>'cycles_triggered')::int, 0)),
                   0
               ) AS cycles_triggered,
               COALESCE(
                   SUM(COALESCE((cadence_json->>'cycles_completed')::int, 0)),
                   0
               ) AS cycles_completed
          FROM obligations
         WHERE company_id = %s
           AND obligation_kind = 'routine'
        """,
        (company_id,),
    )
    rrow = cur.fetchone()
    return DeliveryMetricsReport(
        company_id=company_id,
        as_of=as_of,
        oneshot_total=oneshot_total,
        oneshot_done=oneshot_done,
        oneshot_open=oneshot_open,
        oneshot_waiting=oneshot_waiting,
        oneshot_missed=oneshot_missed,
        oneshot_cancelled=oneshot_cancelled,
        oneshot_overdue=oneshot_overdue,
        oneshot_completion_rate=comp_rate,
        oneshot_overdue_rate=overdue_rate,
        routine_total=int(rrow[0]) if rrow else 0,
        routine_active=int(rrow[1]) if rrow else 0,
        routine_cycles_triggered=int(rrow[2]) if rrow else 0,
        routine_cycles_completed=int(rrow[3]) if rrow else 0,
    )


def clear_stale_continuation_queue_and_reservations(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    new_start_time: datetime,
) -> tuple[int, int]:
    """Purge obsolete pre-start & old-period work-supply queue rows while keeping valid future
    long-action completion events AND preserving historical Q1 ``resource_reservations`` intact.

    Historical Q1 reservations with ``upper(occupied_range) <= new_start_time`` NEVER overlap
    Q2 ``[start, end)`` bookings under PostgreSQL ``tstzrange`` GiST exclusion, so we preserve
    them unmodified for full historical audit fidelity.
    """
    cur.execute(
        """
        DELETE FROM sim_event_queue
         WHERE company_id = %s
           AND status IN ('pending', 'in_flight')
           AND (
                scheduled_time < %s
                OR event_kind = ANY(%s)
           )
        """,
        (
            company_id,
            new_start_time,
            [
                "routine_due",
                "routine_check",
                "arrival_trigger",
                "external_arrival_author",
                "direct_venue_arrival",
                "system_notice_received",
                "arrival_deadline_check",
            ],
        ),
    )
    cleared_events = int(cur.rowcount)
    return cleared_events, 0


def count_actors_by_kind(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    only_active: bool = True,
) -> dict[str, int]:
    if only_active:
        cur.execute(
            "SELECT actor_kind, count(*) FROM actors "
            "WHERE company_id = %s AND is_active = TRUE GROUP BY actor_kind",
            (company_id,),
        )
    else:
        cur.execute(
            "SELECT actor_kind, count(*) FROM actors WHERE company_id = %s GROUP BY actor_kind",
            (company_id,),
        )
    return {str(k): int(v) for k, v in cur.fetchall()}


def fetch_latest_entity_version(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
) -> int:
    cur.execute(
        """
        SELECT COALESCE(MAX(version), 0)
          FROM entity_versions
         WHERE company_id = %s AND entity_id = %s
        """,
        (company_id, entity_id),
    )
    row = cur.fetchone()
    return int(row[0]) if row is not None else 0
