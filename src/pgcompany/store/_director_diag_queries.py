"""Pure ``READ ONLY`` PostgreSQL queries for Director 5-step blockage diagnostics (TC-18).

Whitelisted in ``_STORE_READONLY_MODULES`` (``SELECT``-only, ZERO write statements) and
strictly protected by ``R11-DIRECTOR-NO-EVAL-SECRETS`` (ZERO references to hidden
evaluation contracts or ``task_cases``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg


def fetch_actors_for_diagnosis(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> dict[str, tuple[str, bool, str, dict[str, Any], dict[str, Any]]]:
    """Return ``actor_id -> (kind, is_active, tz, work_schedule_json, profile_json)``."""
    cur.execute(
        """
        SELECT actor_id, actor_kind, is_active, timezone, work_schedule_json, profile_json
          FROM actors
         WHERE company_id = %s
        """,
        (company_id,),
    )
    out: dict[str, tuple[str, bool, str, dict[str, Any], dict[str, Any]]] = {}
    for r in cur.fetchall():
        out[str(r[0])] = (
            str(r[1]),
            bool(r[2]),
            str(r[3]),
            dict(r[4]) if isinstance(r[4], dict) else {},
            dict(r[5]) if isinstance(r[5], dict) else {},
        )
    return out


def fetch_active_obligations_for_diagnosis(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    snapshot_seq: int,
    as_of: datetime,
) -> list[tuple[str, str, str, str, str, str, datetime | None, dict[str, Any], datetime | None]]:
    """Fetch obligations that existed and were open/waiting at ``(snapshot_seq, as_of)``.

    Strictly excludes obligations born AFTER ``(snapshot_seq, as_of)`` (via both
    ``command_receipts.result_json->'written_obligation_ids'`` birth sequence and source entity
    first-commit fallback) while preserving genuinely broken obligations referencing nonexistent
    entities for Step 1 ``infeasible_constraints``.
    """
    cur.execute(
        """
        WITH ob_births AS (
            SELECT ob_key AS obligation_id,
                   MIN(cr.commit_seq) AS birth_seq,
                   MIN(ev.occurred_at) AS birth_time
              FROM command_receipts cr
              CROSS JOIN LATERAL jsonb_array_elements_text(
                  COALESCE(cr.result_json->'written_obligation_ids', '[]'::jsonb)
              ) AS ob_key
              LEFT JOIN events ev
                ON ev.company_id = cr.company_id
               AND ev.commit_seq = cr.commit_seq
               AND ev.event_ordinal = 0
             WHERE cr.company_id = %s
               AND cr.commit_seq IS NOT NULL
             GROUP BY ob_key
        )
        SELECT ob.obligation_id, ob.owner_id, ob.requester_id, ob.source_entity_id,
               ob.obligation_kind, ob.state, ob.due_at, ob.witness_commit_seq,
               ob.cadence_json, w_ev.occurred_at,
               (
                   SELECT MIN(ev.available_at)
                     FROM entity_versions ev
                    WHERE ev.company_id = ob.company_id
                      AND ev.entity_id = ob.source_entity_id
                      AND ev.commit_seq <= %s
               ) AS source_first_avail
          FROM obligations ob
          LEFT JOIN ob_births b
            ON b.obligation_id = ob.obligation_id
          LEFT JOIN events w_ev
            ON w_ev.company_id = ob.company_id
           AND w_ev.commit_seq = ob.witness_commit_seq
           AND w_ev.event_ordinal = 0
         WHERE ob.company_id = %s
           AND ob.obligation_kind <> 'routine'
           AND (b.birth_seq IS NULL OR b.birth_seq <= %s)
           AND (b.birth_time IS NULL OR b.birth_time <= %s)
           AND (
               NOT EXISTS (
                   SELECT 1 FROM entity_versions ev
                    WHERE ev.company_id = ob.company_id
                      AND ev.entity_id = ob.source_entity_id
               )
               OR EXISTS (
                   SELECT 1 FROM entity_versions ev
                    WHERE ev.company_id = ob.company_id
                      AND ev.entity_id = ob.source_entity_id
                      AND ev.commit_seq <= %s
               )
           )
         ORDER BY ob.due_at ASC NULLS LAST, ob.obligation_id ASC
        """,
        (company_id, snapshot_seq, company_id, snapshot_seq, as_of, snapshot_seq),
    )
    results: list[
        tuple[str, str, str, str, str, str, datetime | None, dict[str, Any], datetime | None]
    ] = []
    for r in cur.fetchall():
        raw_state = str(r[5])
        raw_witness = int(r[7]) if r[7] is not None else None
        witness_time = r[9]
        if raw_witness is not None and (
            raw_witness > snapshot_seq or (witness_time is not None and witness_time > as_of)
        ):
            eff_state = "open" if raw_state in ("done", "cancelled", "missed") else raw_state
        else:
            eff_state = raw_state
        if eff_state not in ("open", "waiting"):
            continue
        results.append(
            (
                str(r[0]),
                str(r[1]),
                str(r[2]),
                str(r[3]),
                str(r[4]),
                eff_state,
                r[6],
                dict(r[8]) if isinstance(r[8], dict) else {},
                r[10],
            )
        )
    return results


def fetch_pending_approvals_at_slice(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    snapshot_seq: int,
    as_of: datetime,
) -> list[tuple[str, str, str | None, dict[str, Any]]]:
    """Return pending ``approval_request`` tuples ``(entity_id, requester, approver, meta)``."""
    cur.execute(
        """
        SELECT entity_id, actor_id, metadata_json
          FROM entity_versions
         WHERE company_id = %s
           AND entity_type = 'approval_request'
           AND commit_seq <= %s
           AND available_at <= %s
           AND (
               superseded_seq IS NULL
               OR superseded_seq > %s
               OR superseded_available_at > %s
           )
           AND is_deleted = FALSE
           AND metadata_json->>'status' = 'pending'
         ORDER BY entity_id ASC
        """,
        (company_id, snapshot_seq, as_of, snapshot_seq, as_of),
    )
    out: list[tuple[str, str, str | None, dict[str, Any]]] = []
    for r in cur.fetchall():
        meta = dict(r[2]) if isinstance(r[2], dict) else {}
        req_id = str(meta.get("requester_id") or r[1])
        raw_app = meta.get("required_approver_id")
        app_id = str(raw_app) if isinstance(raw_app, str) and raw_app.strip() else None
        out.append((str(r[0]), req_id, app_id, meta))
    return out


def fetch_occupied_resources_at_time(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    snapshot_seq: int,
    at_time: datetime,
) -> set[str]:
    """Return resource/actor IDs actively occupied at ``at_time`` in slice ``snapshot_seq``."""
    cur.execute(
        """
        SELECT DISTINCT resource_id
          FROM resource_reservations
         WHERE company_id = %s
           AND created_commit_seq <= %s
           AND (
               (cancelled_commit_seq IS NULL AND is_active = TRUE)
               OR (cancelled_commit_seq IS NOT NULL AND cancelled_commit_seq > %s)
           )
           AND occupied_range @> %s::timestamptz
        """,
        (company_id, snapshot_seq, snapshot_seq, at_time),
    )
    return {str(r[0]) for r in cur.fetchall()}


def fetch_external_wait_signals(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    snapshot_seq: int,
    as_of: datetime,
) -> tuple[
    dict[str, list[tuple[str, datetime, tuple[str, ...]]]],
    dict[tuple[str, str], datetime],
]:
    """Detect unanswered outbound messages to external actors & per-counterparty inbound replies.

    Returns ``(outbound_by_actor, latest_reply_by_pair)`` where ``latest_reply_by_pair`` is keyed
    by ``(internal_recipient_id, external_sender_id)`` so an unrelated vendor email NEVER clears
    a legitimate wait on a specific client counterparty (P1-6).
    """
    cur.execute(
        "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'external'",
        (company_id,),
    )
    ext_ids = {str(r[0]) for r in cur.fetchall()}
    if not ext_ids:
        return {}, {}

    cur.execute(
        """
        SELECT entity_id, actor_id, actor_kind, occurred_at, metadata_json
          FROM entity_versions
         WHERE company_id = %s
           AND entity_type = 'message'
           AND commit_seq <= %s
           AND available_at <= %s
           AND is_deleted = FALSE
         ORDER BY occurred_at ASC, commit_seq ASC
        """,
        (company_id, snapshot_seq, as_of),
    )
    outbound_by_actor: dict[str, list[tuple[str, datetime, tuple[str, ...]]]] = {}
    latest_reply_by_pair: dict[tuple[str, str], datetime] = {}

    for eid, actor_id, actor_kind, occ_at, raw_meta in cur.fetchall():
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        rcpts = (
            [str(x) for x in meta.get("recipients", ())]
            if isinstance(meta.get("recipients"), list)
            else []
        )
        aid_str = str(actor_id)
        if str(actor_kind) == "external":
            for r_id in rcpts:
                pair = (r_id, aid_str)
                prev = latest_reply_by_pair.get(pair)
                if prev is None or occ_at > prev:
                    latest_reply_by_pair[pair] = occ_at
        else:
            ext_targets = tuple(sorted(r for r in rcpts if r in ext_ids))
            if ext_targets:
                outbound_by_actor.setdefault(aid_str, []).append((str(eid), occ_at, ext_targets))
    return outbound_by_actor, latest_reply_by_pair


def fetch_queue_and_action_signals(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    snapshot_seq: int,
    as_of: datetime,
) -> tuple[
    dict[str, int],
    dict[str, list[tuple[str, datetime]]],
    dict[str, list[tuple[str, str, bool, datetime]]],
]:
    """Return slice-bounded ``(missed_by_actor, future_completions, recent_actions)`` (P1-5b)."""
    cur.execute(
        """
        SELECT actor_id, count(*)
          FROM sim_event_queue
         WHERE company_id = %s
           AND status = 'missed'
           AND actor_id IS NOT NULL
           AND scheduled_time <= %s
           AND (created_commit_seq IS NULL OR created_commit_seq <= %s)
         GROUP BY actor_id
        """,
        (company_id, as_of, snapshot_seq),
    )
    missed_by_actor = {str(r[0]): int(r[1]) for r in cur.fetchall()}

    cur.execute(
        """
        SELECT actor_id, event_kind, scheduled_time
          FROM sim_event_queue
         WHERE company_id = %s
           AND scheduled_time > %s
           AND (created_commit_seq IS NULL OR created_commit_seq <= %s)
           AND (
               status = 'pending'
               OR (
                   status = 'done'
                   AND completed_commit_seq IS NOT NULL
                   AND completed_commit_seq > %s
               )
           )
           AND event_kind IN ('meeting_completed', 'venue_action_completed', 'arrival_trigger')
         ORDER BY scheduled_time ASC
        """,
        (company_id, as_of, snapshot_seq, snapshot_seq),
    )
    future_comp: dict[str, list[tuple[str, datetime]]] = {}
    for aid, ekind, stime in cur.fetchall():
        key = str(aid) if aid is not None else "*"
        future_comp.setdefault(key, []).append((str(ekind), stime))

    cur.execute(
        """
        SELECT actor_id, tool_name, action_status, is_measurable_act, at_sim_time
          FROM action_ledger
         WHERE company_id = %s
           AND at_sim_time <= %s
           AND (commit_seq IS NULL OR commit_seq <= %s)
         ORDER BY at_sim_time ASC, action_id ASC
        """,
        (company_id, as_of, snapshot_seq),
    )
    actions_by_actor: dict[str, list[tuple[str, str, bool, datetime]]] = {}
    for aid, tool, st, is_meas, at_t in cur.fetchall():
        actions_by_actor.setdefault(str(aid), []).append((str(tool), str(st), bool(is_meas), at_t))

    return missed_by_actor, future_comp, actions_by_actor
