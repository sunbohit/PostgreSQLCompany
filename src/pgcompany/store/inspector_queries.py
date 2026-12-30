"""Pure read-only PostgreSQL queries for Dual-Lens Inspector & Director diagnostics (TC-18).

Whitelisted in ``_STORE_READONLY_MODULES`` (``SELECT``-only, ZERO write statements) and
guarded by ``R11-DIRECTOR-NO-EVAL-SECRETS`` (strictly ZERO references to hidden
evaluation contracts or ``task_cases``).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, cast
from uuid import UUID

import psycopg


def fetch_company_overview(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[str, str, str, int, int, datetime, datetime, dict[str, Any]] | None:
    """Return ``(org_name, domain_pack, lifecycle_state, epoch, seq, sim_clock, horizon, cfg)``."""
    cur.execute(
        """
        SELECT org_name, domain_pack, lifecycle_state, current_epoch,
               current_commit_seq, sim_clock, horizon_end, config_json
          FROM companies
         WHERE company_id = %s
        """,
        (company_id,),
    )
    r = cur.fetchone()
    if r is None:
        return None
    return (
        str(r[0]),
        str(r[1]),
        str(r[2]),
        int(r[3]),
        int(r[4]),
        r[5],
        r[6],
        dict(r[7]) if isinstance(r[7], dict) else {},
    )


def fetch_index_watermarks(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int]:
    cur.execute(
        "SELECT bm25_seq, embed_seq FROM company_index_watermarks WHERE company_id = %s",
        (company_id,),
    )
    r = cur.fetchone()
    if r is None:
        return 0, 0
    return int(r[0]), int(r[1])


def fetch_entity_versions_for_gap(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
) -> list[
    tuple[
        int,
        int,
        datetime,
        datetime,
        int | None,
        datetime | None,
        tuple[int, ...],
        bool,
        str,
        str,
        str,
    ]
]:
    """Return all version headers for ``entity_id`` ordered by ``version ASC``."""
    cur.execute(
        """
        SELECT version, commit_seq, occurred_at, available_at,
               superseded_seq, superseded_available_at, acl_tokens,
               is_deleted, actor_id, entity_type, title
          FROM entity_versions
         WHERE company_id = %s
           AND entity_id = %s
         ORDER BY version ASC
        """,
        (company_id, entity_id),
    )
    out: list[
        tuple[
            int,
            int,
            datetime,
            datetime,
            int | None,
            datetime | None,
            tuple[int, ...],
            bool,
            str,
            str,
            str,
        ]
    ] = []
    for r in cur.fetchall():
        out.append(
            (
                int(r[0]),
                int(r[1]),
                r[2],
                r[3],
                int(r[4]) if r[4] is not None else None,
                r[5],
                tuple(int(t) for t in (r[6] or ())),
                bool(r[7]),
                str(r[8]),
                str(r[9]),
                str(r[10]),
            )
        )
    return out


def fetch_acl_token_keys(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    token_ids: Sequence[int],
) -> dict[int, str]:
    unique_ids = sorted({int(t) for t in token_ids})
    if not unique_ids:
        return {}
    cur.execute(
        """
        SELECT token_id, token_key
          FROM acl_token_dict
         WHERE company_id = %s
           AND token_id = ANY(%s::int4[])
        """,
        (company_id, unique_ids),
    )
    return {int(r[0]): str(r[1]) for r in cur.fetchall()}


def fetch_actor_status_info(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
) -> tuple[str, bool, int | None, datetime | None] | None:
    """Return ``(actor_kind, is_active, departed_at_seq, departed_at_time)`` or ``None``."""
    cur.execute(
        "SELECT actor_kind, is_active, profile_json FROM actors "
        "WHERE company_id = %s AND actor_id = %s",
        (company_id, actor_id),
    )
    r = cur.fetchone()
    if r is None:
        return None
    profile = r[2] if isinstance(r[2], dict) else {}
    dep_seq = (
        int(profile["departed_at_seq"]) if profile.get("departed_at_seq") is not None else None
    )
    dep_time_raw = profile.get("departed_at_time")
    dep_time = datetime.fromisoformat(str(dep_time_raw)) if dep_time_raw else None
    return str(r[0]), bool(r[1]), dep_seq, dep_time


def fetch_recent_group_revocation_for_tokens(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    target_acl_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
) -> tuple[str, int, datetime] | None:
    """Trace the most recent direct or subgroup removal stripping one of ``target_acl_tokens``."""
    tok_list = sorted({int(t) for t in target_acl_tokens})
    if not tok_list:
        return None
    cur.execute(
        """
        WITH target_containers AS (
            SELECT group_id
              FROM org_groups
             WHERE company_id = %s
               AND acl_token_id = ANY(%s::int4[])
               AND group_kind <> 'mail_group'
        ),
        revoked_direct AS (
            SELECT gm.group_id, gm.commit_seq, gm.available_at
              FROM group_memberships gm
              JOIN target_containers tc ON tc.group_id = gm.group_id
             WHERE gm.company_id = %s
               AND gm.member_id = %s
               AND gm.member_kind = 'actor'
               AND gm.is_active = FALSE
               AND gm.commit_seq <= %s
               AND gm.available_at <= %s
        ),
        revoked_parent_subgroup AS (
            SELECT parent_gm.group_id, parent_gm.commit_seq, parent_gm.available_at
              FROM group_memberships actor_gm
              JOIN group_memberships parent_gm
                ON parent_gm.company_id = actor_gm.company_id
               AND parent_gm.member_id = actor_gm.group_id
               AND parent_gm.member_kind = 'group'
              JOIN target_containers tc ON tc.group_id = parent_gm.group_id
             WHERE actor_gm.company_id = %s
               AND actor_gm.member_id = %s
               AND actor_gm.member_kind = 'actor'
               AND actor_gm.commit_seq <= %s
               AND parent_gm.is_active = FALSE
               AND parent_gm.commit_seq <= %s
               AND parent_gm.available_at <= %s
        ),
        revoked_via_subgroup_exit AS (
            SELECT actor_gm.group_id, actor_gm.commit_seq, actor_gm.available_at
              FROM group_memberships actor_gm
              JOIN group_memberships parent_gm
                ON parent_gm.company_id = actor_gm.company_id
               AND parent_gm.member_id = actor_gm.group_id
               AND parent_gm.member_kind = 'group'
               AND parent_gm.is_active = TRUE
               AND parent_gm.commit_seq <= %s
               AND parent_gm.available_at <= %s
              JOIN target_containers tc ON tc.group_id = parent_gm.group_id
             WHERE actor_gm.company_id = %s
               AND actor_gm.member_id = %s
               AND actor_gm.member_kind = 'actor'
               AND actor_gm.is_active = FALSE
               AND actor_gm.commit_seq <= %s
               AND actor_gm.available_at <= %s
        ),
        combined AS (
            SELECT group_id, commit_seq, available_at FROM revoked_direct
            UNION ALL
            SELECT group_id, commit_seq, available_at FROM revoked_parent_subgroup
            UNION ALL
            SELECT group_id, commit_seq, available_at FROM revoked_via_subgroup_exit
        )
        SELECT group_id, commit_seq, available_at
          FROM combined
         ORDER BY commit_seq DESC, available_at DESC, group_id ASC
         LIMIT 1
        """,
        (
            company_id,
            tok_list,
            company_id,
            principal_id,
            snapshot_seq,
            as_of,
            company_id,
            principal_id,
            snapshot_seq,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
            principal_id,
            snapshot_seq,
            as_of,
        ),
    )
    r = cur.fetchone()
    if r is None:
        return None
    return str(r[0]), int(r[1]), r[2]


def fetch_artifact_version_and_blob(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    version: int | None,
) -> tuple[Any, ...] | None:
    """Fetch exact or latest ``entity_versions`` text & joined ``blob_objects`` metadata."""
    if version is not None:
        cur.execute(
            """
            SELECT ev.version, ev.entity_type, ev.title, ev.body_text, ev.content_sha256,
                   ev.binary_sha256, b.byte_size, b.mime_type, b.storage_uri
              FROM entity_versions ev
              LEFT JOIN blob_objects b ON b.binary_sha256 = ev.binary_sha256
             WHERE ev.company_id = %s
               AND ev.entity_id = %s
               AND ev.version = %s
            """,
            (company_id, entity_id, version),
        )
    else:
        cur.execute(
            """
            SELECT ev.version, ev.entity_type, ev.title, ev.body_text, ev.content_sha256,
                   ev.binary_sha256, b.byte_size, b.mime_type, b.storage_uri
              FROM entity_versions ev
              LEFT JOIN blob_objects b ON b.binary_sha256 = ev.binary_sha256
             WHERE ev.company_id = %s
               AND ev.entity_id = %s
             ORDER BY ev.version DESC
             LIMIT 1
            """,
            (company_id, entity_id),
        )
    return cur.fetchone()


def fetch_causal_timeline_entity_rows(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
) -> tuple[
    list[tuple[Any, ...]],
    list[tuple[Any, ...]],
    list[tuple[Any, ...]],
    list[tuple[Any, ...]],
    list[tuple[Any, ...]],
    list[tuple[Any, ...]],
]:
    """Fetch versions, edges, obligations, reservations, events & interventions."""
    cur.execute(
        """
        SELECT version, commit_seq, occurred_at, available_at, actor_id, entity_type,
               title, origin_kind, is_deleted
          FROM entity_versions
         WHERE company_id = %s AND entity_id = %s
         ORDER BY version ASC
        """,
        (company_id, entity_id),
    )
    versions = list(cur.fetchall())

    cur.execute(
        """
        SELECT src_entity_id, edge_kind, dst_entity_id, commit_seq, available_at, is_active
          FROM entity_edges
         WHERE company_id = %s
           AND (src_entity_id = %s OR dst_entity_id = %s)
         ORDER BY commit_seq ASC, src_entity_id ASC, edge_kind ASC
        """,
        (company_id, entity_id, entity_id),
    )
    edges = list(cur.fetchall())

    cur.execute(
        """
        SELECT obligation_id, owner_id, requester_id, obligation_kind, state,
               due_at, witness_commit_seq, updated_at
          FROM obligations
         WHERE company_id = %s AND source_entity_id = %s
         ORDER BY obligation_id ASC
        """,
        (company_id, entity_id),
    )
    obligations = list(cur.fetchall())

    cur.execute(
        """
        SELECT reservation_id, resource_id, occupied_range, activity_kind,
               owner_event_id, is_active, created_commit_seq, cancelled_commit_seq
          FROM resource_reservations
         WHERE company_id = %s
           AND (owner_event_id LIKE %s OR resource_id = %s)
         ORDER BY created_commit_seq ASC, reservation_id ASC
        """,
        (company_id, f"%:{entity_id}", entity_id),
    )
    reservations = list(cur.fetchall())

    cur.execute(
        """
        SELECT commit_seq, event_ordinal, event_type, actor_id, origin_kind,
               occurred_at, payload_json
          FROM events
         WHERE company_id = %s AND %s = ANY(entity_refs)
         ORDER BY commit_seq ASC, event_ordinal ASC
        """,
        (company_id, entity_id),
    )
    events = list(cur.fetchall())

    cur.execute(
        """
        SELECT intervention_id, operator_or_rule, lifecycle_phase, observed_seq,
               at_sim_time, reason, target_refs, change_json, expected_effect
          FROM control_interventions
         WHERE company_id = %s AND %s = ANY(target_refs)
         ORDER BY observed_seq ASC, at_sim_time ASC
        """,
        (company_id, entity_id),
    )
    interventions = list(cur.fetchall())
    return versions, edges, obligations, reservations, events, interventions


def fetch_obligation_for_timeline(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    obligation_id: str,
) -> tuple[Any, ...] | None:
    cur.execute(
        """
        SELECT obligation_id, owner_id, requester_id, source_entity_id,
               obligation_kind, state, due_at, required_artifact,
               witness_commit_seq, updated_at
          FROM obligations
         WHERE company_id = %s AND obligation_id = %s
        """,
        (company_id, obligation_id),
    )
    return cur.fetchone()


def fetch_control_interventions(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    limit: int = 50,
    target_ref: str | None = None,
) -> list[tuple[Any, ...]]:
    if target_ref is not None:
        cur.execute(
            """
            SELECT intervention_id, company_id, operator_or_rule, lifecycle_phase,
                   observed_seq, at_sim_time, reason, target_refs, change_json,
                   expected_effect, created_at
              FROM control_interventions
             WHERE company_id = %s
               AND %s = ANY(target_refs)
             ORDER BY observed_seq ASC, at_sim_time ASC, created_at ASC
             LIMIT %s
            """,
            (company_id, target_ref, limit),
        )
    else:
        cur.execute(
            """
            SELECT intervention_id, company_id, operator_or_rule, lifecycle_phase,
                   observed_seq, at_sim_time, reason, target_refs, change_json,
                   expected_effect, created_at
              FROM control_interventions
             WHERE company_id = %s
             ORDER BY observed_seq ASC, at_sim_time ASC, created_at ASC
             LIMIT %s
            """,
            (company_id, limit),
        )
    return list(cur.fetchall())


def fetch_recorded_intervention_and_receipt(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    command_id: str,
    intervention_id: UUID,
) -> tuple[int | None, str, str, str, dict[str, Any]] | None:
    """Fetch ``(commit_seq, operator, reason, expected_effect, change)`` if committed."""
    cur.execute(
        """
        SELECT cr.commit_seq, ci.operator_or_rule, ci.reason,
               ci.expected_effect, ci.change_json
          FROM command_receipts cr
          JOIN control_interventions ci
            ON ci.company_id = cr.company_id
           AND ci.intervention_id = %s
         WHERE cr.company_id = %s
           AND cr.command_id = %s
         LIMIT 1
        """,
        (intervention_id, company_id, command_id),
    )
    r = cur.fetchone()
    if r is None:
        return None
    return (
        int(r[0]) if r[0] is not None else None,
        str(r[1]),
        str(r[2]),
        str(r[3]),
        dict(r[4]) if isinstance(r[4], dict) else {},
    )


def fetch_last_control_intervention_time(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    control_key: str,
) -> datetime | None:
    """Return latest ``at_sim_time`` for ``control_key`` to enforce selection-control cooldown."""
    cur.execute(
        """
        SELECT MAX(at_sim_time)
          FROM control_interventions
         WHERE company_id = %s
           AND change_json->>'control_key' = %s
        """,
        (company_id, control_key),
    )
    r = cur.fetchone()
    if r is None or r[0] is None:
        return None
    return cast(datetime, r[0])


# ---------------------------------------------------------------------------
# Read-Only Diagnosis Queries for Director 5-Step Blockage Diagnostics
# ---------------------------------------------------------------------------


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
    """Fetch obligations open/waiting at ``(snapshot_seq, as_of)`` with bitemporal rollback."""
    cur.execute(
        """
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
          LEFT JOIN events w_ev
            ON w_ev.company_id = ob.company_id
           AND w_ev.commit_seq = ob.witness_commit_seq
           AND w_ev.event_ordinal = 0
         WHERE ob.company_id = %s
           AND ob.obligation_kind <> 'routine'
         ORDER BY ob.due_at ASC NULLS LAST, ob.obligation_id ASC
        """,
        (snapshot_seq, company_id),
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
) -> tuple[dict[str, list[tuple[str, datetime, tuple[str, ...]]]], dict[str, datetime]]:
    """Detect unanswered outbound messages to external actors & latest inbound external replies."""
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
    latest_ext_reply_to_actor: dict[str, datetime] = {}

    for eid, actor_id, actor_kind, occ_at, raw_meta in cur.fetchall():
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        rcpts = (
            [str(x) for x in meta.get("recipients", ())]
            if isinstance(meta.get("recipients"), list)
            else []
        )
        if str(actor_kind) == "external":
            for r_id in rcpts:
                prev = latest_ext_reply_to_actor.get(r_id)
                if prev is None or occ_at > prev:
                    latest_ext_reply_to_actor[r_id] = occ_at
        else:
            ext_targets = tuple(sorted(r for r in rcpts if r in ext_ids))
            if ext_targets:
                outbound_by_actor.setdefault(str(actor_id), []).append(
                    (str(eid), occ_at, ext_targets)
                )
    return outbound_by_actor, latest_ext_reply_to_actor


def fetch_queue_and_action_signals(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    as_of: datetime,
) -> tuple[
    dict[str, int],
    dict[str, list[tuple[str, datetime]]],
    dict[str, list[tuple[str, str, bool, datetime]]],
]:
    """Return ``(missed_by_actor, future_completions_by_actor, recent_actions_by_actor)``."""
    cur.execute(
        """
        SELECT actor_id, count(*)
          FROM sim_event_queue
         WHERE company_id = %s
           AND status = 'missed'
           AND actor_id IS NOT NULL
         GROUP BY actor_id
        """,
        (company_id,),
    )
    missed_by_actor = {str(r[0]): int(r[1]) for r in cur.fetchall()}

    cur.execute(
        """
        SELECT actor_id, event_kind, scheduled_time
          FROM sim_event_queue
         WHERE company_id = %s
           AND status = 'pending'
           AND scheduled_time > %s
           AND event_kind IN ('meeting_completed', 'venue_action_completed', 'arrival_trigger')
         ORDER BY scheduled_time ASC
        """,
        (company_id, as_of),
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
         ORDER BY at_sim_time ASC, action_id ASC
        """,
        (company_id, as_of),
    )
    actions_by_actor: dict[str, list[tuple[str, str, bool, datetime]]] = {}
    for aid, tool, st, is_meas, at_t in cur.fetchall():
        actions_by_actor.setdefault(str(aid), []).append((str(tool), str(st), bool(is_meas), at_t))

    return missed_by_actor, future_comp, actions_by_actor
