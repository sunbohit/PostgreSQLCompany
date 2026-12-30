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
    """Trace most recent removal across arbitrary-depth nested groups via ``WITH RECURSIVE``."""
    tok_list = sorted({int(t) for t in target_acl_tokens})
    if not tok_list:
        return None
    cur.execute(
        """
        WITH RECURSIVE target_containers AS (
            SELECT group_id
              FROM org_groups
             WHERE company_id = %s
               AND acl_token_id = ANY(%s::int4[])
               AND group_kind <> 'mail_group'
        ),
        target_subtree(group_id, path) AS (
            SELECT tc.group_id, ARRAY[tc.group_id]::text[]
              FROM target_containers tc
            UNION ALL
            SELECT gm.member_id, ts.path || gm.member_id
              FROM target_subtree ts
              JOIN group_memberships gm
                ON gm.company_id = %s
               AND gm.group_id = ts.group_id
               AND gm.member_kind = 'group'
               AND gm.commit_seq <= %s
             WHERE NOT (gm.member_id = ANY(ts.path))
        ),
        actor_ever_groups(group_id, path) AS (
            SELECT gm.group_id, ARRAY[gm.group_id]::text[]
              FROM group_memberships gm
             WHERE gm.company_id = %s
               AND gm.member_id = %s
               AND gm.member_kind = 'actor'
               AND gm.commit_seq <= %s
            UNION ALL
            SELECT parent_gm.group_id, aeg.path || parent_gm.group_id
              FROM actor_ever_groups aeg
              JOIN group_memberships parent_gm
                ON parent_gm.company_id = %s
               AND parent_gm.member_id = aeg.group_id
               AND parent_gm.member_kind = 'group'
               AND parent_gm.commit_seq <= %s
             WHERE NOT (parent_gm.group_id = ANY(aeg.path))
        ),
        revoked_actor_exit AS (
            SELECT gm.group_id, gm.commit_seq, gm.available_at
              FROM group_memberships gm
             WHERE gm.company_id = %s
               AND gm.member_id = %s
               AND gm.member_kind = 'actor'
               AND gm.is_active = FALSE
               AND gm.commit_seq <= %s
               AND gm.available_at <= %s
               AND gm.group_id IN (SELECT DISTINCT group_id FROM target_subtree)
        ),
        revoked_subgroup_detach AS (
            SELECT gm.group_id, gm.commit_seq, gm.available_at
              FROM group_memberships gm
             WHERE gm.company_id = %s
               AND gm.member_kind = 'group'
               AND gm.is_active = FALSE
               AND gm.commit_seq <= %s
               AND gm.available_at <= %s
               AND gm.group_id IN (SELECT DISTINCT group_id FROM target_subtree)
               AND gm.member_id IN (SELECT DISTINCT group_id FROM actor_ever_groups)
        ),
        combined AS (
            SELECT group_id, commit_seq, available_at FROM revoked_actor_exit
            UNION ALL
            SELECT group_id, commit_seq, available_at FROM revoked_subgroup_detach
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
            snapshot_seq,
            company_id,
            principal_id,
            snapshot_seq,
            company_id,
            snapshot_seq,
            company_id,
            principal_id,
            snapshot_seq,
            as_of,
            company_id,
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

    suffix = f":{entity_id}"
    cur.execute(
        """
        SELECT reservation_id, resource_id, occupied_range, activity_kind,
               owner_event_id, is_active, created_commit_seq, cancelled_commit_seq
          FROM resource_reservations
         WHERE company_id = %s
           AND (
               resource_id = %s
               OR owner_event_id = %s
               OR right(owner_event_id, length(%s)) = %s
           )
         ORDER BY created_commit_seq ASC, reservation_id ASC
        """,
        (company_id, entity_id, entity_id, suffix, suffix),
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
