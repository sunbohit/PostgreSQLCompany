"""Pure read-only PostgreSQL query helpers for bitemporal observation and ACL slices (TC-07).

This module is part of ``_STORE_READONLY_MODULES``: it executes strictly read-only SELECT
statements with ZERO ``DISTINCT ON`` full-history scans, relying on the O(1) row-level
bitemporal predicate + compact ``INT4[]`` GIN overlap (``&&``).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

LIVE_OBSERVE_SQL = """
SELECT ev.entity_id,
       ev.version,
       ev.entity_type,
       ev.parent_entity_id,
       ev.commit_seq,
       ev.occurred_at,
       ev.available_at,
       ev.effective_time,
       ev.actor_id,
       ev.title,
       ev.body_text,
       ev.metadata_json,
       ev.binary_sha256
  FROM entity_versions ev
 WHERE ev.company_id = %s
   AND ev.superseded_seq IS NULL
   AND ev.is_deleted = FALSE
   AND ev.available_at <= %s
   AND ev.acl_tokens && %s::int4[]
 ORDER BY ev.available_at ASC, ev.commit_seq ASC, ev.entity_id ASC
 LIMIT %s
"""

BITEMPORAL_OBSERVE_SQL = """
SELECT ev.entity_id,
       ev.version,
       ev.entity_type,
       ev.parent_entity_id,
       ev.commit_seq,
       ev.occurred_at,
       ev.available_at,
       ev.effective_time,
       ev.actor_id,
       ev.title,
       ev.body_text,
       ev.metadata_json,
       ev.binary_sha256
  FROM entity_versions ev
 WHERE ev.company_id = %s
   AND ev.commit_seq <= %s
   AND ev.available_at <= %s
   AND (
       ev.superseded_seq IS NULL
       OR ev.superseded_seq > %s
       OR ev.superseded_available_at > %s
   )
   AND ev.is_deleted = FALSE
   AND ev.acl_tokens && %s::int4[]
 ORDER BY ev.available_at ASC, ev.commit_seq ASC, ev.entity_id ASC
 LIMIT %s
"""


FRONTIER_CHECK_SQL = """
SELECT (
    EXISTS (
        SELECT 1
          FROM entity_versions
         WHERE company_id = %s
           AND superseded_available_at > %s
         LIMIT 1
    )
    OR EXISTS (
        SELECT 1
          FROM group_memberships
         WHERE company_id = %s
           AND available_at > %s
         LIMIT 1
    )
    OR EXISTS (
        SELECT 1
          FROM group_memberships
         WHERE company_id = %s
           AND superseded_available_at > %s
         LIMIT 1
    )
)
"""


def fetch_company_frontier_state(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    as_of: datetime,
) -> tuple[int, bool] | None:
    """Return ``(current_commit_seq, has_future_transition)`` in ONE pipelined O(log N) RTT."""
    # Literal %s preserves compile-time hash-partition pruning (0 Seq Scans across 8 partitions),
    # while conn.pipeline() sends both statements in a single network round-trip.
    conn = cur.connection
    with conn.pipeline():
        c_seq = conn.execute(
            "SELECT current_commit_seq FROM companies WHERE company_id = %s",
            (company_id,),
        )
        c_exists = conn.execute(
            FRONTIER_CHECK_SQL,
            (company_id, as_of, company_id, as_of, company_id, as_of),
        )
    row = c_seq.fetchone()
    if row is None:
        return None
    exists_row = c_exists.fetchone()
    has_future_transition = bool(exists_row[0]) if exists_row is not None else False
    return int(row[0]), has_future_transition


def fetch_live_principal_tokens(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
) -> tuple[int, ...]:
    """O(1) lookup of current live ``INT4[]`` tokens from ``principal_token_sets``."""
    cur.execute(
        """
        SELECT token_ids
          FROM principal_token_sets
         WHERE company_id = %s AND principal_id = %s
        """,
        (company_id, principal_id),
    )
    row = cur.fetchone()
    if row is None or not row[0]:
        return ()
    return tuple(sorted({int(t) for t in row[0]}))


def fetch_historical_principal_tokens(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
) -> tuple[int, ...]:
    """Reconstruct exact ``INT4[]`` ACL tokens for ``principal_id`` at historical ``(S, T)``.

    Expands dynamic container ``group_memberships`` recursively (with cycle detection) at
    ``(snapshot_seq, as_of)`` while excluding ``mail_group`` (which uses send-time frozen
    recipient snapshots on each message).
    """
    cur.execute(
        "SELECT actor_kind, is_active, profile_json "
        "FROM actors WHERE company_id = %s AND actor_id = %s",
        (company_id, principal_id),
    )
    actor_row = cur.fetchone()
    if actor_row is None:
        return ()
    actor_kind = str(actor_row[0])
    is_active = bool(actor_row[1])
    profile = actor_row[2] if isinstance(actor_row[2], dict) else {}
    dep_seq_raw = profile.get("departed_at_seq")
    dep_time_raw = profile.get("departed_at_time")
    if dep_seq_raw is not None:
        dep_seq = int(dep_seq_raw)
        dep_time = datetime.fromisoformat(str(dep_time_raw)) if dep_time_raw else None
        if snapshot_seq >= dep_seq and (dep_time is None or as_of >= dep_time):
            return ()
    elif not is_active:
        return ()

    keys = [principal_id]
    if actor_kind == "internal":
        keys.append("@internal")

    cur.execute(
        """
        SELECT token_id
          FROM acl_token_dict
         WHERE company_id = %s AND token_key = ANY(%s)
        """,
        (company_id, keys),
    )
    tokens: set[int] = {int(r[0]) for r in cur.fetchall()}

    cur.execute(
        """
        WITH RECURSIVE ancestor_groups(group_id, path) AS (
            SELECT gm.group_id, ARRAY[gm.group_id]::text[]
              FROM group_memberships gm
             WHERE gm.company_id = %s
               AND gm.member_id = %s
               AND gm.member_kind = 'actor'
               AND gm.is_active = TRUE
               AND gm.commit_seq <= %s
               AND gm.available_at <= %s
               AND (
                   gm.superseded_seq IS NULL
                   OR gm.superseded_seq > %s
                   OR gm.superseded_available_at > %s
               )
            UNION ALL
            SELECT parent_gm.group_id, ag.path || parent_gm.group_id
              FROM ancestor_groups ag
              JOIN group_memberships parent_gm
                ON parent_gm.company_id = %s
               AND parent_gm.member_id = ag.group_id
               AND parent_gm.member_kind = 'group'
               AND parent_gm.is_active = TRUE
               AND parent_gm.commit_seq <= %s
               AND parent_gm.available_at <= %s
               AND (
                   parent_gm.superseded_seq IS NULL
                   OR parent_gm.superseded_seq > %s
                   OR parent_gm.superseded_available_at > %s
               )
             WHERE NOT (parent_gm.group_id = ANY(ag.path))
        )
        SELECT DISTINCT og.acl_token_id
          FROM ancestor_groups ag
          JOIN org_groups og
            ON og.company_id = %s
           AND og.group_id = ag.group_id
         WHERE og.acl_token_id IS NOT NULL
           AND og.group_kind <> 'mail_group'
        """,
        (
            company_id,
            principal_id,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
        ),
    )
    for row in cur.fetchall():
        tokens.add(int(row[0]))
    return tuple(sorted(tokens))


def fetch_group_actor_members_at_slice(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    group_ids: Sequence[str],
    snapshot_seq: int,
    as_of: datetime,
) -> tuple[str, ...]:
    """Recursively expand nested ``group_memberships`` at ``(S, T)`` into unique ``actor_id``s."""
    if not group_ids:
        return ()
    cur.execute(
        """
        WITH RECURSIVE members(member_id, member_kind, visited_groups) AS (
            SELECT gm.member_id, gm.member_kind, ARRAY[gm.group_id]::text[]
              FROM group_memberships gm
             WHERE gm.company_id = %s
               AND gm.group_id = ANY(%s)
               AND gm.is_active = TRUE
               AND gm.commit_seq <= %s
               AND gm.available_at <= %s
               AND (
                   gm.superseded_seq IS NULL
                   OR gm.superseded_seq > %s
                   OR gm.superseded_available_at > %s
               )
            UNION ALL
            SELECT child.member_id, child.member_kind, m.visited_groups || child.group_id
              FROM members m
              JOIN group_memberships child
                ON child.company_id = %s
               AND child.group_id = m.member_id
               AND child.is_active = TRUE
               AND child.commit_seq <= %s
               AND child.available_at <= %s
               AND (
                   child.superseded_seq IS NULL
                   OR child.superseded_seq > %s
                   OR child.superseded_available_at > %s
               )
             WHERE m.member_kind = 'group'
               AND NOT (child.group_id = ANY(m.visited_groups))
        )
        SELECT DISTINCT member_id
          FROM members
         WHERE member_kind = 'actor'
         ORDER BY member_id ASC
        """,
        (
            company_id,
            list(group_ids),
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
        ),
    )
    return tuple(str(r[0]) for r in cur.fetchall())


def query_visible_entity_rows(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    use_live_fast_path: bool,
    limit: int,
    entity_types: Sequence[str] | None = None,
) -> list[tuple[Any, ...]]:
    """Fetch authorized entity rows at ``(snapshot_seq, as_of)`` using pure row-level predicates."""
    if not principal_tokens or limit <= 0:
        return []
    token_list = list(principal_tokens)

    if use_live_fast_path:
        if entity_types:
            cur.execute(
                """
                SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                       ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
                       ev.actor_id, ev.title, ev.body_text, ev.metadata_json, ev.binary_sha256
                  FROM entity_versions ev
                 WHERE ev.company_id = %s
                   AND ev.superseded_seq IS NULL
                   AND ev.is_deleted = FALSE
                   AND ev.entity_type = ANY(%s)
                   AND ev.available_at <= %s
                   AND ev.acl_tokens && %s::int4[]
                 ORDER BY ev.available_at ASC, ev.commit_seq ASC, ev.entity_id ASC
                 LIMIT %s
                """,
                (company_id, list(entity_types), as_of, token_list, limit),
            )
        else:
            cur.execute(LIVE_OBSERVE_SQL, (company_id, as_of, token_list, limit))
        return list(cur.fetchall())

    if entity_types:
        cur.execute(
            """
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                   ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
                   ev.actor_id, ev.title, ev.body_text, ev.metadata_json, ev.binary_sha256
              FROM entity_versions ev
             WHERE ev.company_id = %s
               AND ev.commit_seq <= %s
               AND ev.available_at <= %s
               AND (
                   ev.superseded_seq IS NULL
                   OR ev.superseded_seq > %s
                   OR ev.superseded_available_at > %s
               )
               AND ev.is_deleted = FALSE
               AND ev.entity_type = ANY(%s)
               AND ev.acl_tokens && %s::int4[]
             ORDER BY ev.available_at ASC, ev.commit_seq ASC, ev.entity_id ASC
             LIMIT %s
            """,
            (
                company_id,
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
                list(entity_types),
                token_list,
                limit,
            ),
        )
    else:
        cur.execute(
            BITEMPORAL_OBSERVE_SQL,
            (company_id, snapshot_seq, as_of, snapshot_seq, as_of, token_list, limit),
        )
    return list(cur.fetchall())


def query_single_visible_entity_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    use_live_fast_path: bool,
) -> tuple[Any, ...] | None:
    """Lock the exact version of ``entity_id`` at ``(S, T)``, then check ``acl_tokens``."""
    if not principal_tokens:
        return None
    token_list = list(principal_tokens)
    if use_live_fast_path:
        cur.execute(
            """
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                   ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
                   ev.actor_id, ev.title, ev.body_text, ev.metadata_json, ev.binary_sha256
              FROM entity_versions ev
             WHERE ev.company_id = %s
               AND ev.entity_id = %s
               AND ev.superseded_seq IS NULL
               AND ev.is_deleted = FALSE
               AND ev.available_at <= %s
               AND ev.acl_tokens && %s::int4[]
            """,
            (company_id, entity_id, as_of, token_list),
        )
        return cur.fetchone()

    cur.execute(
        """
        SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
               ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
               ev.actor_id, ev.title, ev.body_text, ev.metadata_json, ev.binary_sha256
          FROM entity_versions ev
         WHERE ev.company_id = %s
           AND ev.entity_id = %s
           AND ev.commit_seq <= %s
           AND ev.available_at <= %s
           AND (
               ev.superseded_seq IS NULL
               OR ev.superseded_seq > %s
               OR ev.superseded_available_at > %s
           )
           AND ev.is_deleted = FALSE
           AND ev.acl_tokens && %s::int4[]
        """,
        (company_id, entity_id, snapshot_seq, as_of, snapshot_seq, as_of, token_list),
    )
    return cur.fetchone()


def fetch_authorized_entity_heads(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_ids: Sequence[str],
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    use_live_fast_path: bool,
) -> dict[str, tuple[str, int, str, str, str | None]]:
    """Fetch authorized ``(entity_id, version, entity_type, title, binary_sha256)`` heads."""
    if not entity_ids or not principal_tokens:
        return {}
    unique_ids = sorted(set(entity_ids))
    token_list = list(principal_tokens)

    if use_live_fast_path:
        cur.execute(
            """
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.title, ev.binary_sha256
              FROM entity_versions ev
             WHERE ev.company_id = %s
               AND ev.entity_id = ANY(%s)
               AND ev.superseded_seq IS NULL
               AND ev.is_deleted = FALSE
               AND ev.available_at <= %s
               AND ev.acl_tokens && %s::int4[]
            """,
            (company_id, unique_ids, as_of, token_list),
        )
    else:
        cur.execute(
            """
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.title, ev.binary_sha256
              FROM entity_versions ev
             WHERE ev.company_id = %s
               AND ev.entity_id = ANY(%s)
               AND ev.commit_seq <= %s
               AND ev.available_at <= %s
               AND (
                   ev.superseded_seq IS NULL
                   OR ev.superseded_seq > %s
                   OR ev.superseded_available_at > %s
               )
               AND ev.is_deleted = FALSE
               AND ev.acl_tokens && %s::int4[]
            """,
            (company_id, unique_ids, snapshot_seq, as_of, snapshot_seq, as_of, token_list),
        )
    return {
        str(r[0]): (
            str(r[0]),
            int(r[1]),
            str(r[2]),
            str(r[3]),
            str(r[4]) if r[4] is not None else None,
        )
        for r in cur.fetchall()
    }


def fetch_authorized_group_titles(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    group_ids: Sequence[str],
    principal_tokens: Sequence[int],
) -> dict[str, str]:
    """Return ``group_id -> display_name`` only for containers in ``principal_tokens``."""
    if not group_ids or not principal_tokens:
        return {}
    cur.execute(
        """
        SELECT group_id, display_name
          FROM org_groups
         WHERE company_id = %s
           AND group_id = ANY(%s)
           AND acl_token_id = ANY(%s::int4[])
        """,
        (company_id, sorted(set(group_ids)), list(principal_tokens)),
    )
    return {str(r[0]): str(r[1]) for r in cur.fetchall()}


def fetch_attachment_edges_at_slice(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    src_entity_ids: Sequence[str],
    snapshot_seq: int,
    as_of: datetime,
) -> dict[str, list[tuple[str, int | None]]]:
    """Fetch active ``attaches`` edges ``(dst_entity_id, pinned_version)`` at ``(S, T)``."""
    if not src_entity_ids:
        return {}
    cur.execute(
        """
        SELECT src_entity_id,
               dst_entity_id,
               CASE
                   WHEN (metadata_json ? 'pinned_version')
                    AND (metadata_json->>'pinned_version') ~ '^[1-9][0-9]*$'
                   THEN (metadata_json->>'pinned_version')::int
                   ELSE NULL
               END AS pinned_version
          FROM entity_edges
         WHERE company_id = %s
           AND src_entity_id = ANY(%s)
           AND edge_kind = 'attaches'
           AND is_active = TRUE
           AND commit_seq <= %s
           AND available_at <= %s
           AND (
               superseded_seq IS NULL
               OR superseded_seq > %s
               OR superseded_available_at > %s
           )
         ORDER BY src_entity_id ASC, dst_entity_id ASC
        """,
        (company_id, sorted(set(src_entity_ids)), snapshot_seq, as_of, snapshot_seq, as_of),
    )
    mapping: dict[str, list[tuple[str, int | None]]] = {}
    for src, dst, pinned_ver in cur.fetchall():
        mapping.setdefault(str(src), []).append(
            (str(dst), int(pinned_ver) if pinned_ver is not None else None)
        )
    return mapping


def fetch_pinned_entity_versions(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    version_pairs: Sequence[tuple[str, int]],
    snapshot_seq: int,
    as_of: datetime,
) -> dict[tuple[str, int], tuple[str, int, str, str, str | None]]:
    """Fetch exact ``(entity_id, version, entity_type, title, binary_sha256)`` for pinned refs.

    Caller MUST first verify principal authorization on each ``entity_id``'s live/slice head
    via ``fetch_authorized_entity_heads`` (preserving Slice-then-Authorize non-fallback on
    revocation!).
    """
    unique_pairs = sorted(set(version_pairs))
    if not unique_pairs:
        return {}
    eids = [p[0] for p in unique_pairs]
    vers = [p[1] for p in unique_pairs]
    cur.execute(
        """
        WITH requested AS (
            SELECT eid, ver
              FROM unnest(%s::text[], %s::int4[]) AS t(eid, ver)
        )
        SELECT ev.entity_id, ev.version, ev.entity_type, ev.title, ev.binary_sha256
          FROM entity_versions ev
          JOIN requested req
            ON req.eid = ev.entity_id
           AND req.ver = ev.version
         WHERE ev.company_id = %s
           AND ev.commit_seq <= %s
           AND ev.available_at <= %s
           AND ev.is_deleted = FALSE
        """,
        (eids, vers, company_id, snapshot_seq, as_of),
    )
    return {
        (str(r[0]), int(r[1])): (
            str(r[0]),
            int(r[1]),
            str(r[2]),
            str(r[3]),
            str(r[4]) if r[4] is not None else None,
        )
        for r in cur.fetchall()
    }


def fetch_visible_actor_memories(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    snapshot_seq: int,
    as_of: datetime,
    memory_kinds: Sequence[str] | None = None,
) -> list[tuple[Any, ...]]:
    """Read active subjective memories for ``actor_id`` at bitemporal slice ``(S, T)``."""
    if memory_kinds is not None:
        kinds = sorted({str(k) for k in memory_kinds})
        if not kinds:
            return []
        cur.execute(
            """
            SELECT memory_id, memory_kind, content_text, confidence,
                   observed_seq, observed_at, source_entity_refs, metadata_json
              FROM actor_memories
             WHERE company_id = %s
               AND actor_id = %s
               AND memory_kind = ANY(%s::text[])
               AND observed_seq <= %s
               AND observed_at <= %s
               AND (
                   invalidated_at_seq IS NULL
                   OR invalidated_at_seq > %s
                   OR invalidated_at_time > %s
               )
             ORDER BY observed_at ASC, observed_seq ASC, memory_id ASC
            """,
            (company_id, actor_id, kinds, snapshot_seq, as_of, snapshot_seq, as_of),
        )
        return list(cur.fetchall())

    cur.execute(
        """
        SELECT memory_id, memory_kind, content_text, confidence,
               observed_seq, observed_at, source_entity_refs, metadata_json
          FROM actor_memories
         WHERE company_id = %s
           AND actor_id = %s
           AND observed_seq <= %s
           AND observed_at <= %s
           AND (
               invalidated_at_seq IS NULL
               OR invalidated_at_seq > %s
               OR invalidated_at_time > %s
           )
         ORDER BY observed_at ASC, observed_seq ASC, memory_id ASC
        """,
        (company_id, actor_id, snapshot_seq, as_of, snapshot_seq, as_of),
    )
    return list(cur.fetchall())


def fetch_actor_obligations_at_slice(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    snapshot_seq: int,
    as_of: datetime,
    active_only: bool = True,
) -> list[tuple[Any, ...]]:
    """Read authoritative obligations owned or requested by ``actor_id`` at ``(S, T)``.

    Applies exact bitemporal rollback when an obligation was closed at a future
    ``witness_commit_seq > snapshot_seq`` or witness event ``occurred_at > as_of``.
    """
    cur.execute(
        """
        SELECT ob.obligation_id, ob.owner_id, ob.requester_id, ob.source_entity_id,
               ob.obligation_kind, ob.state, ob.due_at, ob.required_artifact,
               ob.witness_commit_seq, ob.cadence_json, w_ev.occurred_at
          FROM obligations ob
          LEFT JOIN events w_ev
            ON w_ev.company_id = ob.company_id
           AND w_ev.commit_seq = ob.witness_commit_seq
           AND w_ev.event_ordinal = 0
         WHERE ob.company_id = %s
           AND (ob.owner_id = %s OR ob.requester_id = %s)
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
                      AND ev.available_at <= %s
               )
           )
         ORDER BY ob.due_at ASC NULLS LAST, ob.obligation_id ASC
        """,
        (company_id, actor_id, actor_id, snapshot_seq, as_of),
    )
    results: list[tuple[Any, ...]] = []
    for row in cur.fetchall():
        raw_state = str(row[5])
        raw_witness = int(row[8]) if row[8] is not None else None
        witness_time = row[10]
        if raw_witness is not None and (
            raw_witness > snapshot_seq or (witness_time is not None and witness_time > as_of)
        ):
            eff_state = "open" if raw_state in ("done", "cancelled", "missed") else raw_state
            eff_witness: int | None = None
        else:
            eff_state = raw_state
            eff_witness = raw_witness

        if active_only and eff_state not in ("open", "waiting"):
            continue
        results.append(
            (
                str(row[0]),
                str(row[1]),
                str(row[2]),
                str(row[3]),
                str(row[4]),
                eff_state,
                row[6],
                str(row[7]) if row[7] is not None else None,
                eff_witness,
                dict(row[9]) if isinstance(row[9], dict) else None,
            )
        )
    return results
