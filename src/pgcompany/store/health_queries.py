"""Pure ``READ ONLY`` SQL queries for five-dimensional organization health & RLVR readiness.

All functions take an active ``psycopg.Cursor`` inside a caller-managed
``SET LOCAL TRANSACTION READ ONLY`` transaction (replica-safe, zero writes, zero DDL,
and strictly zero ``task_cases`` SQL so Layer-4 evaluation metadata stays isolated in
``task_cases_repo.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg


@dataclass(frozen=True)
class CompanyHealthHeader:
    org_name: str
    domain_pack: str
    lifecycle_state: str
    current_commit_seq: int
    sim_clock: datetime
    horizon_end: datetime


@dataclass(frozen=True)
class BehaviorPopulationRow:
    """Single real-people measurable action row eligible for stratified ``B4`` auditing."""

    action_id: int
    actor_id: str
    role_title: str
    tool_name: str
    entity_type: str
    action_summary: str
    at_sim_time: datetime


@dataclass(frozen=True)
class RLVRReadinessCounts:
    r1_long_doc_cnt: int
    r5_live_entity_cnt: int
    r2_bitemporal_entity_cnt: int
    r2_distinct_entity_cnt: int
    r3_group_revocations: int
    r3_departed_actors: int
    r3_invalidated_memories: int
    r4_pending_write_obligations: int
    r4_total_oneshot_obligations: int
    active_internal_actors: int


def fetch_company_health_header(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> CompanyHealthHeader | None:
    cur.execute(
        """
        SELECT org_name, domain_pack, lifecycle_state, current_commit_seq, sim_clock, horizon_end
          FROM companies
         WHERE company_id = %s
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    return CompanyHealthHeader(
        org_name=str(row[0]),
        domain_pack=str(row[1]),
        lifecycle_state=str(row[2]),
        current_commit_seq=int(row[3]),
        sim_clock=row[4],
        horizon_end=row[5],
    )


def fetch_s1_reporting_tree_cycles(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int]:
    """S1: active ``reports_to`` reporting-tree cycles / active internal actors."""
    cur.execute(
        """
        WITH RECURSIVE walk(src, dst, path, is_cycle) AS (
            SELECT src_entity_id,
                   dst_entity_id,
                   ARRAY[src_entity_id, dst_entity_id],
                   src_entity_id = dst_entity_id
              FROM entity_edges
             WHERE company_id = %s
               AND edge_kind = 'reports_to'
               AND is_active = TRUE
               AND superseded_seq IS NULL
            UNION ALL
            SELECT w.src,
                   e.dst_entity_id,
                   w.path || e.dst_entity_id,
                   e.dst_entity_id = ANY(w.path)
              FROM walk w
              JOIN entity_edges e
                ON e.company_id = %s
               AND e.edge_kind = 'reports_to'
               AND e.is_active = TRUE
               AND e.superseded_seq IS NULL
               AND e.src_entity_id = w.dst
             WHERE NOT w.is_cycle
               AND array_length(w.path, 1) <= 128
        )
        SELECT (SELECT COUNT(DISTINCT src)::int FROM walk WHERE is_cycle) AS cycle_actors,
               (SELECT COUNT(*)::int
                  FROM actors
                 WHERE company_id = %s
                   AND actor_kind = 'internal'
                   AND is_active = TRUE) AS denom
        """,
        (company_id, company_id, company_id),
    )
    row = cur.fetchone()
    return (int(row[0]), int(row[1])) if row is not None else (0, 0)


def fetch_s2_acl_internal_integrity(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int]:
    """S2: ``@internal`` & non-empty ``token_ids`` violations via NULL-safe ``= ANY(...)``."""
    cur.execute(
        """
        WITH itok AS (
            SELECT token_id
              FROM acl_token_dict
             WHERE company_id = %s
               AND token_key = '@internal'
        )
        SELECT COUNT(*) FILTER (
                   WHERE COALESCE(array_length(pts.token_ids, 1), 0) = 0
                      OR (
                          a.actor_kind = 'internal'
                          AND NOT (
                              (SELECT token_id FROM itok) IS NOT NULL
                              AND (SELECT token_id FROM itok)
                                  = ANY(COALESCE(pts.token_ids, ARRAY[]::int4[]))
                          )
                      )
                      OR (
                          a.actor_kind = 'external'
                          AND (
                              (SELECT token_id FROM itok) IS NOT NULL
                              AND (SELECT token_id FROM itok)
                                  = ANY(COALESCE(pts.token_ids, ARRAY[]::int4[]))
                          )
                      )
               )::int AS violations,
               COUNT(*)::int AS denom
          FROM actors a
          LEFT JOIN principal_token_sets pts
            ON pts.company_id = a.company_id
           AND pts.principal_id = a.actor_id
         WHERE a.company_id = %s
           AND a.is_active = TRUE
           AND a.actor_kind <> 'system'
        """,
        (company_id, company_id),
    )
    row = cur.fetchone()
    return (int(row[0]), int(row[1])) if row is not None else (0, 0)


def fetch_s3_version_monotonicity(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int]:
    """S3: version 1..N continuity, cross-version ``LAG()`` monotonicity & 64-hex SHA-256."""
    cur.execute(
        r"""
        WITH seq_chk AS (
            SELECT entity_id,
                   version,
                   commit_seq,
                   available_at,
                   content_sha256,
                   LAG(commit_seq) OVER (PARTITION BY entity_id ORDER BY version ASC) AS prev_seq,
                   LAG(available_at) OVER (
                       PARTITION BY entity_id ORDER BY version ASC
                   ) AS prev_avail
              FROM entity_versions
             WHERE company_id = %s
        ),
        per_ent AS (
            SELECT entity_id,
                   COUNT(*)::int AS cnt,
                   MIN(version)::int AS min_v,
                   MAX(version)::int AS max_v,
                   BOOL_AND(btrim(content_sha256) ~ '^[0-9a-f]{64}$') AS sha_ok,
                   BOOL_AND(prev_seq IS NULL OR commit_seq > prev_seq) AS seq_mono_ok,
                   BOOL_AND(prev_avail IS NULL OR available_at >= prev_avail) AS avail_mono_ok
              FROM seq_chk
             GROUP BY entity_id
        )
        SELECT COUNT(*) FILTER (
                   WHERE min_v <> 1
                      OR max_v <> cnt
                      OR NOT sha_ok
                      OR NOT seq_mono_ok
                      OR NOT avail_mono_ok
               )::int AS violations,
               COUNT(*)::int AS denom
          FROM per_ent
        """,
        (company_id,),
    )
    row = cur.fetchone()
    return (int(row[0]), int(row[1])) if row is not None else (0, 0)


def fetch_s4_cas_and_obligation_integrity(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int, int, int]:
    """S4: dangling CAS binary refs & dangling obligation owner/source refs with exact denoms."""
    cur.execute(
        """
        SELECT (SELECT COUNT(*)::int
                  FROM entity_versions ev
                 WHERE ev.company_id = %s
                   AND ev.binary_sha256 IS NOT NULL
                   AND NOT EXISTS (
                       SELECT 1 FROM blob_objects b WHERE b.binary_sha256 = ev.binary_sha256
                   )) AS dangling_blobs,
               (SELECT COUNT(*)::int
                  FROM entity_versions ev
                 WHERE ev.company_id = %s
                   AND ev.binary_sha256 IS NOT NULL) AS binary_entities,
               (SELECT COUNT(*)::int
                  FROM obligations o
                 WHERE o.company_id = %s
                   AND (
                       NOT EXISTS (
                           SELECT 1
                             FROM actors a
                            WHERE a.company_id = o.company_id
                              AND a.actor_id = o.owner_id
                       )
                       OR NOT EXISTS (
                           SELECT 1
                             FROM entity_versions ev
                            WHERE ev.company_id = o.company_id
                              AND ev.entity_id = o.source_entity_id
                       )
                   )) AS dangling_obligations,
               (SELECT COUNT(*)::int
                  FROM obligations o
                 WHERE o.company_id = %s) AS total_obligations
        """,
        (company_id, company_id, company_id, company_id),
    )
    row = cur.fetchone()
    if row is None:
        return 0, 0, 0, 0
    return int(row[0]), int(row[1]), int(row[2]), int(row[3])


def fetch_s5_index_watermark_lag(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[str, int, int, int]:
    """S5: ``companies.current_commit_seq - company_index_watermarks.bm25_seq`` lag."""
    cur.execute(
        """
        SELECT c.lifecycle_state,
               c.current_commit_seq,
               COALESCE(w.bm25_seq, 0) AS bm25_seq,
               (c.current_commit_seq - COALESCE(w.bm25_seq, 0))::bigint AS bm25_lag
          FROM companies c
          LEFT JOIN company_index_watermarks w
            ON w.company_id = c.company_id
         WHERE c.company_id = %s
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        return "unknown", 0, 0, 0
    return str(row[0]), int(row[1]), int(row[2]), int(row[3])


def fetch_p2_oneshot_obligation_delivery(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int, int, int]:
    """P2: non-routine one-shot obligation witnessed delivery & miss counts."""
    cur.execute(
        """
        SELECT COUNT(*) FILTER (WHERE state = 'done' AND witness_commit_seq IS NOT NULL)::int,
               COUNT(*) FILTER (WHERE state = 'missed')::int,
               COUNT(*) FILTER (WHERE state IN ('open', 'waiting'))::int,
               COUNT(*)::int
          FROM obligations
         WHERE company_id = %s
           AND obligation_kind <> 'routine'
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        return 0, 0, 0, 0
    return int(row[0]), int(row[1]), int(row[2]), int(row[3])


def fetch_p3_response_latency(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int, float | None, float | None]:
    """P3: witnessed one-shot response latency (``< 60s`` collapse count, denom, P50/P90 min)."""
    cur.execute(
        """
        WITH ob_birth AS (
            SELECT ob_id AS obligation_id,
                   MIN(ev.occurred_at) AS birth_at
              FROM command_receipts cr
             CROSS JOIN LATERAL jsonb_array_elements_text(
                       CASE
                           WHEN jsonb_typeof(cr.result_json->'written_obligation_ids') = 'array'
                           THEN cr.result_json->'written_obligation_ids'
                           ELSE '[]'::jsonb
                       END
                   ) AS ob_id
              JOIN events ev
                ON ev.company_id = cr.company_id
               AND ev.commit_seq = cr.commit_seq
               AND ev.event_ordinal = 0
             WHERE cr.company_id = %s
               AND cr.commit_seq IS NOT NULL
             GROUP BY ob_id
        ),
        dur AS (
            SELECT EXTRACT(EPOCH FROM (w.occurred_at - b.birth_at)) AS sec
              FROM obligations o
              JOIN ob_birth b ON b.obligation_id = o.obligation_id
              JOIN events w
                ON w.company_id = o.company_id
               AND w.commit_seq = o.witness_commit_seq
               AND w.event_ordinal = 0
             WHERE o.company_id = %s
               AND o.obligation_kind <> 'routine'
               AND o.state = 'done'
               AND o.witness_commit_seq IS NOT NULL
        )
        SELECT COUNT(*) FILTER (WHERE sec < 60.0)::int AS lt_60s,
               COUNT(*)::int AS denom,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY sec / 60.0) AS p50_min,
               PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY sec / 60.0) AS p90_min
          FROM dur
        """,
        (company_id, company_id),
    )
    row = cur.fetchone()
    if row is None:
        return 0, 0, None, None
    p50 = float(row[2]) if row[2] is not None else None
    p90 = float(row[3]) if row[3] is not None else None
    return int(row[0]), int(row[1]), p50, p90


def fetch_p4_causal_edge_density(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int]:
    """P4: active non-``reports_to`` edges from real-people commits / people-created entities."""
    cur.execute(
        """
        SELECT (SELECT COUNT(*)::int
                  FROM entity_edges ee
                  JOIN events ev
                    ON ev.company_id = ee.company_id
                   AND ev.commit_seq = ee.commit_seq
                   AND ev.event_ordinal = 0
                 WHERE ee.company_id = %s
                   AND ee.is_active = TRUE
                   AND ee.superseded_seq IS NULL
                   AND ee.edge_kind <> 'reports_to'
                   AND ev.origin_kind IN ('actor', 'external_arrival')) AS causal_edges,
               (SELECT COUNT(*)::int
                  FROM entity_versions
                 WHERE company_id = %s
                   AND version = 1
                   AND actor_kind <> 'system'
                   AND origin_kind IN ('actor', 'external_arrival')) AS people_entities
        """,
        (company_id, company_id),
    )
    row = cur.fetchone()
    return (int(row[0]), int(row[1])) if row is not None else (0, 0)


def fetch_b1a_people_created_entity_mix(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> dict[str, int]:
    """B1a: people-created entities per ``entity_type`` (strictly excludes system & seeds)."""
    cur.execute(
        """
        SELECT entity_type, COUNT(*)::int AS cnt
          FROM entity_versions
         WHERE company_id = %s
           AND version = 1
           AND actor_kind <> 'system'
           AND origin_kind IN ('actor', 'external_arrival')
         GROUP BY entity_type
         ORDER BY entity_type ASC
        """,
        (company_id,),
    )
    return {str(r[0]): int(r[1]) for r in cur.fetchall()}


def fetch_b1b_people_measurable_action_mix(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> dict[str, int]:
    """B1b: committed/scheduled measurable people acts per ``tool_name`` (excludes system)."""
    cur.execute(
        """
        SELECT tool_name, COUNT(*)::int AS cnt
          FROM action_ledger
         WHERE company_id = %s
           AND actor_kind <> 'system'
           AND is_measurable_act = TRUE
           AND action_status IN ('committed', 'scheduled')
         GROUP BY tool_name
         ORDER BY tool_name ASC
        """,
        (company_id,),
    )
    return {str(r[0]): int(r[1]) for r in cur.fetchall()}


def fetch_b2_actor_action_tool_matrix(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> dict[str, dict[str, int]]:
    """B2: per active internal actor tool counts (preserves zero-action idle internal actors)."""
    cur.execute(
        """
        SELECT a.actor_id, al.tool_name, COUNT(al.action_id)::int AS cnt
          FROM actors a
          LEFT JOIN action_ledger al
            ON al.company_id = a.company_id
           AND al.actor_id = a.actor_id
           AND al.is_measurable_act = TRUE
           AND al.action_status IN ('committed', 'scheduled')
         WHERE a.company_id = %s
           AND a.actor_kind = 'internal'
           AND a.is_active = TRUE
         GROUP BY a.actor_id, al.tool_name
         ORDER BY a.actor_id ASC, al.tool_name ASC
        """,
        (company_id,),
    )
    matrix: dict[str, dict[str, int]] = {}
    for aid, tname, cnt in cur.fetchall():
        bucket = matrix.setdefault(str(aid), {})
        if tname is not None and int(cnt) > 0:
            bucket[str(tname)] = int(cnt)
    return matrix


def fetch_b3_no_progress_spin_rate(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int]:
    """B3: rejected/failed or consecutive identical ``(tool_name, args_digest)`` acts / denom."""
    cur.execute(
        """
        WITH ordered AS (
            SELECT actor_id,
                   tool_name,
                   action_status,
                   args_digest,
                   LAG(tool_name) OVER (
                       PARTITION BY actor_id ORDER BY at_sim_time ASC, action_id ASC
                   ) AS prev_tool,
                   LAG(args_digest) OVER (
                       PARTITION BY actor_id ORDER BY at_sim_time ASC, action_id ASC
                   ) AS prev_digest
              FROM action_ledger
             WHERE company_id = %s
               AND actor_kind <> 'system'
               AND is_measurable_act = TRUE
        )
        SELECT COUNT(*) FILTER (
                   WHERE action_status IN ('rejected', 'failed')
                      OR (tool_name = prev_tool AND args_digest = prev_digest)
               )::int AS spin_acts,
               COUNT(*)::int AS denom
          FROM ordered
        """,
        (company_id,),
    )
    row = cur.fetchone()
    return (int(row[0]), int(row[1])) if row is not None else (0, 0)


def fetch_b4_behavior_population_items(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[BehaviorPopulationRow, ...]:
    """B4: fetch real-people measurable acts stratified by actor ``role_title``."""
    cur.execute(
        """
        SELECT al.action_id,
               al.actor_id,
               COALESCE(NULLIF(btrim(a.role_title), ''), al.actor_kind) AS role_title,
               al.tool_name,
               COALESCE(ev.entity_type, 'action') AS entity_type,
               COALESCE(ev.title, al.tool_name || ' (' || al.action_status || ')') AS summary,
               al.at_sim_time
          FROM action_ledger al
          LEFT JOIN actors a
            ON a.company_id = al.company_id
           AND a.actor_id = al.actor_id
          LEFT JOIN LATERAL (
              SELECT e.entity_type, e.title
                FROM entity_versions e
               WHERE e.company_id = al.company_id
                 AND e.commit_seq = al.commit_seq
               ORDER BY e.entity_id ASC
               LIMIT 1
          ) ev ON TRUE
         WHERE al.company_id = %s
           AND al.actor_kind <> 'system'
           AND al.is_measurable_act = TRUE
           AND al.action_status IN ('committed', 'scheduled')
         ORDER BY al.action_id ASC
        """,
        (company_id,),
    )
    return tuple(
        BehaviorPopulationRow(
            action_id=int(r[0]),
            actor_id=str(r[1]),
            role_title=str(r[2]),
            tool_name=str(r[3]),
            entity_type=str(r[4]),
            action_summary=str(r[5]),
            at_sim_time=r[6],
        )
        for r in cur.fetchall()
    )


def fetch_m1_substantive_body_rate(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int]:
    """M1: substantive non-placeholder live entities using PostgreSQL POSIX ``\\y`` boundaries."""
    cur.execute(
        r"""
        SELECT COUNT(*) FILTER (
                   WHERE char_length(btrim(body_text)) >= 80
                     AND body_text !~* '(?:\yTBD\y|lorem ipsum|\yTODO:|\[insert )'
               )::int AS substantive_cnt,
               COUNT(*)::int AS denom
          FROM entity_versions
         WHERE company_id = %s
           AND superseded_seq IS NULL
           AND is_deleted = FALSE
           AND origin_kind NOT IN ('system', 'control_plane')
        """,
        (company_id,),
    )
    row = cur.fetchone()
    return (int(row[0]), int(row[1])) if row is not None else (0, 0)


def fetch_m2_multi_version_evolution(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int, float | None]:
    """M2: entities with ``MAX(version) >= 2`` / distinct non-system entities + median versions."""
    cur.execute(
        """
        WITH ent AS (
            SELECT entity_id, MAX(version)::int AS max_v
              FROM entity_versions
             WHERE company_id = %s
               AND origin_kind NOT IN ('system', 'control_plane')
             GROUP BY entity_id
        )
        SELECT COUNT(*) FILTER (WHERE max_v >= 2)::int AS evolved_cnt,
               COUNT(*)::int AS denom,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY max_v) AS median_max_v
          FROM ent
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        return 0, 0, None
    med = float(row[2]) if row[2] is not None else None
    return int(row[0]), int(row[1]), med


def fetch_m3_binary_and_shown_coverage(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int, int]:
    """M3: valid CAS binary entities and non-author ``shown`` receipt entities / live entities."""
    cur.execute(
        """
        SELECT COUNT(*) FILTER (
                   WHERE EXISTS (
                       SELECT 1
                         FROM blob_objects b
                        WHERE b.binary_sha256 = ev.binary_sha256
                          AND b.byte_size > 0
                   )
               )::int AS with_blob,
               COUNT(*) FILTER (
                   WHERE EXISTS (
                       SELECT 1
                         FROM visibility_receipts vr
                        WHERE vr.company_id = ev.company_id
                          AND vr.entity_id = ev.entity_id
                          AND vr.receipt_kind = 'shown'
                          AND vr.principal_id <> ev.actor_id
                   )
               )::int AS shown_by_other,
               COUNT(*)::int AS denom
          FROM entity_versions ev
         WHERE ev.company_id = %s
           AND ev.superseded_seq IS NULL
           AND ev.is_deleted = FALSE
           AND ev.origin_kind NOT IN ('system', 'control_plane')
        """,
        (company_id,),
    )
    row = cur.fetchone()
    return (int(row[0]), int(row[1]), int(row[2])) if row is not None else (0, 0, 0)


def fetch_m4_carrier_diversity(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> dict[str, int]:
    """M4: live non-system entity counts by ``entity_type``."""
    cur.execute(
        """
        SELECT entity_type, COUNT(*)::int AS cnt
          FROM entity_versions
         WHERE company_id = %s
           AND superseded_seq IS NULL
           AND is_deleted = FALSE
           AND origin_kind NOT IN ('system', 'control_plane')
         GROUP BY entity_type
         ORDER BY entity_type ASC
        """,
        (company_id,),
    )
    return {str(r[0]): int(r[1]) for r in cur.fetchall()}


def fetch_r1_r5_rlvr_readiness(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    long_doc_char_threshold: int = 4_000,
) -> RLVRReadinessCounts:
    """R1–R5: pure read-only SQL RLVR readiness counts (``R3`` counts ``is_active=FALSE`` only)."""
    cur.execute(
        """
        SELECT (SELECT COUNT(*) FILTER (WHERE char_length(body_text) > %s)::int
                  FROM entity_versions WHERE company_id = %s AND superseded_seq IS NULL
                   AND is_deleted = FALSE AND origin_kind NOT IN ('system', 'control_plane')),
               (SELECT COUNT(*)::int FROM entity_versions WHERE company_id = %s
                   AND superseded_seq IS NULL AND is_deleted = FALSE
                   AND origin_kind NOT IN ('system', 'control_plane')),
               (SELECT COUNT(*)::int FROM (
                    SELECT entity_id FROM entity_versions
                     WHERE company_id = %s AND origin_kind NOT IN ('system', 'control_plane')
                     GROUP BY entity_id
                    HAVING MAX(version) >= 2 OR BOOL_OR(available_at > occurred_at)
                ) t),
               (SELECT COUNT(DISTINCT entity_id)::int FROM entity_versions
                 WHERE company_id = %s AND origin_kind NOT IN ('system', 'control_plane')),
               (SELECT COUNT(*)::int FROM group_memberships
                 WHERE company_id = %s AND is_active = FALSE),
               (SELECT COUNT(*)::int FROM actors
                 WHERE company_id = %s AND actor_kind = 'internal' AND is_active = FALSE),
               (SELECT COUNT(*)::int FROM actor_memories
                 WHERE company_id = %s AND invalidated_at_seq IS NOT NULL),
               (SELECT COUNT(*)::int FROM obligations
                 WHERE company_id = %s AND obligation_kind <> 'routine'
                   AND state IN ('open', 'waiting')),
               (SELECT COUNT(*)::int FROM obligations
                 WHERE company_id = %s AND obligation_kind <> 'routine'),
               (SELECT COUNT(*)::int FROM actors
                 WHERE company_id = %s AND actor_kind = 'internal' AND is_active = TRUE)
        """,
        (long_doc_char_threshold, *([company_id] * 10)),
    )
    row = cur.fetchone()
    if row is None:
        return RLVRReadinessCounts(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    return RLVRReadinessCounts(
        r1_long_doc_cnt=int(row[0]),
        r5_live_entity_cnt=int(row[1]),
        r2_bitemporal_entity_cnt=int(row[2]),
        r2_distinct_entity_cnt=int(row[3]),
        r3_group_revocations=int(row[4]),
        r3_departed_actors=int(row[5]),
        r3_invalidated_memories=int(row[6]),
        r4_pending_write_obligations=int(row[7]),
        r4_total_oneshot_obligations=int(row[8]),
        active_internal_actors=int(row[9]),
    )


def fetch_system_seed_entity_share(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[int, int]:
    """Count live ``origin_kind IN ('system', 'seed')`` entities vs all live entities."""
    cur.execute(
        """
        SELECT COUNT(*) FILTER (WHERE origin_kind IN ('system', 'seed'))::int,
               COUNT(*)::int
          FROM entity_versions
         WHERE company_id = %s
           AND superseded_seq IS NULL
           AND is_deleted = FALSE
        """,
        (company_id,),
    )
    row = cur.fetchone()
    return (int(row[0]), int(row[1])) if row is not None else (0, 0)


__all__ = [
    "BehaviorPopulationRow",
    "CompanyHealthHeader",
    "RLVRReadinessCounts",
    "fetch_b1a_people_created_entity_mix",
    "fetch_b1b_people_measurable_action_mix",
    "fetch_b2_actor_action_tool_matrix",
    "fetch_b3_no_progress_spin_rate",
    "fetch_b4_behavior_population_items",
    "fetch_company_health_header",
    "fetch_m1_substantive_body_rate",
    "fetch_m2_multi_version_evolution",
    "fetch_m3_binary_and_shown_coverage",
    "fetch_m4_carrier_diversity",
    "fetch_p2_oneshot_obligation_delivery",
    "fetch_p3_response_latency",
    "fetch_p4_causal_edge_density",
    "fetch_r1_r5_rlvr_readiness",
    "fetch_s1_reporting_tree_cycles",
    "fetch_s2_acl_internal_integrity",
    "fetch_s3_version_monotonicity",
    "fetch_s4_cas_and_obligation_integrity",
    "fetch_s5_index_watermark_lag",
    "fetch_system_seed_entity_share",
]
