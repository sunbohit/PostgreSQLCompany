"""Pure ``READ ONLY`` SQL queries for Material Usability (M1–M4) & RLVR Readiness (R1–R5).

Split from ``store/health_queries.py`` to keep every module cleanly under ``R8`` headroom.
All functions require an active ``psycopg.Cursor`` inside a caller-managed
``SET LOCAL TRANSACTION READ ONLY`` transaction (zero writes, zero DDL, zero ``task_cases`` SQL).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg


@dataclass(frozen=True)
class RLVRReadinessCounts:
    """Raw Layer 1–3 counts for the ``R1``–``R5`` RLVR readiness slice."""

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
    "RLVRReadinessCounts",
    "fetch_m1_substantive_body_rate",
    "fetch_m2_multi_version_evolution",
    "fetch_m3_binary_and_shown_coverage",
    "fetch_m4_carrier_diversity",
    "fetch_r1_r5_rlvr_readiness",
    "fetch_system_seed_entity_share",
]
