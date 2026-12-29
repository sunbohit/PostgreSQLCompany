"""Server-side SQL statements for zero-copy counterfactual world fork (TC-17)."""

from __future__ import annotations

RECOMPUTE_PRINCIPAL_ACL_SETS_SQL = """
WITH RECURSIVE live_groups(actor_id, group_id, path) AS (
    SELECT gm.member_id, gm.group_id, ARRAY[gm.group_id]::text[]
      FROM group_memberships gm
     WHERE gm.world_id = %s
       AND gm.member_kind = 'actor'
       AND gm.superseded_seq IS NULL
       AND gm.is_active = TRUE
    UNION ALL
    SELECT lg.actor_id, p.group_id, lg.path || p.group_id
      FROM live_groups lg
      JOIN group_memberships p
        ON p.world_id = %s
       AND p.member_id = lg.group_id
       AND p.member_kind = 'group'
       AND p.superseded_seq IS NULL
       AND p.is_active = TRUE
     WHERE NOT (p.group_id = ANY(lg.path))
),
actor_base_tokens AS (
    SELECT a.actor_id, d.token_id
      FROM actors a
      JOIN acl_token_dict d
        ON d.world_id = a.world_id
       AND (
           d.token_key = a.actor_id
           OR (a.actor_kind = 'internal' AND d.token_key = '@internal')
       )
     WHERE a.world_id = %s
),
actor_container_tokens AS (
    SELECT lg.actor_id, og.acl_token_id AS token_id
      FROM live_groups lg
      JOIN org_groups og
        ON og.world_id = %s
       AND og.group_id = lg.group_id
     WHERE og.acl_token_id IS NOT NULL
       AND og.group_kind <> 'mail_group'
),
combined AS (
    SELECT actor_id, token_id FROM actor_base_tokens
    UNION
    SELECT actor_id, token_id FROM actor_container_tokens
)
INSERT INTO principal_token_sets (
    world_id, principal_id, token_ids, policy_seq, updated_at
)
SELECT %s,
       a.actor_id,
       COALESCE(
           ARRAY_AGG(c.token_id ORDER BY c.token_id) FILTER (WHERE c.token_id IS NOT NULL),
           '{}'::int4[]
       ),
       %s,
       now()
  FROM actors a
  LEFT JOIN combined c ON c.actor_id = a.actor_id
 WHERE a.world_id = %s
 GROUP BY a.actor_id
"""

SELECT_PARENT_RESERVATIONS_SQL = """
SELECT rr.reservation_id,
       rr.resource_id,
       rr.occupied_range,
       rr.activity_kind,
       rr.owner_event_id,
       (
           rr.is_active
           OR EXISTS (
               SELECT 1
                 FROM entity_versions ev
                WHERE ev.world_id = rr.world_id
                  AND ev.commit_seq <= %s
                  AND (ev.superseded_seq IS NULL OR ev.superseded_seq > %s)
                  AND ev.is_deleted = FALSE
                  AND ev.metadata_json->>'completion_dedup_token' = rr.owner_event_id
                  AND ev.metadata_json->>'status' = 'scheduled'
           )
       ) AS effective_is_active
  FROM resource_reservations rr
 WHERE rr.world_id = %s
   AND (
       NOT EXISTS (
           SELECT 1 FROM sim_event_queue q
            WHERE q.world_id = rr.world_id
              AND q.dedup_token = rr.owner_event_id
       )
       OR EXISTS (
           SELECT 1 FROM sim_event_queue q
            WHERE q.world_id = rr.world_id
              AND q.dedup_token = rr.owner_event_id
              AND q.reserved_seq < %s
       )
   )
 ORDER BY rr.reservation_id ASC
"""

COPY_ENTITY_VERSIONS_PLAIN_SQL = """
INSERT INTO entity_versions
SELECT %s, entity_id, version, entity_type, parent_entity_id,
       commit_seq, occurred_at, available_at, effective_time,
       CASE WHEN superseded_seq <= %s THEN superseded_seq ELSE NULL END,
       CASE WHEN superseded_seq <= %s THEN superseded_available_at ELSE NULL END,
       acl_tokens, origin_kind, actor_id, actor_kind,
       title, body_text, metadata_json,
       binary_sha256, content_sha256, command_id, is_deleted
  FROM entity_versions
 WHERE world_id = %s AND commit_seq <= %s
"""

COPY_ENTITY_VERSIONS_WITH_RES_MAP_SQL = """
WITH res_map AS (
    SELECT old_id, new_id
      FROM unnest(%s::text[], %s::text[]) AS t(old_id, new_id)
)
INSERT INTO entity_versions
SELECT %s, ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
       ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
       CASE WHEN ev.superseded_seq <= %s THEN ev.superseded_seq ELSE NULL END,
       CASE WHEN ev.superseded_seq <= %s THEN ev.superseded_available_at ELSE NULL END,
       ev.acl_tokens, ev.origin_kind, ev.actor_id, ev.actor_kind,
       ev.title, ev.body_text,
       CASE
           WHEN ev.metadata_json ? 'reservation_ids'
            AND jsonb_typeof(ev.metadata_json->'reservation_ids') = 'array'
           THEN jsonb_set(
               ev.metadata_json,
               '{reservation_ids}',
               COALESCE(
                   (
                       SELECT jsonb_agg(
                           to_jsonb(COALESCE(rm.new_id, elem.val))
                           ORDER BY elem.ord
                       )
                         FROM jsonb_array_elements_text(
                             ev.metadata_json->'reservation_ids'
                         ) WITH ORDINALITY AS elem(val, ord)
                         LEFT JOIN res_map rm ON rm.old_id = elem.val
                   ),
                   '[]'::jsonb
               )
           )
           ELSE ev.metadata_json
       END,
       ev.binary_sha256, ev.content_sha256, ev.command_id, ev.is_deleted
  FROM entity_versions ev
 WHERE ev.world_id = %s AND ev.commit_seq <= %s
"""

COPY_SEARCH_CHUNKS_SQL = """
INSERT INTO search_chunks (
    world_id, entity_id, version, chunk_ordinal, entity_type,
    parent_entity_id, parent_title, owner_actor_id, commit_seq,
    available_at, superseded_seq, superseded_available_at,
    acl_tokens, char_start, char_end, title_text, chunk_text, embedding
)
SELECT %s, entity_id, version, chunk_ordinal, entity_type,
       parent_entity_id, parent_title, owner_actor_id, commit_seq,
       available_at,
       CASE WHEN superseded_seq <= %s THEN superseded_seq ELSE NULL END,
       CASE WHEN superseded_seq <= %s THEN superseded_available_at ELSE NULL END,
       acl_tokens, char_start, char_end, title_text, chunk_text, embedding
  FROM search_chunks
 WHERE world_id = %s AND commit_seq <= %s
"""

COPY_OBLIGATIONS_SQL = """
INSERT INTO obligations (
    world_id, obligation_id, owner_id, requester_id, source_entity_id,
    obligation_kind, state, due_at, required_artifact,
    witness_commit_seq, cadence_json, updated_at
)
SELECT %s, ob.obligation_id, ob.owner_id, ob.requester_id, ob.source_entity_id,
       ob.obligation_kind,
       CASE
           WHEN ob.state = 'done'
            AND ob.witness_commit_seq IS NOT NULL
            AND ob.witness_commit_seq > %s
           THEN 'open'
           ELSE ob.state
       END,
       ob.due_at, ob.required_artifact,
       CASE WHEN ob.witness_commit_seq <= %s THEN ob.witness_commit_seq ELSE NULL END,
       ob.cadence_json, now()
  FROM obligations ob
 WHERE ob.world_id = %s
   AND (
       NOT EXISTS (
           SELECT 1 FROM entity_versions ev
            WHERE ev.world_id = ob.world_id
              AND ev.entity_id = ob.source_entity_id
       )
       OR EXISTS (
           SELECT 1 FROM entity_versions ev
            WHERE ev.world_id = ob.world_id
              AND ev.entity_id = ob.source_entity_id
              AND ev.commit_seq <= %s
       )
   )
"""
