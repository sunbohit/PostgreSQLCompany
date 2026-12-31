"""Server-side SQL statements for zero-copy counterfactual company fork (TC-17)."""

from __future__ import annotations

RECOMPUTE_PRINCIPAL_ACL_SETS_SQL = """
WITH RECURSIVE live_groups(actor_id, group_id, path) AS (
    SELECT gm.member_id, gm.group_id, ARRAY[gm.group_id]::text[]
      FROM group_memberships gm
     WHERE gm.company_id = %s
       AND gm.member_kind = 'actor'
       AND gm.superseded_seq IS NULL
       AND gm.is_active = TRUE
    UNION ALL
    SELECT lg.actor_id, p.group_id, lg.path || p.group_id
      FROM live_groups lg
      JOIN group_memberships p
        ON p.company_id = %s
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
        ON d.company_id = a.company_id
       AND (
           d.token_key = a.actor_id
           OR (a.actor_kind = 'internal' AND d.token_key = '@internal')
       )
     WHERE a.company_id = %s
),
actor_container_tokens AS (
    SELECT lg.actor_id, og.acl_token_id AS token_id
      FROM live_groups lg
      JOIN org_groups og
        ON og.company_id = %s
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
    company_id, principal_id, token_ids, policy_seq, updated_at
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
  LEFT JOIN combined c
    ON c.actor_id = a.actor_id
   AND a.is_active = TRUE
 WHERE a.company_id = %s
 GROUP BY a.actor_id
"""

HAS_LATE_ACL_CHANGES_SQL = """
SELECT (
    EXISTS (
        SELECT 1 FROM group_memberships
         WHERE company_id = %s AND commit_seq > %s
    )
    OR EXISTS (
        SELECT 1 FROM actors
         WHERE company_id = %s
           AND (profile_json ? 'departed_at_seq')
           AND (profile_json->>'departed_at_seq')::bigint > %s
    )
)
"""

COPY_ACTORS_SQL = """
INSERT INTO actors
SELECT %s, actor_id, actor_kind, display_name, role_title, timezone,
       work_schedule_json,
       CASE
           WHEN (profile_json ? 'departed_at_seq')
            AND (profile_json->>'departed_at_seq')::bigint > %s
           THEN profile_json - 'departed_at_seq' - 'departed_at_time'
           ELSE profile_json
       END,
       CASE
           WHEN (profile_json ? 'departed_at_seq')
            AND (profile_json->>'departed_at_seq')::bigint > %s
           THEN TRUE
           ELSE is_active
       END
  FROM actors WHERE company_id = %s
"""

SELECT_PARENT_RESERVATIONS_SQL = """
SELECT rr.reservation_id,
       rr.resource_id,
       rr.occupied_range,
       rr.activity_kind,
       rr.owner_event_id,
       rr.created_commit_seq,
       CASE
           WHEN rr.cancelled_commit_seq IS NOT NULL AND rr.cancelled_commit_seq <= %s
           THEN FALSE
           WHEN rr.cancelled_commit_seq IS NOT NULL AND rr.cancelled_commit_seq > %s
           THEN TRUE
           ELSE rr.is_active
       END AS effective_is_active,
       CASE
           WHEN rr.cancelled_commit_seq IS NOT NULL AND rr.cancelled_commit_seq <= %s
           THEN rr.cancelled_commit_seq
           ELSE NULL
       END AS effective_cancelled_commit_seq
  FROM resource_reservations rr
 WHERE rr.company_id = %s
   AND rr.created_commit_seq <= %s
 ORDER BY rr.reservation_id ASC
"""

SELECT_ENTITIES_WITH_RESERVATION_IDS_SQL = """
SELECT entity_id, version, entity_type, parent_entity_id,
       title, body_text, metadata_json, binary_sha256, is_deleted
  FROM entity_versions
 WHERE company_id = %s
   AND commit_seq <= %s
   AND (
       (
           (metadata_json ? 'reservation_ids')
           AND jsonb_typeof(metadata_json->'reservation_ids') = 'array'
       )
       OR (
           (metadata_json ? 'reservation_id')
           AND jsonb_typeof(metadata_json->'reservation_id') = 'string'
       )
   )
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
 WHERE company_id = %s AND commit_seq <= %s
 ORDER BY entity_id ASC, version ASC
"""

COPY_ENTITY_VERSIONS_WITH_REMAPPED_META_SQL = """
WITH overrides AS (
    SELECT eid, ver, meta, sha
      FROM unnest(%s::text[], %s::int4[], %s::jsonb[], %s::char(64)[])
           AS t(eid, ver, meta, sha)
)
INSERT INTO entity_versions
SELECT %s, ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
       ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
       CASE WHEN ev.superseded_seq <= %s THEN ev.superseded_seq ELSE NULL END,
       CASE WHEN ev.superseded_seq <= %s THEN ev.superseded_available_at ELSE NULL END,
       ev.acl_tokens, ev.origin_kind, ev.actor_id, ev.actor_kind,
       ev.title, ev.body_text,
       COALESCE(ov.meta, ev.metadata_json),
       ev.binary_sha256,
       COALESCE(ov.sha, ev.content_sha256),
       ev.command_id, ev.is_deleted
  FROM entity_versions ev
  LEFT JOIN overrides ov
    ON ov.eid = ev.entity_id AND ov.ver = ev.version
 WHERE ev.company_id = %s AND ev.commit_seq <= %s
 ORDER BY ev.entity_id ASC, ev.version ASC
"""

COPY_SIM_EVENT_QUEUE_SQL = """
INSERT INTO sim_event_queue (
    company_id, scheduled_time, phase, reserved_seq, event_kind,
    actor_id, dedup_token, payload_json, status,
    created_commit_seq, completed_commit_seq
)
SELECT %s, scheduled_time, phase, reserved_seq, event_kind,
       actor_id, dedup_token, payload_json,
       CASE
           WHEN status = 'done'
            AND completed_commit_seq IS NOT NULL
            AND completed_commit_seq > %s
           THEN 'pending'
           WHEN status = 'done'
            AND completed_commit_seq IS NULL
            AND scheduled_time > %s
           THEN 'pending'
           ELSE status
       END,
       created_commit_seq,
       CASE
           WHEN completed_commit_seq IS NOT NULL AND completed_commit_seq <= %s
           THEN completed_commit_seq
           ELSE NULL
       END
  FROM sim_event_queue
 WHERE company_id = %s
   AND created_commit_seq <= %s
"""

COPY_SEARCH_CHUNKS_SQL = """
INSERT INTO search_chunks (
    company_id, entity_id, version, chunk_ordinal, entity_type,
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
 WHERE company_id = %s AND commit_seq <= %s
"""

COPY_OBLIGATIONS_SQL = """
INSERT INTO obligations (
    company_id, obligation_id, owner_id, requester_id, source_entity_id,
    obligation_kind, state, due_at, required_artifact,
    witness_commit_seq, cadence_json, updated_at
)
SELECT %s, ob.obligation_id, ob.owner_id, ob.requester_id, ob.source_entity_id,
       ob.obligation_kind,
       CASE
           WHEN ob.state IN ('done', 'cancelled', 'missed')
            AND ob.witness_commit_seq IS NOT NULL
            AND ob.witness_commit_seq > %s
           THEN 'open'
           ELSE ob.state
       END,
       ob.due_at, ob.required_artifact,
       CASE WHEN ob.witness_commit_seq <= %s THEN ob.witness_commit_seq ELSE NULL END,
       ob.cadence_json, now()
  FROM obligations ob
 WHERE ob.company_id = %s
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
"""

COPY_CONTROL_INTERVENTIONS_SQL = """
INSERT INTO control_interventions (
    intervention_id, company_id, operator_or_rule, lifecycle_phase,
    observed_seq, at_sim_time, reason, target_refs,
    change_json, expected_effect, created_at
)
SELECT gen_random_uuid(), %s, ci.operator_or_rule, ci.lifecycle_phase,
       ci.observed_seq, ci.at_sim_time, ci.reason, ci.target_refs,
       ci.change_json, ci.expected_effect, ci.created_at
  FROM control_interventions ci
 WHERE ci.company_id = %s
   AND COALESCE(
       CASE
           WHEN (ci.change_json ? 'commit_seq')
            AND (ci.change_json->>'commit_seq') ~ '^[0-9]+$'
           THEN (ci.change_json->>'commit_seq')::bigint
       END,
       (
           SELECT MAX(ev.commit_seq)
             FROM events ev
            WHERE ev.company_id = ci.company_id
              AND ev.origin_kind = 'control_plane'
              AND ev.payload_json->>'intervention_id' = ci.intervention_id::text
       ),
       ci.observed_seq
   ) <= %s
"""
