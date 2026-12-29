"""Bitemporal ``WITH RECURSIVE`` SQL templates for scope completeness proofs (TC-20).

Centralized single source of truth shared by ``completeness.py`` and ``EXPLAIN`` tests.
Every recursive base and step strictly enforces ``(snapshot_seq, as_of)`` bitemporal bounds,
explicit cycle-detection paths, and depth-overflow probes (``depth <= max_depth``).
"""

from __future__ import annotations

ORG_REPORTING_TREE_RECURSIVE_SQL = """
WITH RECURSIVE org_tree(actor_id, depth, path) AS (
    SELECT %s::text, 0, ARRAY[%s::text]::text[]
    UNION ALL
    SELECT e.src_entity_id, ot.depth + 1, ot.path || e.src_entity_id
      FROM org_tree ot
      JOIN entity_edges e
        ON e.company_id = %s
       AND e.dst_entity_id = ot.actor_id
       AND e.edge_kind = ANY(%s::text[])
       AND e.is_active = TRUE
       AND e.commit_seq <= %s
       AND e.available_at <= %s
       AND (
           e.superseded_seq IS NULL
           OR e.superseded_seq > %s
           OR e.superseded_available_at > %s
       )
     WHERE NOT (e.src_entity_id = ANY(ot.path))
       AND ot.depth <= %s
)
SELECT actor_id, MIN(depth) AS min_depth
  FROM org_tree
 GROUP BY actor_id
 ORDER BY actor_id ASC
"""

ORG_TREE_ENTITIES_SQL = """
SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
       ev.actor_id, ev.available_at, ev.title, ev.body_text,
       ev.metadata_json, ev.content_sha256
  FROM entity_versions ev
 WHERE ev.company_id = %s
   AND ev.actor_id = ANY(%s::text[])
   AND ev.commit_seq <= %s
   AND ev.available_at <= %s
   AND (
       ev.superseded_seq IS NULL
       OR ev.superseded_seq > %s
       OR ev.superseded_available_at > %s
   )
   AND ev.is_deleted = FALSE
   AND ev.acl_tokens && %s::int4[]
   AND (%s::timestamptz IS NULL OR ev.available_at >= %s::timestamptz)
   AND (%s::timestamptz IS NULL OR ev.available_at <= %s::timestamptz)
   AND (%s::text[] IS NULL OR ev.entity_type = ANY(%s::text[]))
 ORDER BY ev.entity_id ASC
 LIMIT %s
"""

GROUP_HIERARCHY_RECURSIVE_SQL = """
WITH RECURSIVE grp_tree(node_id, node_kind, depth, path) AS (
    SELECT g_id, 'group'::text, 0, ARRAY[g_id]::text[]
      FROM unnest(%s::text[]) AS g_id
    UNION ALL
    SELECT gm.member_id, gm.member_kind, gt.depth + 1, gt.path || gm.member_id
      FROM grp_tree gt
      JOIN group_memberships gm
        ON gm.company_id = %s
       AND gm.group_id = gt.node_id
       AND gm.is_active = TRUE
       AND gm.commit_seq <= %s
       AND gm.available_at <= %s
       AND (
           gm.superseded_seq IS NULL
           OR gm.superseded_seq > %s
           OR gm.superseded_available_at > %s
       )
      LEFT JOIN org_groups og
        ON gm.member_kind = 'group'
       AND og.company_id = gm.company_id
       AND og.group_id = gm.member_id
     WHERE gt.node_kind = 'group'
       AND (%s::boolean OR gm.member_kind = 'group')
       AND (
           gm.member_kind <> 'group'
           OR (og.acl_token_id IS NOT NULL AND og.acl_token_id = ANY(%s::int4[]))
       )
       AND NOT (gm.member_id = ANY(gt.path))
       AND gt.depth <= %s
)
SELECT node_id, node_kind, MIN(depth) AS min_depth
  FROM grp_tree
 GROUP BY node_id, node_kind
 ORDER BY node_kind ASC, node_id ASC
"""

GROUP_HIERARCHY_ENTITIES_SQL = """
SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
       ev.actor_id, ev.available_at, ev.title, ev.body_text,
       ev.metadata_json, ev.content_sha256
  FROM entity_versions ev
 WHERE ev.company_id = %s
   AND (
       ev.parent_entity_id = ANY(%s::text[])
       OR (%s::boolean AND ev.actor_id = ANY(%s::text[]))
   )
   AND ev.commit_seq <= %s
   AND ev.available_at <= %s
   AND (
       ev.superseded_seq IS NULL
       OR ev.superseded_seq > %s
       OR ev.superseded_available_at > %s
   )
   AND ev.is_deleted = FALSE
   AND ev.acl_tokens && %s::int4[]
   AND (%s::timestamptz IS NULL OR ev.available_at >= %s::timestamptz)
   AND (%s::timestamptz IS NULL OR ev.available_at <= %s::timestamptz)
   AND (%s::text[] IS NULL OR ev.entity_type = ANY(%s::text[]))
 ORDER BY ev.entity_id ASC
 LIMIT %s
"""

PROJECT_GRAPH_VISIBLE_RECURSIVE_SQL = """
WITH RECURSIVE visible_entities AS (
    SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
           ev.actor_id, ev.available_at, ev.title, ev.body_text,
           ev.metadata_json, ev.content_sha256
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
),
scope_graph(entity_id, depth, path) AS (
    SELECT ve.entity_id, 0, ARRAY[ve.entity_id]::text[]
      FROM visible_entities ve
     WHERE ve.entity_id = ANY(%s::text[])
        OR ve.parent_entity_id = ANY(%s::text[])
    UNION ALL
    SELECT nxt.entity_id, sg.depth + 1, sg.path || nxt.entity_id
      FROM scope_graph sg
      JOIN entity_edges e
        ON e.company_id = %s
       AND (e.src_entity_id = sg.entity_id OR e.dst_entity_id = sg.entity_id)
       AND e.is_active = TRUE
       AND e.commit_seq <= %s
       AND e.available_at <= %s
       AND (
           e.superseded_seq IS NULL
           OR e.superseded_seq > %s
           OR e.superseded_available_at > %s
       )
       AND (%s::text[] IS NULL OR e.edge_kind = ANY(%s::text[]))
      JOIN visible_entities nxt
        ON nxt.entity_id = CASE
            WHEN e.src_entity_id = sg.entity_id THEN e.dst_entity_id
            ELSE e.src_entity_id
        END
     WHERE NOT (nxt.entity_id = ANY(sg.path))
       AND sg.depth <= %s
),
unique_scope AS (
    SELECT entity_id, MIN(depth) AS min_depth
      FROM scope_graph
     GROUP BY entity_id
),
depth_probe AS (
    SELECT EXISTS (
        SELECT 1 FROM unique_scope WHERE min_depth > %s
    ) AS depth_truncated
),
filtered_rows AS (
    SELECT ve.entity_id, ve.version, ve.entity_type, ve.parent_entity_id,
           ve.actor_id, ve.available_at, ve.title, ve.body_text,
           ve.metadata_json, ve.content_sha256
      FROM unique_scope us
      JOIN visible_entities ve ON ve.entity_id = us.entity_id
     WHERE us.min_depth <= %s
       AND (%s::timestamptz IS NULL OR ve.available_at >= %s::timestamptz)
       AND (%s::timestamptz IS NULL OR ve.available_at <= %s::timestamptz)
       AND (%s::text[] IS NULL OR ve.entity_type = ANY(%s::text[]))
     ORDER BY ve.entity_id ASC
     LIMIT %s
)
SELECT fr.entity_id, fr.version, fr.entity_type, fr.parent_entity_id,
       fr.actor_id, fr.available_at, fr.title, fr.body_text,
       fr.metadata_json, fr.content_sha256, dp.depth_truncated
  FROM depth_probe dp
  LEFT JOIN filtered_rows fr ON TRUE
 ORDER BY fr.entity_id ASC
"""
