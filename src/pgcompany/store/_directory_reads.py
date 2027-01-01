"""Pure read-only bitemporal + ACL + Overlay directory lookup queries (TC-28).

Whitelisted in ``_STORE_READONLY_MODULES`` (strictly ``SELECT`` statements, zero writes,
obeys ``R12-STORE-BOTTOM-LAYER``). Enforces strict ACL isolation (zero private group or
unauthorized external actor leakage) and ambiguity rejection for non-exact queries matching
``>= 2`` distinct actors or groups.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.store import _exploration_reads, _overlay_reads


def _fetch_principal_member_group_ids_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    iso: BranchScope | None,
    eff_base_seq: int,
) -> set[str]:
    """Return ALL group IDs (including ``mail_group``) that ``principal_id`` belongs to at (S,T)."""
    if iso is None:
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
            SELECT DISTINCT group_id FROM ancestor_groups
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
            ),
        )
    else:
        slot_id = iso.slot_id
        bid = iso.branch_id
        cur.execute(
            """
            WITH RECURSIVE merged_gm AS (
                SELECT bgm.group_id, bgm.member_id, bgm.member_kind, bgm.is_active
                  FROM branch_group_memberships bgm
                 WHERE bgm.slot_id = %s AND bgm.branch_id = %s AND bgm.company_id = %s
                   AND bgm.commit_seq <= %s AND bgm.available_at <= %s
                   AND (
                       bgm.superseded_seq IS NULL
                       OR bgm.superseded_seq > %s
                       OR bgm.superseded_available_at > %s
                   )
                UNION ALL
                SELECT gm.group_id, gm.member_id, gm.member_kind, gm.is_active
                  FROM group_memberships gm
                 WHERE gm.company_id = %s
                   AND gm.commit_seq <= %s AND gm.available_at <= %s
                   AND (
                       gm.superseded_seq IS NULL
                       OR gm.superseded_seq > %s
                       OR gm.superseded_available_at > %s
                   )
                   AND NOT EXISTS (
                       SELECT 1 FROM branch_group_memberships bgm
                        WHERE bgm.slot_id = %s AND bgm.branch_id = %s
                          AND bgm.company_id = gm.company_id
                          AND bgm.group_id = gm.group_id
                          AND bgm.member_id = gm.member_id
                          AND bgm.commit_seq <= %s AND bgm.available_at <= %s
                   )
            ),
            ancestor_groups(group_id, path) AS (
                SELECT m.group_id, ARRAY[m.group_id]::text[]
                  FROM merged_gm m
                 WHERE m.member_id = %s AND m.member_kind = 'actor' AND m.is_active = TRUE
                UNION ALL
                SELECT pm.group_id, ag.path || pm.group_id
                  FROM ancestor_groups ag
                  JOIN merged_gm pm
                    ON pm.member_id = ag.group_id
                   AND pm.member_kind = 'group'
                   AND pm.is_active = TRUE
                 WHERE NOT (pm.group_id = ANY(ag.path))
            )
            SELECT DISTINCT group_id FROM ancestor_groups
            """,
            (
                slot_id,
                bid,
                company_id,
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
                company_id,
                eff_base_seq,
                as_of,
                eff_base_seq,
                as_of,
                slot_id,
                bid,
                snapshot_seq,
                as_of,
                principal_id,
            ),
        )
    return {str(r[0]) for r in cur.fetchall()}


def _fetch_connected_actor_ids_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    principal_tokens: tuple[int, ...],
    authorized_group_ids: set[str],
    snapshot_seq: int,
    as_of: datetime,
    iso: BranchScope | None,
    eff_base_seq: int,
) -> set[str]:
    """Return actor IDs authorized via shared groups, visible records, or shared obligations."""
    connected: set[str] = {principal_id}
    if authorized_group_ids:
        members = _overlay_reads.fetch_group_actor_members_merged(
            cur,
            company_id=company_id,
            group_ids=sorted(authorized_group_ids),
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            branch=iso,
        )
        connected.update(members)

    tok_list = list(principal_tokens)
    if iso is None:
        cur.execute(
            """
            SELECT ev.actor_id,
                   ev.metadata_json->'recipients',
                   ev.metadata_json->'attendees',
                   ev.metadata_json->'participants',
                   ev.metadata_json->>'vendor_actor_id'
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
            """,
            (company_id, snapshot_seq, as_of, snapshot_seq, as_of, tok_list),
        )
    else:
        slot_id = iso.slot_id
        bid = iso.branch_id
        cur.execute(
            """
            WITH branch_overridden AS (
                SELECT DISTINCT bev.entity_id
                  FROM branch_entity_versions bev
                 WHERE bev.slot_id = %s AND bev.branch_id = %s AND bev.company_id = %s
                   AND bev.commit_seq <= %s AND bev.available_at <= %s
            )
            SELECT actor_id, recipients, attendees, participants, vendor_actor_id FROM (
                SELECT bev.actor_id,
                       bev.metadata_json->'recipients' AS recipients,
                       bev.metadata_json->'attendees' AS attendees,
                       bev.metadata_json->'participants' AS participants,
                       bev.metadata_json->>'vendor_actor_id' AS vendor_actor_id
                  FROM branch_entity_versions bev
                 WHERE bev.slot_id = %s AND bev.branch_id = %s AND bev.company_id = %s
                   AND bev.commit_seq <= %s AND bev.available_at <= %s
                   AND (
                       bev.superseded_seq IS NULL
                       OR bev.superseded_seq > %s
                       OR bev.superseded_available_at > %s
                   )
                   AND bev.is_deleted = FALSE
                   AND bev.acl_tokens && %s::int4[]
                UNION ALL
                SELECT ev.actor_id,
                       ev.metadata_json->'recipients' AS recipients,
                       ev.metadata_json->'attendees' AS attendees,
                       ev.metadata_json->'participants' AS participants,
                       ev.metadata_json->>'vendor_actor_id' AS vendor_actor_id
                  FROM entity_versions ev
                 WHERE ev.company_id = %s
                   AND ev.commit_seq <= %s AND ev.available_at <= %s
                   AND (
                       ev.superseded_seq IS NULL
                       OR ev.superseded_seq > %s
                       OR ev.superseded_available_at > %s
                   )
                   AND ev.is_deleted = FALSE
                   AND ev.acl_tokens && %s::int4[]
                   AND NOT EXISTS (
                       SELECT 1 FROM branch_overridden bo WHERE bo.entity_id = ev.entity_id
                   )
            ) vis
            """,
            (
                slot_id,
                bid,
                company_id,
                snapshot_seq,
                as_of,
                slot_id,
                bid,
                company_id,
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
                tok_list,
                company_id,
                eff_base_seq,
                as_of,
                eff_base_seq,
                as_of,
                tok_list,
            ),
        )
    for aid, recips, attendees, participants, vendor_aid in cur.fetchall():
        connected.add(str(aid))
        for raw_list in (recips, attendees, participants):
            if isinstance(raw_list, list):
                for item in raw_list:
                    if isinstance(item, str) and item:
                        connected.add(item)
        if isinstance(vendor_aid, str) and vendor_aid:
            connected.add(vendor_aid)

    obs, _ = _exploration_reads.list_actor_obligations_merged(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        state="all",
        limit=1_000,
        branch=iso,
    )
    for ob in obs:
        connected.add(str(ob["owner_id"]))
        connected.add(str(ob["requester_id"]))

    return connected


def _actor_active_at_slice(
    is_active_flag: bool,
    profile: dict[str, Any],
    *,
    eff_base_seq: int,
    as_of: datetime,
) -> bool:
    dep_seq_raw = profile.get("departed_at_seq")
    dep_time_raw = profile.get("departed_at_time")
    if dep_seq_raw is not None:
        dep_seq = int(dep_seq_raw)
        dep_time = datetime.fromisoformat(str(dep_time_raw)) if dep_time_raw else None
        return not (eff_base_seq >= dep_seq and (dep_time is None or as_of >= dep_time))
    return is_active_flag


def lookup_directory_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    group_id: str | None = None,
    role_query: str | None = None,
    include_inactive: bool = False,
    branch: BranchScope | None = None,
) -> dict[str, Any]:
    """ACL-enforced bitemporal directory lookup with strict disambiguation (TC-28).

    Returns a dict with ``lookup_status`` in ``{"ok", "ambiguous", "not_found"}``:
    - Private groups where caller is not a member at ``(S, T)`` are NEVER exposed.
    - Unauthorized external actors are NEVER exposed.
    - Non-exact queries matching ``>= 2`` distinct entries return ``lookup_status='ambiguous'``
      with the complete authorized ``candidates`` list (NEVER silently picking the first).
    """
    tokens, _use_live, iso, eff_base_seq = _exploration_reads.resolve_principal_tokens_merged(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        branch=branch,
    )
    if not tokens:
        return {"lookup_status": "ok", "actors": [], "groups": [], "ambiguous": False}

    cur.execute(
        "SELECT actor_kind FROM actors WHERE company_id = %s AND actor_id = %s",
        (company_id, principal_id),
    )
    caller_row = cur.fetchone()
    if caller_row is None:
        return {"lookup_status": "ok", "actors": [], "groups": [], "ambiguous": False}
    caller_kind = str(caller_row[0])

    auth_group_ids = _fetch_principal_member_group_ids_merged(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        iso=iso,
        eff_base_seq=eff_base_seq,
    )
    authorized_groups: list[dict[str, Any]] = []
    if auth_group_ids:
        cur.execute(
            """
            SELECT group_id, group_kind, display_name
              FROM org_groups
             WHERE company_id = %s AND group_id = ANY(%s)
             ORDER BY group_id ASC
            """,
            (company_id, sorted(auth_group_ids)),
        )
        for gid, gkind, gname in cur.fetchall():
            authorized_groups.append(
                {
                    "group_id": str(gid),
                    "group_kind": str(gkind),
                    "display_name": str(gname),
                }
            )

    connected_actor_ids = _fetch_connected_actor_ids_merged(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        principal_tokens=tokens,
        authorized_group_ids=auth_group_ids,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        iso=iso,
        eff_base_seq=eff_base_seq,
    )
    cur.execute(
        """
        SELECT actor_id, actor_kind, display_name, role_title, timezone, profile_json, is_active
          FROM actors
         WHERE company_id = %s
           AND actor_kind <> 'system'
         ORDER BY actor_id ASC
        """,
        (company_id,),
    )
    visible_actors: list[dict[str, Any]] = []
    for aid, akind, dname, rtitle, tz, pjson, is_act in cur.fetchall():
        aid_s = str(aid)
        akind_s = str(akind)
        profile = dict(pjson) if isinstance(pjson, dict) else {}
        active_at_slice = _actor_active_at_slice(
            bool(is_act), profile, eff_base_seq=eff_base_seq, as_of=as_of
        )
        if not include_inactive and not active_at_slice:
            continue
        if caller_kind == "internal":
            if akind_s == "external" and aid_s not in connected_actor_ids:
                continue
        elif aid_s not in connected_actor_ids:
            continue
        dept = str(profile.get("department") or "").strip() or None
        visible_actors.append(
            {
                "actor_id": aid_s,
                "actor_kind": akind_s,
                "display_name": str(dname),
                "role_title": str(rtitle),
                "department": dept,
                "timezone": str(tz),
                "is_active": active_at_slice,
            }
        )

    target_group: dict[str, Any] | None = None
    scoped_actors = visible_actors
    if group_id is not None:
        gq = group_id.strip()
        gql = gq.lower()
        exact_group = next(
            (g for g in authorized_groups if g["group_id"].lower() == gql),
            None,
        )
        if exact_group is not None:
            target_group = exact_group
        elif ":" in gq:
            # Canonical namespaced group_id (e.g. 'team:secret') MUST match exact ID only;
            # never fall back to substring matching that would hijack 'team:secret_public'!
            return {"lookup_status": "not_found", "query": gq, "ambiguous": False}
        else:
            exact_name_groups = [g for g in authorized_groups if g["display_name"].lower() == gql]
            matched_groups = (
                exact_name_groups
                if len(exact_name_groups) == 1
                else [
                    g
                    for g in authorized_groups
                    if gql in g["group_id"].lower() or gql in g["display_name"].lower()
                ]
            )
            if len(matched_groups) >= 2:
                candidates = [{"kind": "group", **g} for g in matched_groups]
                return {
                    "lookup_status": "ambiguous",
                    "query": gq,
                    "ambiguous": True,
                    "clarification_required": True,
                    "candidate_count": len(candidates),
                    "candidates": candidates,
                }
            if not matched_groups:
                return {"lookup_status": "not_found", "query": gq, "ambiguous": False}
            target_group = matched_groups[0]

        grp_member_ids = set(
            _overlay_reads.fetch_group_actor_members_merged(
                cur,
                company_id=company_id,
                group_ids=(target_group["group_id"],),
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                branch=iso,
            )
        )
        scoped_actors = [a for a in visible_actors if a["actor_id"] in grp_member_ids]

    if role_query is not None:
        rq = role_query.strip()
        rql = rq.lower()
        exact_actor = next(
            (a for a in scoped_actors if a["actor_id"].lower() == rql),
            None,
        )
        if exact_actor is not None:
            return {
                "lookup_status": "ok",
                "actors": [exact_actor],
                "groups": [target_group] if target_group is not None else [],
                "ambiguous": False,
            }
        exact_rq_group = (
            next((g for g in authorized_groups if g["group_id"].lower() == rql), None)
            if target_group is None
            else None
        )
        if exact_rq_group is not None:
            mids = set(
                _overlay_reads.fetch_group_actor_members_merged(
                    cur,
                    company_id=company_id,
                    group_ids=(exact_rq_group["group_id"],),
                    snapshot_seq=snapshot_seq,
                    as_of=as_of,
                    branch=iso,
                )
            )
            return {
                "lookup_status": "ok",
                "actors": [a for a in visible_actors if a["actor_id"] in mids],
                "groups": [exact_rq_group],
                "ambiguous": False,
            }
        if ":" in rq:
            # Canonical namespaced ID that did not match exactly MUST NOT prefix-hijack siblings!
            return {
                "lookup_status": "ok",
                "actors": [],
                "groups": [target_group] if target_group is not None else [],
                "ambiguous": False,
            }

        matched_actors = [
            a
            for a in scoped_actors
            if (
                rql in a["display_name"].lower()
                or rql in a["role_title"].lower()
                or rql in (a["department"] or "").lower()
                or rql in a["actor_id"].lower()
            )
        ]
        matched_groups = (
            [
                g
                for g in authorized_groups
                if rql in g["display_name"].lower() or rql in g["group_id"].lower()
            ]
            if target_group is None
            else []
        )
        # Disambiguate per entity kind (1 actor + 1 group is NOT ambiguous; >=2 actors OR >=2
        # groups is ambiguous!).
        if len(matched_actors) >= 2 or len(matched_groups) >= 2:
            candidates = [
                *({"kind": "actor", **a} for a in matched_actors),
                *({"kind": "group", **g} for g in matched_groups),
            ]
            return {
                "lookup_status": "ambiguous",
                "query": rq,
                "ambiguous": True,
                "clarification_required": True,
                "candidate_count": len(candidates),
                "candidates": candidates,
            }
        return {
            "lookup_status": "ok",
            "actors": matched_actors,
            "groups": [target_group] if target_group is not None else matched_groups,
            "ambiguous": False,
        }

    return {
        "lookup_status": "ok",
        "actors": scoped_actors,
        "groups": [target_group] if target_group is not None else authorized_groups,
        "ambiguous": False,
    }


__all__ = ["lookup_directory_merged"]
