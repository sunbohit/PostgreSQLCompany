"""Pure read-only ``base ⊕ branch_delta`` queries for pooled UNLOGGED Overlay (TC-P1).

Whitelisted in ``_STORE_READONLY_MODULES`` (strictly ``SELECT`` queries, zero writes).
Provides unified ``*_merged`` helpers that seamlessly delegate to ``readonly`` / ``tool_queries``
when ``branch is None`` or ``not branch.is_isolated``, eliminating scattered ``if branch:``
conditionals from ``kernel/``, ``simulation/``, and ``retrieval/``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import (
    CommandConflictError,
    CompanyNotWritableError,
    UnsupportedBranchError,
)
from pgcompany.store import readonly, tool_queries


def validate_branch_for_company(branch: BranchScope | None, company_id: UUID) -> BranchScope | None:
    """Return active isolated ``BranchScope`` or ``None``; fail closed on mismatched company."""
    if branch is None or not branch.is_isolated:
        return None
    if branch.base_company_id != company_id:
        raise UnsupportedBranchError(
            f"BranchScope.base_company_id={branch.base_company_id} does not match "
            f"target company_id={company_id}"
        )
    return branch


def _branch_key(branch: BranchScope) -> tuple[int, str, int]:
    if branch.branch_id is None:
        raise UnsupportedBranchError("Expected isolated BranchScope with non-None branch_id")
    return branch.slot_id, branch.branch_id, branch.base_snapshot_seq


def fetch_branch_registry_row(
    cur: psycopg.Cursor[Any],
    *,
    branch: BranchScope,
) -> tuple[UUID, int, int, str] | None:
    """Read ``(base_company_id, base_snapshot_seq, current_commit_seq, status)`` for a branch."""
    slot_id, bid, _base_seq = _branch_key(branch)
    cur.execute(
        """
        SELECT base_company_id, base_snapshot_seq, current_commit_seq, status
          FROM branch_overlay_registry
         WHERE slot_id = %s AND branch_id = %s
        """,
        (slot_id, bid),
    )
    row = cur.fetchone()
    if row is None:
        return None
    return (row[0], int(row[1]), int(row[2]), str(row[3]))


def validate_active_branch_registry_row(
    row: tuple[Any, ...] | None,
    *,
    company_id: UUID,
    branch: BranchScope,
) -> int:
    """Fail closed unless ``row`` is an active registered branch matching ``branch``."""
    _slot_id, bid, base_seq = _branch_key(branch)
    if row is None:
        raise CompanyNotWritableError(
            f"Overlay branch {bid!r} in slot {branch.slot_id} is not registered"
        )
    reg_company, reg_seq, reg_cur_seq, reg_status = (
        row[0],
        int(row[1]),
        int(row[2]),
        str(row[3]),
    )
    if reg_company != company_id or reg_seq != base_seq:
        raise CommandConflictError(
            f"Branch ({branch.slot_id}, {bid!r}) is bound to "
            f"({reg_company}, seq={reg_seq}), not ({company_id}, seq={base_seq})"
        )
    if reg_status != "active":
        raise CompanyNotWritableError(
            f"Branch {bid!r} in slot {branch.slot_id} is already {reg_status!r}"
        )
    return reg_cur_seq


def resolve_branch_principal_tokens(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    branch: BranchScope,
    base_is_live_frontier: bool | None = None,
) -> tuple[int, ...]:
    """Resolve ``INT4[]`` ACL tokens over ``base ⊕ branch_group_memberships``."""
    slot_id, bid, base_seq = _branch_key(branch)
    eff_base_seq = min(snapshot_seq, base_seq)

    # Fast path: single round-trip checks branch_group_memberships AND fetches live tokens
    cur.execute(
        """
        SELECT EXISTS (
                   SELECT 1
                     FROM branch_group_memberships
                    WHERE slot_id = %s
                      AND branch_id = %s
                      AND company_id = %s
                      AND commit_seq <= %s
                    LIMIT 1
               ) AS has_branch_gm,
               (
                   SELECT token_ids
                     FROM principal_token_sets
                    WHERE company_id = %s AND principal_id = %s
               ) AS live_tokens
        """,
        (slot_id, bid, company_id, snapshot_seq, company_id, principal_id),
    )
    probe_row = cur.fetchone()
    has_branch_gm = bool(probe_row[0]) if probe_row is not None else False
    live_tokens_raw = probe_row[1] if probe_row is not None else None
    if not has_branch_gm:
        if base_is_live_frontier is None:
            frontier = readonly.fetch_company_frontier_state(
                cur, company_id=company_id, as_of=as_of
            )
            base_is_live_frontier = (
                frontier is not None and eff_base_seq >= frontier[0] and not frontier[1]
            )
        if base_is_live_frontier:
            if not live_tokens_raw:
                return ()
            return tuple(sorted({int(t) for t in live_tokens_raw}))
        return readonly.fetch_historical_principal_tokens(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=eff_base_seq,
            as_of=as_of,
        )

    # Merged path: check actor active/departure status first (identical to readonly.py)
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
        if eff_base_seq >= dep_seq and (dep_time is None or as_of >= dep_time):
            return ()
    elif not is_active:
        return ()

    keys = [principal_id]
    if actor_kind == "internal":
        keys.append("@internal")
    cur.execute(
        "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = ANY(%s)",
        (company_id, keys),
    )
    tokens: set[int] = {int(r[0]) for r in cur.fetchall()}

    cur.execute(
        """
        WITH RECURSIVE merged_gm AS (
            SELECT bgm.group_id, bgm.member_id, bgm.member_kind, bgm.is_active
              FROM branch_group_memberships bgm
             WHERE bgm.slot_id = %s
               AND bgm.branch_id = %s
               AND bgm.company_id = %s
               AND bgm.commit_seq <= %s
               AND bgm.available_at <= %s
               AND (
                   bgm.superseded_seq IS NULL
                   OR bgm.superseded_seq > %s
                   OR bgm.superseded_available_at > %s
               )
            UNION ALL
            SELECT gm.group_id, gm.member_id, gm.member_kind, gm.is_active
              FROM group_memberships gm
             WHERE gm.company_id = %s
               AND gm.commit_seq <= %s
               AND gm.available_at <= %s
               AND (
                   gm.superseded_seq IS NULL
                   OR gm.superseded_seq > %s
                   OR gm.superseded_available_at > %s
               )
               AND NOT EXISTS (
                   SELECT 1
                     FROM branch_group_memberships bgm
                    WHERE bgm.slot_id = %s
                      AND bgm.branch_id = %s
                      AND bgm.company_id = gm.company_id
                      AND bgm.group_id = gm.group_id
                      AND bgm.member_id = gm.member_id
                      AND bgm.commit_seq <= %s
                      AND bgm.available_at <= %s
               )
        ),
        ancestor_groups(group_id, path) AS (
            SELECT m.group_id, ARRAY[m.group_id]::text[]
              FROM merged_gm m
             WHERE m.member_id = %s
               AND m.member_kind = 'actor'
               AND m.is_active = TRUE
            UNION ALL
            SELECT pm.group_id, ag.path || pm.group_id
              FROM ancestor_groups ag
              JOIN merged_gm pm
                ON pm.member_id = ag.group_id
               AND pm.member_kind = 'group'
               AND pm.is_active = TRUE
             WHERE NOT (pm.group_id = ANY(ag.path))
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
            company_id,
        ),
    )
    for row in cur.fetchall():
        tokens.add(int(row[0]))
    return tuple(sorted(tokens))


def is_actor_in_group_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    group_id: str,
    snapshot_seq: int,
    as_of: datetime,
    branch: BranchScope | None = None,
) -> bool:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return tool_queries.is_actor_in_group_bitemporal(
            cur,
            company_id=company_id,
            actor_id=actor_id,
            group_id=group_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
        )
    slot_id, bid, base_seq = _branch_key(iso)
    eff_base_seq = min(snapshot_seq, base_seq)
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
        member_groups(gid, path) AS (
            SELECT m.group_id, ARRAY[m.group_id]::text[]
              FROM merged_gm m
             WHERE m.member_id = %s AND m.member_kind = 'actor' AND m.is_active = TRUE
            UNION ALL
            SELECT pm.group_id, mg.path || pm.group_id
              FROM member_groups mg
              JOIN merged_gm pm
                ON pm.member_id = mg.gid AND pm.member_kind = 'group' AND pm.is_active = TRUE
             WHERE NOT (pm.group_id = ANY(mg.path))
        )
        SELECT 1 FROM member_groups WHERE gid = %s LIMIT 1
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
            actor_id,
            group_id,
        ),
    )
    return cur.fetchone() is not None


def fetch_group_actor_members_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    group_ids: Sequence[str],
    snapshot_seq: int,
    as_of: datetime,
    branch: BranchScope | None = None,
) -> tuple[str, ...]:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return readonly.fetch_group_actor_members_at_slice(
            cur,
            company_id=company_id,
            group_ids=group_ids,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
        )
    if not group_ids:
        return ()
    slot_id, bid, base_seq = _branch_key(iso)
    eff_base_seq = min(snapshot_seq, base_seq)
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
        members(member_id, member_kind, visited_groups) AS (
            SELECT m.member_id, m.member_kind, ARRAY[m.group_id]::text[]
              FROM merged_gm m
             WHERE m.group_id = ANY(%s) AND m.is_active = TRUE
            UNION ALL
            SELECT c.member_id, c.member_kind, ms.visited_groups || c.group_id
              FROM members ms
              JOIN merged_gm c
                ON c.group_id = ms.member_id AND c.is_active = TRUE
             WHERE ms.member_kind = 'group'
               AND NOT (c.group_id = ANY(ms.visited_groups))
        )
        SELECT DISTINCT member_id
          FROM members
         WHERE member_kind = 'actor'
         ORDER BY member_id ASC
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
            list(group_ids),
        ),
    )
    return tuple(str(r[0]) for r in cur.fetchall())


def query_visible_entity_rows_branch(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    limit: int,
    entity_types: Sequence[str] | None,
    branch: BranchScope,
) -> list[tuple[Any, ...]]:
    """Return authorized ``entity_versions`` rows over ``base(base_seq) ⊕ branch_delta``."""
    if not principal_tokens or limit <= 0:
        return []
    slot_id, bid, base_seq = _branch_key(branch)
    eff_base_seq = min(snapshot_seq, base_seq)
    tok_list = list(principal_tokens)
    type_list = list(entity_types) if entity_types else None

    cur.execute(
        """
        WITH branch_overridden AS (
            SELECT DISTINCT bev.entity_id
              FROM branch_entity_versions bev
             WHERE bev.slot_id = %s
               AND bev.branch_id = %s
               AND bev.company_id = %s
               AND bev.commit_seq <= %s
               AND bev.available_at <= %s
        ),
        merged AS (
            SELECT bev.entity_id, bev.version, bev.entity_type, bev.parent_entity_id,
                   bev.commit_seq, bev.occurred_at, bev.available_at, bev.effective_time,
                   bev.actor_id, bev.title, bev.body_text, bev.metadata_json, bev.binary_sha256
              FROM branch_entity_versions bev
             WHERE bev.slot_id = %s
               AND bev.branch_id = %s
               AND bev.company_id = %s
               AND bev.commit_seq <= %s
               AND bev.available_at <= %s
               AND (
                   bev.superseded_seq IS NULL
                   OR bev.superseded_seq > %s
                   OR bev.superseded_available_at > %s
               )
               AND bev.is_deleted = FALSE
               AND bev.acl_tokens && %s::int4[]
               AND (%s::text[] IS NULL OR bev.entity_type = ANY(%s::text[]))
            UNION ALL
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
               AND ev.acl_tokens && %s::int4[]
               AND (%s::text[] IS NULL OR ev.entity_type = ANY(%s::text[]))
               AND NOT EXISTS (
                   SELECT 1 FROM branch_overridden bo WHERE bo.entity_id = ev.entity_id
               )
        )
        SELECT *
          FROM merged
         ORDER BY available_at ASC, commit_seq ASC, entity_id ASC
         LIMIT %s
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
            type_list,
            type_list,
            company_id,
            eff_base_seq,
            as_of,
            eff_base_seq,
            as_of,
            tok_list,
            type_list,
            type_list,
            limit,
        ),
    )
    return list(cur.fetchall())


def query_single_visible_entity_row_branch(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    branch: BranchScope,
) -> tuple[Any, ...] | None:
    """Slice-then-Authorize point read over ``base ⊕ branch_delta`` in ONE round-trip."""
    if not principal_tokens:
        return None
    slot_id, bid, base_seq = _branch_key(branch)
    eff_base_seq = min(snapshot_seq, base_seq)
    tok_set = set(principal_tokens)

    # Single query prioritizes branch row (prio=0) over base row (prio=1).
    # If branch row exists and is_deleted or lacks ACL, we immediately return None (no fallback!).
    cur.execute(
        """
        SELECT entity_id, version, entity_type, parent_entity_id,
               commit_seq, occurred_at, available_at, effective_time,
               actor_id, title, body_text, metadata_json, binary_sha256,
               is_deleted, acl_tokens
          FROM (
              SELECT 0 AS prio,
                     bev.entity_id, bev.version, bev.entity_type, bev.parent_entity_id,
                     bev.commit_seq, bev.occurred_at, bev.available_at, bev.effective_time,
                     bev.actor_id, bev.title, bev.body_text, bev.metadata_json, bev.binary_sha256,
                     bev.is_deleted, bev.acl_tokens
                FROM branch_entity_versions bev
               WHERE bev.slot_id = %s
                 AND bev.branch_id = %s
                 AND bev.company_id = %s
                 AND bev.entity_id = %s
                 AND bev.commit_seq <= %s
                 AND bev.available_at <= %s
                 AND (
                     bev.superseded_seq IS NULL
                     OR bev.superseded_seq > %s
                     OR bev.superseded_available_at > %s
                 )
              UNION ALL
              SELECT 1 AS prio,
                     ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                     ev.commit_seq, ev.occurred_at, ev.available_at, ev.effective_time,
                     ev.actor_id, ev.title, ev.body_text, ev.metadata_json, ev.binary_sha256,
                     ev.is_deleted, ev.acl_tokens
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
          ) merged
         ORDER BY prio ASC, version DESC
         LIMIT 1
        """,
        (
            slot_id,
            bid,
            company_id,
            entity_id,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
            entity_id,
            eff_base_seq,
            as_of,
            eff_base_seq,
            as_of,
        ),
    )
    row = cur.fetchone()
    if row is None or bool(row[13]):
        return None
    row_tokens = {int(t) for t in (row[14] or ())}
    if not (row_tokens & tok_set):
        return None
    return tuple(row[:13])


def fetch_authorized_entity_heads_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_ids: Sequence[str],
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    use_live_fast_path: bool,
    branch: BranchScope | None = None,
) -> dict[str, tuple[str, int, str, str, str | None]]:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return readonly.fetch_authorized_entity_heads(
            cur,
            company_id=company_id,
            entity_ids=entity_ids,
            principal_tokens=principal_tokens,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            use_live_fast_path=use_live_fast_path,
        )
    if not entity_ids or not principal_tokens:
        return {}
    slot_id, bid, base_seq = _branch_key(iso)
    eff_base_seq = min(snapshot_seq, base_seq)
    unique_ids = sorted(set(entity_ids))
    tok_set = set(principal_tokens)

    cur.execute(
        """
        SELECT DISTINCT ON (entity_id)
               entity_id, version, entity_type, title, binary_sha256,
               is_deleted, acl_tokens
          FROM (
              SELECT 0 AS prio,
                     bev.entity_id, bev.version, bev.entity_type, bev.title,
                     bev.binary_sha256, bev.is_deleted, bev.acl_tokens
                FROM branch_entity_versions bev
               WHERE bev.slot_id = %s AND bev.branch_id = %s AND bev.company_id = %s
                 AND bev.entity_id = ANY(%s)
                 AND bev.commit_seq <= %s AND bev.available_at <= %s
                 AND (
                     bev.superseded_seq IS NULL
                     OR bev.superseded_seq > %s
                     OR bev.superseded_available_at > %s
                 )
              UNION ALL
              SELECT 1 AS prio,
                     ev.entity_id, ev.version, ev.entity_type, ev.title,
                     ev.binary_sha256, ev.is_deleted, ev.acl_tokens
                FROM entity_versions ev
               WHERE ev.company_id = %s
                 AND ev.entity_id = ANY(%s)
                 AND ev.commit_seq <= %s AND ev.available_at <= %s
                 AND (
                     ev.superseded_seq IS NULL
                     OR ev.superseded_seq > %s
                     OR ev.superseded_available_at > %s
                 )
          ) merged
         ORDER BY entity_id ASC, prio ASC, version DESC
        """,
        (
            slot_id,
            bid,
            company_id,
            unique_ids,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
            unique_ids,
            eff_base_seq,
            as_of,
            eff_base_seq,
            as_of,
        ),
    )
    out: dict[str, tuple[str, int, str, str, str | None]] = {}
    for r in cur.fetchall():
        if not bool(r[5]) and ({int(t) for t in (r[6] or ())} & tok_set):
            eid = str(r[0])
            out[eid] = (eid, int(r[1]), str(r[2]), str(r[3]), str(r[4]) if r[4] else None)
    return out
