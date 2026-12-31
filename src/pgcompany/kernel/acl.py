"""Compact ``INT4[]`` ACL registry, bitemporal group snapshots, visibility receipts & revocation.

Revocation and visibility invariants:
- Dynamic containers store their ``acl_token_id`` on entities; membership changes update
  ``principal_token_sets`` without rewriting historical entities.
- Mail groups expand recursively at send time (``freeze_mail_group_recipient_tokens``) and
  freeze recipient principal tokens into each message's ``acl_tokens`` so later joiners never
  inherit historical messages.
- In ``strict_revoke`` mode, ACL shrinkage or container removal atomically marks affected
  ``actor_memories`` rows with ``invalidated_at_seq = commit_seq`` inside the write transaction.
- ``visibility_receipts`` strictly records ``delivered``, ``shown``, or ``import_preserved``
  (never unprovable ``understood``).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import (
    INTERNAL_TOKEN_ID as INTERNAL_TOKEN_ID,
)
from pgcompany.contracts.kernel import (
    INTERNAL_TOKEN_KEY as INTERNAL_TOKEN_KEY,
)
from pgcompany.contracts.observation import (
    MemoryRevocationMode,
    VisibilityReceiptKind,
)
from pgcompany.store import _overlay_reads, overlay_adapter, readonly

_VALID_RECEIPT_KINDS: frozenset[str] = frozenset({"delivered", "shown", "import_preserved"})


def ensure_acl_token(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    token_kind: Literal["internal", "principal", "container"],
    token_key: str,
) -> int:
    """Idempotently allocate and return a compact ``INT4`` ACL token for ``token_key``."""
    cur.execute(
        "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
        (company_id, token_key),
    )
    row = cur.fetchone()
    if row is not None:
        return int(row[0])

    if token_kind == "internal" and token_key == INTERNAL_TOKEN_KEY:  # noqa: S105
        next_id = INTERNAL_TOKEN_ID
    else:
        cur.execute(
            "SELECT COALESCE(MAX(token_id), 1) + 1 FROM acl_token_dict WHERE company_id = %s",
            (company_id,),
        )
        max_row = cur.fetchone()
        next_id = int(max_row[0]) if max_row is not None else 2

    cur.execute(
        """
        INSERT INTO acl_token_dict (company_id, token_id, token_kind, token_key)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (company_id, token_key) DO NOTHING
        """,
        (company_id, next_id, token_kind, token_key),
    )
    cur.execute(
        "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
        (company_id, token_key),
    )
    final_row = cur.fetchone()
    if final_row is None:
        raise RuntimeError(f"Failed to allocate ACL token for {token_key!r}")
    return int(final_row[0])


def register_actor_acl(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    actor_kind: Literal["internal", "external", "system"],
    policy_seq: int = 0,
) -> int:
    """Allocate an actor's principal token and initialize ``principal_token_sets``."""
    tokens: set[int] = set()
    if actor_kind == "internal":
        tokens.add(
            ensure_acl_token(
                cur,
                company_id=company_id,
                token_kind="internal",  # noqa: S106
                token_key=INTERNAL_TOKEN_KEY,
            )
        )
    principal_token = ensure_acl_token(
        cur,
        company_id=company_id,
        token_kind="principal",  # noqa: S106
        token_key=actor_id,
    )
    tokens.add(principal_token)

    cur.execute(
        """
        INSERT INTO principal_token_sets (
            company_id, principal_id, token_ids, policy_seq, updated_at
        )
        VALUES (%s, %s, %s, %s, now())
        ON CONFLICT (company_id, principal_id)
        DO UPDATE SET
            token_ids = (
                SELECT ARRAY(
                    SELECT DISTINCT t
                      FROM unnest(principal_token_sets.token_ids || EXCLUDED.token_ids) AS t
                     ORDER BY t
                )
            ),
            policy_seq = GREATEST(principal_token_sets.policy_seq, EXCLUDED.policy_seq),
            updated_at = now()
        """,
        (company_id, actor_id, sorted(tokens), policy_seq),
    )
    return principal_token


def register_group_acl(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    group_id: str,
    group_kind: Literal["org_unit", "team", "mail_group", "channel", "space"],
    display_name: str,
) -> int | None:
    """Create/update an ``org_groups`` entry; allocate a container token for non-mail groups."""
    container_token: int | None = None
    if group_kind != "mail_group":
        container_token = ensure_acl_token(
            cur,
            company_id=company_id,
            token_kind="container",  # noqa: S106
            token_key=group_id,
        )

    cur.execute(
        """
        INSERT INTO org_groups (company_id, group_id, group_kind, display_name, acl_token_id)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (company_id, group_id)
        DO UPDATE SET
            group_kind = EXCLUDED.group_kind,
            display_name = EXCLUDED.display_name,
            acl_token_id = COALESCE(org_groups.acl_token_id, EXCLUDED.acl_token_id)
        """,
        (company_id, group_id, group_kind, display_name, container_token),
    )
    return container_token


def refresh_principal_token_set(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    policy_seq: int,
) -> tuple[int, ...]:
    """Recompute and persist live ``principal_token_sets`` for ``principal_id`` (cycle-safe)."""
    cur.execute(
        "SELECT actor_kind, is_active FROM actors WHERE company_id = %s AND actor_id = %s",
        (company_id, principal_id),
    )
    actor_row = cur.fetchone()
    if actor_row is None:
        return ()
    actor_kind = str(actor_row[0])
    is_active = bool(actor_row[1])
    if not is_active:
        cur.execute(
            """
            INSERT INTO principal_token_sets (
                company_id, principal_id, token_ids, policy_seq, updated_at
            )
            VALUES (%s, %s, %s, %s, now())
            ON CONFLICT (company_id, principal_id)
            DO UPDATE SET
                token_ids = '{}'::int4[],
                policy_seq = GREATEST(principal_token_sets.policy_seq + 1, EXCLUDED.policy_seq),
                updated_at = now()
            """,
            (company_id, principal_id, [], policy_seq),
        )
        return ()

    keys = [principal_id]
    if actor_kind == "internal":
        keys.append(INTERNAL_TOKEN_KEY)

    cur.execute(
        "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = ANY(%s)",
        (company_id, keys),
    )
    tokens: set[int] = {int(r[0]) for r in cur.fetchall()}

    cur.execute(
        """
        WITH RECURSIVE live_groups(group_id, path) AS (
            SELECT gm.group_id, ARRAY[gm.group_id]::text[]
              FROM group_memberships gm
             WHERE gm.company_id = %s
               AND gm.member_id = %s
               AND gm.member_kind = 'actor'
               AND gm.superseded_seq IS NULL
               AND gm.is_active = TRUE
            UNION ALL
            SELECT p.group_id, lg.path || p.group_id
              FROM live_groups lg
              JOIN group_memberships p
                ON p.company_id = %s
               AND p.member_id = lg.group_id
               AND p.member_kind = 'group'
               AND p.superseded_seq IS NULL
               AND p.is_active = TRUE
             WHERE NOT (p.group_id = ANY(lg.path))
        )
        SELECT DISTINCT og.acl_token_id
          FROM live_groups lg
          JOIN org_groups og
            ON og.company_id = %s
           AND og.group_id = lg.group_id
         WHERE og.acl_token_id IS NOT NULL
           AND og.group_kind <> 'mail_group'
        """,
        (company_id, principal_id, company_id, company_id),
    )
    for row in cur.fetchall():
        tokens.add(int(row[0]))

    sorted_tokens = sorted(tokens)
    cur.execute(
        """
        INSERT INTO principal_token_sets (
            company_id, principal_id, token_ids, policy_seq, updated_at
        )
        VALUES (%s, %s, %s, %s, now())
        ON CONFLICT (company_id, principal_id)
        DO UPDATE SET
            token_ids = EXCLUDED.token_ids,
            policy_seq = GREATEST(principal_token_sets.policy_seq + 1, EXCLUDED.policy_seq),
            updated_at = now()
        """,
        (company_id, principal_id, sorted_tokens, policy_seq),
    )
    return tuple(sorted_tokens)


def invalidate_revoked_entity_memories(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    new_acl_tokens: Sequence[int],
    is_deleted: bool,
    commit_seq: int,
    effective_at: datetime,
) -> int:
    """Write-time ``strict_revoke`` invalidation when an entity's ACL shrinks or is deleted."""
    if is_deleted:
        cur.execute(
            """
            UPDATE actor_memories
               SET invalidated_at_seq = %s,
                   invalidated_at_time = %s
             WHERE company_id = %s
               AND invalidated_at_seq IS NULL
               AND %s = ANY(source_entity_refs)
            """,
            (commit_seq, effective_at, company_id, entity_id),
        )
        return int(cur.rowcount)

    cur.execute(
        """
        UPDATE actor_memories am
           SET invalidated_at_seq = %s,
               invalidated_at_time = %s
         WHERE am.company_id = %s
           AND am.invalidated_at_seq IS NULL
           AND %s = ANY(am.source_entity_refs)
           AND NOT EXISTS (
               SELECT 1
                 FROM principal_token_sets pts
                WHERE pts.company_id = am.company_id
                  AND pts.principal_id = am.actor_id
                  AND pts.token_ids && %s::int4[]
           )
        """,
        (commit_seq, effective_at, company_id, entity_id, list(new_acl_tokens)),
    )
    return int(cur.rowcount)


def invalidate_actor_memories_for_lost_access(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    current_tokens: Sequence[int],
    commit_seq: int,
    effective_at: datetime,
) -> int:
    """Write-time ``strict_revoke`` invalidation when an actor loses container membership."""
    cur.execute(
        """
        UPDATE actor_memories am
           SET invalidated_at_seq = %s,
               invalidated_at_time = %s
         WHERE am.company_id = %s
           AND am.actor_id = %s
           AND am.invalidated_at_seq IS NULL
           AND EXISTS (
               SELECT 1
                 FROM unnest(am.source_entity_refs) AS ref_id
                 JOIN entity_versions ev
                   ON ev.company_id = am.company_id
                  AND ev.entity_id = ref_id
                  AND ev.superseded_seq IS NULL
                WHERE ev.is_deleted = TRUE
                   OR NOT (ev.acl_tokens && %s::int4[])
           )
        """,
        (commit_seq, effective_at, company_id, actor_id, list(current_tokens)),
    )
    return int(cur.rowcount)


def record_group_membership(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    group_id: str,
    member_id: str,
    member_kind: Literal["actor", "group"],
    commit_seq: int,
    available_at: datetime,
    is_active: bool = True,
    role_in_group: str = "member",
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
) -> None:
    """Append a bitemporal ``group_memberships`` transition and update live token sets."""
    # Backfill prior active transition if one exists
    cur.execute(
        """
        UPDATE group_memberships
           SET superseded_seq = %s,
               superseded_available_at = %s
         WHERE company_id = %s
           AND group_id = %s
           AND member_id = %s
           AND superseded_seq IS NULL
        """,
        (commit_seq, available_at, company_id, group_id, member_id),
    )

    cur.execute(
        """
        INSERT INTO group_memberships (
            company_id, group_id, member_id, member_kind, role_in_group,
            commit_seq, available_at, is_active
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            company_id,
            group_id,
            member_id,
            member_kind,
            role_in_group,
            commit_seq,
            available_at,
            is_active,
        ),
    )

    # Identify affected actors: single actor or recursive members of nested subgroup
    if member_kind == "actor":
        affected_actors: tuple[str, ...] = (member_id,)
    else:
        affected_actors = readonly.fetch_group_actor_members_at_slice(
            cur,
            company_id=company_id,
            group_ids=(member_id,),
            snapshot_seq=commit_seq,
            as_of=available_at,
        )

    for actor in affected_actors:
        updated_tokens = refresh_principal_token_set(
            cur,
            company_id=company_id,
            principal_id=actor,
            policy_seq=commit_seq,
        )
        if not is_active and memory_revocation_mode == "strict_revoke":
            invalidate_actor_memories_for_lost_access(
                cur,
                company_id=company_id,
                actor_id=actor,
                current_tokens=updated_tokens,
                commit_seq=commit_seq,
                effective_at=available_at,
            )


def revoke_actor_acl(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    commit_seq: int,
    effective_at: datetime,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
) -> int:
    """Offboard ``actor_id`` atomically: deactivate, clear all live tokens (incl. ``@internal``),
    stamp bitemporal departure metadata, and apply ``strict_revoke`` memory invalidation."""
    cur.execute(
        """
        UPDATE actors
           SET is_active = FALSE,
               profile_json = COALESCE(profile_json, '{}'::jsonb) || jsonb_build_object(
                   'departed_at_seq', %s::bigint,
                   'departed_at_time', %s::text
               )
         WHERE company_id = %s
           AND actor_id = %s
        """,
        (commit_seq, effective_at.isoformat(), company_id, actor_id),
    )
    cur.execute(
        """
        INSERT INTO principal_token_sets (
            company_id, principal_id, token_ids, policy_seq, updated_at
        )
        VALUES (%s, %s, %s, %s, now())
        ON CONFLICT (company_id, principal_id)
        DO UPDATE SET
            token_ids = '{}'::int4[],
            policy_seq = GREATEST(principal_token_sets.policy_seq + 1, EXCLUDED.policy_seq),
            updated_at = now()
        """,
        (company_id, actor_id, [], commit_seq),
    )
    if memory_revocation_mode == "strict_revoke":
        return invalidate_actor_memories_for_lost_access(
            cur,
            company_id=company_id,
            actor_id=actor_id,
            current_tokens=(),
            commit_seq=commit_seq,
            effective_at=effective_at,
        )
    return 0


def freeze_mail_group_recipient_tokens(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    group_ids: Sequence[str],
    extra_actor_ids: Sequence[str],
    snapshot_seq: int,
    as_of: datetime,
    branch: BranchScope | None = None,
) -> tuple[int, ...]:
    """Expand ``mail_group`` membership at send time and freeze concrete principal ``INT4[]``."""
    expanded = _overlay_reads.fetch_group_actor_members_merged(
        cur,
        company_id=company_id,
        group_ids=group_ids,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        branch=branch,
    )
    all_actors = sorted(set(expanded) | set(extra_actor_ids))
    if not all_actors:
        return ()

    cur.execute(
        """
        SELECT token_id
          FROM acl_token_dict
         WHERE company_id = %s
           AND token_kind = 'principal'
           AND token_key = ANY(%s)
         ORDER BY token_id ASC
        """,
        (company_id, all_actors),
    )
    return tuple(int(r[0]) for r in cur.fetchall())


def record_shown_visibility_receipt(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    version: int,
    at_sim_time: datetime,
    commit_seq: int,
    branch: BranchScope | None = None,
) -> None:
    """Record a ``shown`` visibility receipt in an independent short write transaction."""
    if branch is not None and branch.is_isolated:
        overlay_adapter.record_branch_visibility_receipt(
            conn,
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            version=version,
            receipt_kind="shown",
            at_sim_time=at_sim_time,
            commit_seq=commit_seq,
            branch=branch,
        )
        return
    with conn.transaction(), conn.cursor() as cur:
        record_visibility_receipt(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            version=version,
            receipt_kind="shown",
            at_sim_time=at_sim_time,
            commit_seq=commit_seq,
        )


def record_visibility_receipt(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    version: int,
    receipt_kind: VisibilityReceiptKind,
    at_sim_time: datetime,
    commit_seq: int,
) -> None:
    """Persist objective ``delivered``/``shown``/``import_preserved`` fact (never understood)."""
    if receipt_kind not in _VALID_RECEIPT_KINDS:
        raise ValueError(
            f"Unsupported visibility receipt_kind={receipt_kind!r}; "
            f"must be one of {sorted(_VALID_RECEIPT_KINDS)}"
        )
    cur.execute(
        """
        INSERT INTO visibility_receipts (
            company_id, principal_id, entity_id, version,
            receipt_kind, at_sim_time, commit_seq
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (company_id, principal_id, entity_id, version, receipt_kind)
        DO NOTHING
        """,
        (company_id, principal_id, entity_id, version, receipt_kind, at_sim_time, commit_seq),
    )
