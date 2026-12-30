"""Pure read-only PostgreSQL queries supporting deterministic ``tool_compile`` pre-checks (TC-08).

Every function in this module executes strictly ``SELECT`` queries and belongs to the
``_STORE_READONLY_MODULES`` whitelist enforced by ``scripts/check_architecture.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

PATH_CASE_CONFLICT_SQL = """
SELECT 1
  FROM entity_versions
 WHERE company_id = %s
   AND superseded_seq IS NULL
   AND is_deleted = FALSE
   AND (metadata_json ? 'path')
   AND COALESCE(parent_entity_id, '') = COALESCE(%s::text, '')
   AND lower(metadata_json->>'path') = lower(%s)
   AND (%s::text IS NULL OR entity_id <> %s)
 LIMIT 1
"""


def fetch_company_tool_meta(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
) -> tuple[str, str, int, int] | None:
    """Return ``(domain_pack, lifecycle_state, current_epoch, current_commit_seq)``."""
    cur.execute(
        """
        SELECT domain_pack, lifecycle_state, current_epoch, current_commit_seq
          FROM companies
         WHERE company_id = %s
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        return None
    return (str(row[0]), str(row[1]), int(row[2]), int(row[3]))


def fetch_actor_identity_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
) -> tuple[Any, ...] | None:
    cur.execute(
        """
        SELECT actor_id, actor_kind, display_name, role_title, timezone, profile_json, is_active
          FROM actors
         WHERE company_id = %s
           AND actor_id = %s
        """,
        (company_id, actor_id),
    )
    return cur.fetchone()


def fetch_group_info_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    group_id: str,
) -> tuple[Any, ...] | None:
    cur.execute(
        """
        SELECT group_id, group_kind, display_name, acl_token_id, rules_json
          FROM org_groups
         WHERE company_id = %s
           AND group_id = %s
        """,
        (company_id, group_id),
    )
    return cur.fetchone()


def resolve_recipient_rows(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    ref: str,
) -> list[tuple[str, str, str, str | None]]:
    """Return matching ``(target_id, target_kind, display_name, actor_kind)`` candidates."""
    cleaned = ref.strip()
    if not cleaned:
        return []

    cur.execute(
        """
        SELECT actor_id, display_name, actor_kind
          FROM actors
         WHERE company_id = %s AND actor_id = %s AND is_active = TRUE
        """,
        (company_id, cleaned),
    )
    actor_row = cur.fetchone()
    if actor_row is not None:
        return [(str(actor_row[0]), "actor", str(actor_row[1]), str(actor_row[2]))]

    cur.execute(
        """
        SELECT group_id, group_kind, display_name
          FROM org_groups
         WHERE company_id = %s AND group_id = %s
        """,
        (company_id, cleaned),
    )
    group_row = cur.fetchone()
    if group_row is not None:
        return [(str(group_row[0]), str(group_row[1]), str(group_row[2]), None)]

    matches: list[tuple[str, str, str, str | None]] = []
    cur.execute(
        """
        SELECT actor_id, display_name, actor_kind
          FROM actors
         WHERE company_id = %s
           AND is_active = TRUE
           AND lower(display_name) = lower(%s)
         ORDER BY actor_id ASC
        """,
        (company_id, cleaned),
    )
    for r in cur.fetchall():
        matches.append((str(r[0]), "actor", str(r[1]), str(r[2])))

    cur.execute(
        """
        SELECT group_id, group_kind, display_name
          FROM org_groups
         WHERE company_id = %s
           AND lower(display_name) = lower(%s)
         ORDER BY group_id ASC
        """,
        (company_id, cleaned),
    )
    for r in cur.fetchall():
        matches.append((str(r[0]), str(r[1]), str(r[2]), None))
    return matches


def fetch_entity_version_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    version: int,
) -> tuple[Any, ...] | None:
    """Fetch the exact authorized ``(entity_id, version)`` slice row (never peeks at live head)."""
    cur.execute(
        """
        SELECT entity_id, version, entity_type, parent_entity_id, title, body_text,
               metadata_json, acl_tokens, content_sha256, available_at, binary_sha256, actor_id
          FROM entity_versions
         WHERE company_id = %s
           AND entity_id = %s
           AND version = %s
           AND is_deleted = FALSE
        """,
        (company_id, entity_id, version),
    )
    return cur.fetchone()


def entity_exists_any_version(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
) -> bool:
    cur.execute(
        "SELECT 1 FROM entity_versions WHERE company_id = %s AND entity_id = %s LIMIT 1",
        (company_id, entity_id),
    )
    return cur.fetchone() is not None


def has_case_insensitive_path_conflict(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    normalized_path: str,
    exclude_entity_id: str | None = None,
    parent_entity_id: str | None = None,
) -> bool:
    cur.execute(
        PATH_CASE_CONFLICT_SQL,
        (
            company_id,
            parent_entity_id,
            normalized_path,
            exclude_entity_id,
            exclude_entity_id,
        ),
    )
    return cur.fetchone() is not None


def fetch_acl_token_by_key(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    token_key: str,
) -> int | None:
    cur.execute(
        "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
        (company_id, token_key),
    )
    row = cur.fetchone()
    return int(row[0]) if row is not None else None


def is_actor_in_group_bitemporal(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    group_id: str,
    snapshot_seq: int,
    as_of: datetime,
) -> bool:
    """Return True if ``actor_id`` is a direct or nested active member of ``group_id``."""
    cur.execute(
        """
        WITH RECURSIVE member_groups(gid, path) AS (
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
            SELECT p.group_id, mg.path || p.group_id
              FROM member_groups mg
              JOIN group_memberships p
                ON p.company_id = %s
               AND p.member_id = mg.gid
               AND p.member_kind = 'group'
               AND p.is_active = TRUE
               AND p.commit_seq <= %s
               AND p.available_at <= %s
               AND (
                   p.superseded_seq IS NULL
                   OR p.superseded_seq > %s
                   OR p.superseded_available_at > %s
               )
             WHERE NOT (p.group_id = ANY(mg.path))
        )
        SELECT 1 FROM member_groups WHERE gid = %s LIMIT 1
        """,
        (
            company_id,
            actor_id,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            group_id,
        ),
    )
    return cur.fetchone() is not None


def fetch_obligation_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    obligation_id: str,
) -> tuple[Any, ...] | None:
    cur.execute(
        """
        SELECT obligation_id, owner_id, requester_id, source_entity_id,
               obligation_kind, state, due_at, required_artifact,
               witness_commit_seq, cadence_json
          FROM obligations
         WHERE company_id = %s
           AND obligation_id = %s
        """,
        (company_id, obligation_id),
    )
    return cur.fetchone()


def fetch_command_receipt_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    command_id: str,
) -> tuple[Any, ...] | None:
    """Fetch existing idempotency receipt for ``(company_id, command_id)`` (read-only)."""
    cur.execute(
        """
        SELECT status, commit_seq, error_code, result_json
          FROM command_receipts
         WHERE company_id = %s
           AND command_id = %s
        """,
        (company_id, command_id),
    )
    return cur.fetchone()


def fetch_committed_entities_for_commands(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    command_ids: list[str],
) -> tuple[str, ...]:
    """Return sorted distinct entity IDs written to ``entity_versions`` or ``events``."""
    if not command_ids:
        return ()
    found: set[str] = set()
    cur.execute(
        """
        SELECT DISTINCT entity_id
          FROM entity_versions
         WHERE company_id = %s
           AND command_id = ANY(%s)
        """,
        (company_id, command_ids),
    )
    for r in cur.fetchall():
        found.add(str(r[0]))

    cur.execute(
        """
        SELECT DISTINCT unnest(entity_refs)
          FROM events
         WHERE company_id = %s
           AND command_id = ANY(%s)
           AND event_type = 'group_membership_changed'
        """,
        (company_id, command_ids),
    )
    for r in cur.fetchall():
        found.add(str(r[0]))
    return tuple(sorted(found))


def fetch_live_entities_for_verification(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_ids: list[str],
) -> dict[str, tuple[int, str, str, dict[str, Any]]]:
    """Fetch live non-deleted ``(version, title, body_text, metadata)`` strictly for verify()."""
    if not entity_ids:
        return {}
    cur.execute(
        """
        SELECT entity_id, version, title, body_text, metadata_json
          FROM entity_versions
         WHERE company_id = %s
           AND entity_id = ANY(%s)
           AND superseded_seq IS NULL
           AND is_deleted = FALSE
        """,
        (company_id, entity_ids),
    )
    out: dict[str, tuple[int, str, str, dict[str, Any]]] = {}
    for r in cur.fetchall():
        out[str(r[0])] = (
            int(r[1]),
            str(r[2]),
            str(r[3]),
            dict(r[4]) if isinstance(r[4], dict) else {},
        )
    return out


def fetch_obligations_for_verification(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    obligation_ids: list[str],
) -> dict[str, tuple[str, int | None]]:
    """Fetch ``(state, witness_commit_seq)`` for target obligations strictly for verify()."""
    if not obligation_ids:
        return {}
    cur.execute(
        """
        SELECT obligation_id, state, witness_commit_seq
          FROM obligations
         WHERE company_id = %s
           AND obligation_id = ANY(%s)
        """,
        (company_id, obligation_ids),
    )
    return {str(r[0]): (str(r[1]), int(r[2]) if r[2] is not None else None) for r in cur.fetchall()}


def blob_object_exists(
    cur: psycopg.Cursor[Any],
    *,
    binary_sha256: str,
) -> bool:
    """Return True if a CAS ``blob_objects`` row exists for ``binary_sha256``."""
    cur.execute(
        "SELECT 1 FROM blob_objects WHERE binary_sha256 = %s LIMIT 1",
        (binary_sha256,),
    )
    return cur.fetchone() is not None


def fetch_child_entity_rows_at_slice(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    parent_entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    entity_types: Sequence[str] | None = None,
) -> list[tuple[Any, ...]]:
    """Fetch active non-deleted child entity rows under ``parent_entity_id`` at ``(S, T)``."""
    if entity_types is not None:
        type_list = sorted({str(t) for t in entity_types})
        if not type_list:
            return []
        cur.execute(
            """
            SELECT entity_id, version, entity_type, parent_entity_id, title, body_text,
                   metadata_json, acl_tokens, content_sha256, available_at, binary_sha256,
                   actor_id
              FROM entity_versions
             WHERE company_id = %s
               AND parent_entity_id = %s
               AND entity_type = ANY(%s)
               AND commit_seq <= %s
               AND available_at <= %s
               AND (
                   superseded_seq IS NULL
                   OR superseded_seq > %s
                   OR superseded_available_at > %s
               )
               AND is_deleted = FALSE
             ORDER BY entity_id ASC
            """,
            (
                company_id,
                parent_entity_id,
                type_list,
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
            ),
        )
        return list(cur.fetchall())

    cur.execute(
        """
        SELECT entity_id, version, entity_type, parent_entity_id, title, body_text,
               metadata_json, acl_tokens, content_sha256, available_at, binary_sha256,
               actor_id
          FROM entity_versions
         WHERE company_id = %s
           AND parent_entity_id = %s
           AND commit_seq <= %s
           AND available_at <= %s
           AND (
               superseded_seq IS NULL
               OR superseded_seq > %s
               OR superseded_available_at > %s
           )
           AND is_deleted = FALSE
         ORDER BY entity_id ASC
        """,
        (company_id, parent_entity_id, snapshot_seq, as_of, snapshot_seq, as_of),
    )
    return list(cur.fetchall())


def fetch_entity_audit_history(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    principal_tokens: Sequence[int] | None = None,
) -> tuple[
    list[tuple[int, int, datetime, str, str, dict[str, Any]]],
    list[tuple[str, int, datetime, int]],
    list[tuple[str, int, datetime, str, dict[str, Any]]],
]:
    """Fetch authoritative read-only audit rows for deriving an entity's operation ledger.

    When ``principal_tokens`` is supplied (role-scoped view), historical ``entity_versions`` rows
    are strictly filtered by ``acl_tokens && principal_tokens`` so unauthorized earlier private
    draft titles/metadata can NEVER leak to a principal who only gained access on a later version.
    When ``principal_tokens`` is ``None``, returns the full system/verifier audit trail.
    """
    if principal_tokens is not None:
        tok_list = sorted({int(t) for t in principal_tokens})
        if not tok_list:
            return [], [], []
        cur.execute(
            """
            SELECT version, commit_seq, occurred_at, actor_id, title, metadata_json
              FROM entity_versions
             WHERE company_id = %s
               AND entity_id = %s
               AND commit_seq <= %s
               AND available_at <= %s
               AND acl_tokens && %s::int4[]
             ORDER BY version ASC
            """,
            (company_id, entity_id, snapshot_seq, as_of, tok_list),
        )
    else:
        cur.execute(
            """
            SELECT version, commit_seq, occurred_at, actor_id, title, metadata_json
              FROM entity_versions
             WHERE company_id = %s
               AND entity_id = %s
               AND commit_seq <= %s
               AND available_at <= %s
             ORDER BY version ASC
            """,
            (company_id, entity_id, snapshot_seq, as_of),
        )
    version_rows: list[tuple[int, int, datetime, str, str, dict[str, Any]]] = [
        (
            int(r[0]),
            int(r[1]),
            r[2],
            str(r[3]),
            str(r[4]),
            dict(r[5]) if isinstance(r[5], dict) else {},
        )
        for r in cur.fetchall()
    ]

    if principal_tokens is not None:
        allowed_versions = [vr[0] for vr in version_rows]
        if not allowed_versions:
            return [], [], []
        cur.execute(
            """
            SELECT principal_id, version, at_sim_time, commit_seq
              FROM visibility_receipts
             WHERE company_id = %s
               AND entity_id = %s
               AND receipt_kind = 'shown'
               AND version = ANY(%s)
               AND commit_seq <= %s
               AND at_sim_time <= %s
             ORDER BY at_sim_time ASC, commit_seq ASC, principal_id ASC
            """,
            (company_id, entity_id, allowed_versions, snapshot_seq, as_of),
        )
    else:
        cur.execute(
            """
            SELECT principal_id, version, at_sim_time, commit_seq
              FROM visibility_receipts
             WHERE company_id = %s
               AND entity_id = %s
               AND receipt_kind = 'shown'
               AND commit_seq <= %s
               AND at_sim_time <= %s
             ORDER BY at_sim_time ASC, commit_seq ASC, principal_id ASC
            """,
            (company_id, entity_id, snapshot_seq, as_of),
        )
    shown_rows: list[tuple[str, int, datetime, int]] = [
        (str(r[0]), int(r[1]), r[2], int(r[3])) for r in cur.fetchall()
    ]

    cur.execute(
        """
        SELECT event_type, commit_seq, occurred_at, actor_id, payload_json
          FROM events
         WHERE company_id = %s
           AND %s = ANY(entity_refs)
           AND commit_seq <= %s
           AND occurred_at <= %s
         ORDER BY commit_seq ASC, event_ordinal ASC
        """,
        (company_id, entity_id, snapshot_seq, as_of),
    )
    event_rows: list[tuple[str, int, datetime, str, dict[str, Any]]] = [
        (
            str(r[0]),
            int(r[1]),
            r[2],
            str(r[3]),
            dict(r[4]) if isinstance(r[4], dict) else {},
        )
        for r in cur.fetchall()
    ]
    return version_rows, shown_rows, event_rows
