"""Pure read-only merged tool-compile & retrieval-delta queries for UNLOGGED Overlay (TC-P1).

Whitelisted in ``_STORE_READONLY_MODULES`` (strictly ``SELECT`` queries, zero writes).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.store import readonly, tool_queries
from pgcompany.store._overlay_reads import _branch_key, validate_branch_for_company

# ---- Tool-compile merged read helpers ----


def fetch_entity_version_row_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    version: int,
    branch: BranchScope | None = None,
) -> tuple[Any, ...] | None:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return tool_queries.fetch_entity_version_row(
            cur, company_id=company_id, entity_id=entity_id, version=version
        )
    slot_id, bid, base_seq = _branch_key(iso)
    cur.execute(
        """
        SELECT entity_id, version, entity_type, parent_entity_id, title, body_text,
               metadata_json, acl_tokens, content_sha256, available_at, binary_sha256, actor_id
          FROM (
              SELECT 0 AS prio,
                     entity_id, version, entity_type, parent_entity_id, title, body_text,
                     metadata_json, acl_tokens, content_sha256, available_at, binary_sha256,
                     actor_id
                FROM branch_entity_versions
               WHERE slot_id = %s AND branch_id = %s AND company_id = %s
                 AND entity_id = %s AND version = %s AND is_deleted = FALSE
              UNION ALL
              SELECT 1 AS prio,
                     entity_id, version, entity_type, parent_entity_id, title, body_text,
                     metadata_json, acl_tokens, content_sha256, available_at, binary_sha256,
                     actor_id
                FROM entity_versions
               WHERE company_id = %s AND entity_id = %s AND version = %s
                 AND commit_seq <= %s AND is_deleted = FALSE
          ) merged
         ORDER BY prio ASC
         LIMIT 1
        """,
        (slot_id, bid, company_id, entity_id, version, company_id, entity_id, version, base_seq),
    )
    row = cur.fetchone()
    return tuple(row) if row is not None else None


def entity_exists_any_version_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    branch: BranchScope | None = None,
) -> bool:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return tool_queries.entity_exists_any_version(
            cur, company_id=company_id, entity_id=entity_id
        )
    slot_id, bid, base_seq = _branch_key(iso)
    cur.execute(
        """
        SELECT (
            EXISTS (
                SELECT 1 FROM branch_entity_versions
                 WHERE slot_id = %s AND branch_id = %s
                   AND company_id = %s AND entity_id = %s
                 LIMIT 1
            )
            OR EXISTS (
                SELECT 1 FROM entity_versions
                 WHERE company_id = %s AND entity_id = %s AND commit_seq <= %s
                 LIMIT 1
            )
        )
        """,
        (slot_id, bid, company_id, entity_id, company_id, entity_id, base_seq),
    )
    row = cur.fetchone()
    return bool(row[0]) if row is not None else False


def has_case_insensitive_path_conflict_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    normalized_path: str,
    exclude_entity_id: str | None = None,
    parent_entity_id: str | None = None,
    branch: BranchScope | None = None,
) -> bool:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return tool_queries.has_case_insensitive_path_conflict(
            cur,
            company_id=company_id,
            normalized_path=normalized_path,
            exclude_entity_id=exclude_entity_id,
            parent_entity_id=parent_entity_id,
        )
    slot_id, bid, base_seq = _branch_key(iso)
    cur.execute(
        """
        SELECT 1
          FROM branch_entity_versions
         WHERE slot_id = %s AND branch_id = %s AND company_id = %s
           AND superseded_seq IS NULL AND is_deleted = FALSE
           AND (metadata_json ? 'path')
           AND COALESCE(parent_entity_id, '') = COALESCE(%s::text, '')
           AND lower(metadata_json->>'path') = lower(%s)
           AND (%s::text IS NULL OR entity_id <> %s)
         LIMIT 1
        """,
        (
            slot_id,
            bid,
            company_id,
            parent_entity_id,
            normalized_path,
            exclude_entity_id,
            exclude_entity_id,
        ),
    )
    if cur.fetchone() is not None:
        return True
    cur.execute(
        """
        SELECT 1
          FROM entity_versions ev
         WHERE ev.company_id = %s
           AND ev.commit_seq <= %s
           AND (ev.superseded_seq IS NULL OR ev.superseded_seq > %s)
           AND ev.is_deleted = FALSE
           AND (ev.metadata_json ? 'path')
           AND COALESCE(ev.parent_entity_id, '') = COALESCE(%s::text, '')
           AND lower(ev.metadata_json->>'path') = lower(%s)
           AND (%s::text IS NULL OR ev.entity_id <> %s)
           AND NOT EXISTS (
               SELECT 1 FROM branch_entity_versions bev
                WHERE bev.slot_id = %s AND bev.branch_id = %s
                  AND bev.company_id = ev.company_id AND bev.entity_id = ev.entity_id
           )
         LIMIT 1
        """,
        (
            company_id,
            base_seq,
            base_seq,
            parent_entity_id,
            normalized_path,
            exclude_entity_id,
            exclude_entity_id,
            slot_id,
            bid,
        ),
    )
    return cur.fetchone() is not None


def fetch_obligation_row_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    obligation_id: str,
    branch: BranchScope | None = None,
) -> tuple[Any, ...] | None:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return tool_queries.fetch_obligation_row(
            cur, company_id=company_id, obligation_id=obligation_id
        )
    slot_id, bid, base_seq = _branch_key(iso)
    cur.execute(
        """
        SELECT obligation_id, owner_id, requester_id, source_entity_id,
               obligation_kind, state, due_at, required_artifact,
               witness_commit_seq, cadence_json
          FROM branch_obligations
         WHERE slot_id = %s AND branch_id = %s AND company_id = %s AND obligation_id = %s
        """,
        (slot_id, bid, company_id, obligation_id),
    )
    brow = cur.fetchone()
    if brow is not None:
        return tuple(brow)
    row = tool_queries.fetch_obligation_row(cur, company_id=company_id, obligation_id=obligation_id)
    if row is None:
        return None
    # Apply base_snapshot_seq rollback if base obligation was closed after base_seq
    raw_witness = int(row[8]) if row[8] is not None else None
    if raw_witness is not None and raw_witness > base_seq:
        raw_state = str(row[5])
        eff_state = "open" if raw_state in ("done", "cancelled", "missed") else raw_state
        return (*row[:5], eff_state, row[6], row[7], None, row[9])
    return row


def fetch_command_receipt_row_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    command_id: str,
    branch: BranchScope | None = None,
) -> tuple[Any, ...] | None:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return tool_queries.fetch_command_receipt_row(
            cur, company_id=company_id, command_id=command_id
        )
    slot_id, bid, base_seq = _branch_key(iso)
    cur.execute(
        """
        SELECT status, commit_seq, error_code, result_json
          FROM (
              SELECT 0 AS prio, status, commit_seq, error_code, result_json
                FROM branch_command_receipts
               WHERE slot_id = %s AND branch_id = %s AND company_id = %s AND command_id = %s
              UNION ALL
              SELECT 1 AS prio, status, commit_seq, error_code, result_json
                FROM command_receipts
               WHERE company_id = %s AND command_id = %s
                 AND (commit_seq IS NULL OR commit_seq <= %s)
          ) merged
         ORDER BY prio ASC
         LIMIT 1
        """,
        (slot_id, bid, company_id, command_id, company_id, command_id, base_seq),
    )
    row = cur.fetchone()
    return tuple(row) if row is not None else None


def fetch_child_entity_rows_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    parent_entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    entity_types: Sequence[str] | None = None,
    branch: BranchScope | None = None,
) -> list[tuple[Any, ...]]:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return tool_queries.fetch_child_entity_rows_at_slice(
            cur,
            company_id=company_id,
            parent_entity_id=parent_entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            entity_types=entity_types,
        )
    slot_id, bid, base_seq = _branch_key(iso)
    eff_base_seq = min(snapshot_seq, base_seq)
    type_list = sorted({str(t) for t in entity_types}) if entity_types is not None else None
    if type_list is not None and not type_list:
        return []
    cur.execute(
        """
        WITH branch_overridden AS (
            SELECT DISTINCT bev.entity_id
              FROM branch_entity_versions bev
             WHERE bev.slot_id = %s AND bev.branch_id = %s AND bev.company_id = %s
               AND bev.commit_seq <= %s AND bev.available_at <= %s
        ),
        merged AS (
            SELECT bev.entity_id, bev.version, bev.entity_type, bev.parent_entity_id,
                   bev.title, bev.body_text, bev.metadata_json, bev.acl_tokens,
                   bev.content_sha256, bev.available_at, bev.binary_sha256, bev.actor_id
              FROM branch_entity_versions bev
             WHERE bev.slot_id = %s AND bev.branch_id = %s AND bev.company_id = %s
               AND bev.parent_entity_id = %s
               AND (%s::text[] IS NULL OR bev.entity_type = ANY(%s::text[]))
               AND bev.commit_seq <= %s AND bev.available_at <= %s
               AND (
                   bev.superseded_seq IS NULL
                   OR bev.superseded_seq > %s
                   OR bev.superseded_available_at > %s
               )
               AND bev.is_deleted = FALSE
            UNION ALL
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                   ev.title, ev.body_text, ev.metadata_json, ev.acl_tokens,
                   ev.content_sha256, ev.available_at, ev.binary_sha256, ev.actor_id
              FROM entity_versions ev
             WHERE ev.company_id = %s
               AND ev.parent_entity_id = %s
               AND (%s::text[] IS NULL OR ev.entity_type = ANY(%s::text[]))
               AND ev.commit_seq <= %s AND ev.available_at <= %s
               AND (
                   ev.superseded_seq IS NULL
                   OR ev.superseded_seq > %s
                   OR ev.superseded_available_at > %s
               )
               AND ev.is_deleted = FALSE
               AND NOT EXISTS (
                   SELECT 1 FROM branch_overridden bo WHERE bo.entity_id = ev.entity_id
               )
        )
        SELECT * FROM merged ORDER BY entity_id ASC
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
            parent_entity_id,
            type_list,
            type_list,
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
            parent_entity_id,
            type_list,
            type_list,
            eff_base_seq,
            as_of,
            eff_base_seq,
            as_of,
        ),
    )
    return list(cur.fetchall())


# ---- Hybrid retrieval branch delta helpers ----


def fetch_branch_retrieval_delta(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_tokens: Sequence[int],
    snapshot_seq: int,
    as_of: datetime,
    entity_types: Sequence[str] | None,
    parent_entity_id: str | None,
    owner_actor_id: str | None,
    after: datetime | None,
    before: datetime | None,
    query_vec_lit: str | None,
    branch: BranchScope,
) -> tuple[frozenset[str], list[tuple[Any, ...]]]:
    """Return ``(overridden_entity_ids, authorized_branch_chunk_rows_with_optional_cosine)``.

    ``overridden_entity_ids`` includes EVERY entity written in ``branch_entity_versions`` at
    ``(commit_seq <= snapshot_seq AND available_at <= as_of)`` — including ``is_deleted=TRUE``
    tombstones and ACL-downgraded revisions — so base ``search_chunks`` for those entities are
    100% suppressed before merging active ``branch_search_chunks``.
    """
    slot_id, bid, _base_seq = _branch_key(branch)
    cur.execute(
        """
        SELECT DISTINCT entity_id
          FROM branch_entity_versions
         WHERE slot_id = %s
           AND branch_id = %s
           AND company_id = %s
           AND commit_seq <= %s
           AND available_at <= %s
        """,
        (slot_id, bid, company_id, snapshot_seq, as_of),
    )
    overridden = frozenset(str(r[0]) for r in cur.fetchall())
    if not overridden or not principal_tokens:
        return overridden, []

    type_list = list(entity_types) if entity_types else None
    common_params: tuple[Any, ...] = (
        slot_id,
        bid,
        company_id,
        snapshot_seq,
        as_of,
        snapshot_seq,
        as_of,
        list(principal_tokens),
        type_list,
        type_list,
        parent_entity_id,
        parent_entity_id,
        owner_actor_id,
        owner_actor_id,
        after,
        after,
        before,
        before,
    )
    if query_vec_lit is not None:
        cur.execute(
            """
            SELECT bsc.chunk_id, bsc.entity_id, bsc.version, bsc.entity_type,
                   bsc.parent_entity_id, bsc.parent_title, bsc.owner_actor_id,
                   bsc.commit_seq, bsc.available_at, bsc.char_start, bsc.char_end,
                   bsc.title_text, bsc.chunk_text,
                   CASE WHEN bsc.embedding IS NOT NULL
                        THEN 1.0 - (bsc.embedding <=> %s::halfvec(384))
                        ELSE NULL
                   END
              FROM branch_search_chunks bsc
             WHERE bsc.slot_id = %s
               AND bsc.branch_id = %s
               AND bsc.company_id = %s
               AND bsc.commit_seq <= %s
               AND bsc.available_at <= %s
               AND (
                   bsc.superseded_seq IS NULL
                   OR bsc.superseded_seq > %s
                   OR bsc.superseded_available_at > %s
               )
               AND bsc.is_deleted = FALSE
               AND bsc.acl_tokens && %s::int4[]
               AND (%s::text[] IS NULL OR bsc.entity_type = ANY(%s::text[]))
               AND (%s::text IS NULL OR bsc.parent_entity_id = %s)
               AND (%s::text IS NULL OR bsc.owner_actor_id = %s)
               AND (%s::timestamptz IS NULL OR bsc.available_at >= %s)
               AND (%s::timestamptz IS NULL OR bsc.available_at <= %s)
             ORDER BY bsc.chunk_id ASC
            """,
            (query_vec_lit, *common_params),
        )
    else:
        cur.execute(
            """
            SELECT bsc.chunk_id, bsc.entity_id, bsc.version, bsc.entity_type,
                   bsc.parent_entity_id, bsc.parent_title, bsc.owner_actor_id,
                   bsc.commit_seq, bsc.available_at, bsc.char_start, bsc.char_end,
                   bsc.title_text, bsc.chunk_text, NULL::float8
              FROM branch_search_chunks bsc
             WHERE bsc.slot_id = %s
               AND bsc.branch_id = %s
               AND bsc.company_id = %s
               AND bsc.commit_seq <= %s
               AND bsc.available_at <= %s
               AND (
                   bsc.superseded_seq IS NULL
                   OR bsc.superseded_seq > %s
                   OR bsc.superseded_available_at > %s
               )
               AND bsc.is_deleted = FALSE
               AND bsc.acl_tokens && %s::int4[]
               AND (%s::text[] IS NULL OR bsc.entity_type = ANY(%s::text[]))
               AND (%s::text IS NULL OR bsc.parent_entity_id = %s)
               AND (%s::text IS NULL OR bsc.owner_actor_id = %s)
               AND (%s::timestamptz IS NULL OR bsc.available_at >= %s)
               AND (%s::timestamptz IS NULL OR bsc.available_at <= %s)
             ORDER BY bsc.chunk_id ASC
            """,
            common_params,
        )
    return overridden, list(cur.fetchall())


def fetch_visible_actor_memories_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    snapshot_seq: int,
    as_of: datetime,
    memory_kinds: Sequence[str] | None = None,
    branch: BranchScope | None = None,
) -> list[tuple[Any, ...]]:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return readonly.fetch_visible_actor_memories(
            cur,
            company_id=company_id,
            actor_id=actor_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            memory_kinds=memory_kinds,
        )
    slot_id, bid, base_seq = _branch_key(iso)
    eff_base_seq = min(snapshot_seq, base_seq)
    kinds = sorted({str(k) for k in memory_kinds}) if memory_kinds is not None else None
    if kinds is not None and not kinds:
        return []
    cur.execute(
        """
        WITH merged_mem AS (
            SELECT bm.memory_id, bm.memory_kind, bm.content_text, bm.confidence,
                   bm.observed_seq, bm.observed_at, bm.source_entity_refs, bm.metadata_json,
                   bm.invalidated_at_seq, bm.invalidated_at_time
              FROM branch_actor_memories bm
             WHERE bm.slot_id = %s AND bm.branch_id = %s AND bm.company_id = %s
               AND bm.actor_id = %s
               AND bm.observed_seq <= %s AND bm.observed_at <= %s
            UNION ALL
            SELECT am.memory_id, am.memory_kind, am.content_text, am.confidence,
                   am.observed_seq, am.observed_at, am.source_entity_refs, am.metadata_json,
                   am.invalidated_at_seq, am.invalidated_at_time
              FROM actor_memories am
             WHERE am.company_id = %s AND am.actor_id = %s
               AND am.observed_seq <= %s AND am.observed_at <= %s
               AND NOT EXISTS (
                   SELECT 1 FROM branch_actor_memories bm
                    WHERE bm.slot_id = %s AND bm.branch_id = %s
                      AND bm.company_id = am.company_id
                      AND bm.actor_id = am.actor_id
                      AND bm.memory_id = am.memory_id
               )
        )
        SELECT memory_id, memory_kind, content_text, confidence,
               observed_seq, observed_at, source_entity_refs, metadata_json
          FROM merged_mem
         WHERE (%s::text[] IS NULL OR memory_kind = ANY(%s::text[]))
           AND (
               invalidated_at_seq IS NULL
               OR invalidated_at_seq > %s
               OR (invalidated_at_time IS NOT NULL AND invalidated_at_time > %s)
           )
         ORDER BY observed_at ASC, observed_seq ASC, memory_id ASC
        """,
        (
            slot_id,
            bid,
            company_id,
            actor_id,
            snapshot_seq,
            as_of,
            company_id,
            actor_id,
            eff_base_seq,
            as_of,
            slot_id,
            bid,
            kinds,
            kinds,
            snapshot_seq,
            as_of,
        ),
    )
    return list(cur.fetchall())


def fetch_actor_obligations_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    snapshot_seq: int,
    as_of: datetime,
    active_only: bool = True,
    branch: BranchScope | None = None,
) -> list[tuple[Any, ...]]:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return readonly.fetch_actor_obligations_at_slice(
            cur,
            company_id=company_id,
            actor_id=actor_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            active_only=active_only,
        )
    slot_id, bid, base_seq = _branch_key(iso)
    eff_base_seq = min(snapshot_seq, base_seq)

    base_rows = readonly.fetch_actor_obligations_at_slice(
        cur,
        company_id=company_id,
        actor_id=actor_id,
        snapshot_seq=eff_base_seq,
        as_of=as_of,
        active_only=False,
    )
    merged: dict[str, tuple[Any, ...]] = {str(r[0]): r for r in base_rows}
    base_ob_ids = list(merged.keys())

    cur.execute(
        """
        SELECT obligation_id, owner_id, requester_id, source_entity_id,
               obligation_kind, state, due_at, required_artifact,
               witness_commit_seq, cadence_json
          FROM branch_obligations
         WHERE slot_id = %s
           AND branch_id = %s
           AND company_id = %s
           AND updated_commit_seq <= %s
           AND (
               owner_id = %s
               OR requester_id = %s
               OR obligation_id = ANY(%s::text[])
           )
        """,
        (slot_id, bid, company_id, snapshot_seq, actor_id, actor_id, base_ob_ids),
    )
    for r in cur.fetchall():
        raw_state = str(r[5])
        raw_witness = int(r[8]) if r[8] is not None else None
        if raw_witness is not None and raw_witness > snapshot_seq:
            eff_state = "open" if raw_state in ("done", "cancelled", "missed") else raw_state
            eff_witness: int | None = None
        else:
            eff_state = raw_state
            eff_witness = raw_witness
        merged[str(r[0])] = (
            str(r[0]),
            str(r[1]),
            str(r[2]),
            str(r[3]),
            str(r[4]),
            eff_state,
            r[6],
            str(r[7]) if r[7] is not None else None,
            eff_witness,
            dict(r[9]) if isinstance(r[9], dict) else None,
        )

    out = [
        row
        for row in merged.values()
        if (row[1] == actor_id or row[2] == actor_id)
        and (not active_only or row[5] in ("open", "waiting"))
    ]
    out.sort(key=lambda r: (r[6] is None, r[6] or as_of, r[0]))
    return out


def fetch_pinned_entity_versions_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    version_pairs: Sequence[tuple[str, int]],
    snapshot_seq: int,
    as_of: datetime,
    branch: BranchScope | None = None,
) -> dict[tuple[str, int], tuple[str, int, str, str, str | None]]:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return readonly.fetch_pinned_entity_versions(
            cur,
            company_id=company_id,
            version_pairs=version_pairs,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
        )
    unique_pairs = sorted(set(version_pairs))
    if not unique_pairs:
        return {}
    slot_id, bid, base_seq = _branch_key(iso)
    eff_base_seq = min(snapshot_seq, base_seq)
    out = readonly.fetch_pinned_entity_versions(
        cur,
        company_id=company_id,
        version_pairs=unique_pairs,
        snapshot_seq=eff_base_seq,
        as_of=as_of,
    )
    eids = [p[0] for p in unique_pairs]
    vers = [p[1] for p in unique_pairs]
    cur.execute(
        """
        WITH requested AS (
            SELECT eid, ver FROM unnest(%s::text[], %s::int4[]) AS t(eid, ver)
        )
        SELECT bev.entity_id, bev.version, bev.entity_type, bev.title, bev.binary_sha256
          FROM branch_entity_versions bev
          JOIN requested req ON req.eid = bev.entity_id AND req.ver = bev.version
         WHERE bev.slot_id = %s AND bev.branch_id = %s AND bev.company_id = %s
           AND bev.commit_seq <= %s AND bev.available_at <= %s AND bev.is_deleted = FALSE
        """,
        (eids, vers, slot_id, bid, company_id, snapshot_seq, as_of),
    )
    for r in cur.fetchall():
        out[(str(r[0]), int(r[1]))] = (
            str(r[0]),
            int(r[1]),
            str(r[2]),
            str(r[3]),
            str(r[4]) if r[4] is not None else None,
        )
    return out


def fetch_attachment_edges_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    src_entity_ids: Sequence[str],
    snapshot_seq: int,
    as_of: datetime,
    branch: BranchScope | None = None,
) -> dict[str, list[tuple[str, int | None]]]:
    iso = validate_branch_for_company(branch, company_id)
    if iso is None:
        return readonly.fetch_attachment_edges_at_slice(
            cur,
            company_id=company_id,
            src_entity_ids=src_entity_ids,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
        )
    if not src_entity_ids:
        return {}
    slot_id, bid, base_seq = _branch_key(iso)
    eff_base_seq = min(snapshot_seq, base_seq)
    cur.execute(
        """
        WITH merged_edges AS (
            SELECT be.src_entity_id, be.dst_entity_id, be.is_active, be.metadata_json
              FROM branch_entity_edges be
             WHERE be.slot_id = %s AND be.branch_id = %s AND be.company_id = %s
               AND be.src_entity_id = ANY(%s) AND be.edge_kind = 'attaches'
               AND be.commit_seq <= %s AND be.available_at <= %s
               AND (
                   be.superseded_seq IS NULL
                   OR be.superseded_seq > %s
                   OR be.superseded_available_at > %s
               )
            UNION ALL
            SELECT ee.src_entity_id, ee.dst_entity_id, ee.is_active, ee.metadata_json
              FROM entity_edges ee
             WHERE ee.company_id = %s
               AND ee.src_entity_id = ANY(%s) AND ee.edge_kind = 'attaches'
               AND ee.commit_seq <= %s AND ee.available_at <= %s
               AND (
                   ee.superseded_seq IS NULL
                   OR ee.superseded_seq > %s
                   OR ee.superseded_available_at > %s
               )
               AND NOT EXISTS (
                   SELECT 1 FROM branch_entity_edges be
                    WHERE be.slot_id = %s AND be.branch_id = %s
                      AND be.company_id = ee.company_id
                      AND be.src_entity_id = ee.src_entity_id
                      AND be.edge_kind = 'attaches'
                      AND be.dst_entity_id = ee.dst_entity_id
                      AND be.commit_seq <= %s AND be.available_at <= %s
               )
        )
        SELECT src_entity_id,
               dst_entity_id,
               CASE
                   WHEN (metadata_json ? 'pinned_version')
                    AND (metadata_json->>'pinned_version') ~ '^[1-9][0-9]*$'
                   THEN (metadata_json->>'pinned_version')::int
                   ELSE NULL
               END
          FROM merged_edges
         WHERE is_active = TRUE
         ORDER BY src_entity_id ASC, dst_entity_id ASC
        """,
        (
            slot_id,
            bid,
            company_id,
            sorted(set(src_entity_ids)),
            snapshot_seq,
            as_of,
            snapshot_seq,
            as_of,
            company_id,
            sorted(set(src_entity_ids)),
            eff_base_seq,
            as_of,
            eff_base_seq,
            as_of,
            slot_id,
            bid,
            snapshot_seq,
            as_of,
        ),
    )
    mapping: dict[str, list[tuple[str, int | None]]] = {}
    for src, dst, pv in cur.fetchall():
        mapping.setdefault(str(src), []).append((str(dst), int(pv) if pv is not None else None))
    return mapping
