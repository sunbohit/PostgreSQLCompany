"""Pure read-only bitemporal + ACL + Overlay exploration queries for TC-28.

Whitelisted in ``_STORE_READONLY_MODULES`` (strictly ``SELECT`` statements, zero writes,
obeys ``R12-STORE-BOTTOM-LAYER``). Backs the three structured exploration tools:
- ``list_records(entity_type?, status?, parent_entity_id?, limit?, offset?)``
- ``list_obligations(state?, limit?)``
- ``lookup_directory(group_id?, role_query?, include_inactive?)``

All three enforce strict Slice-then-Authorize (never falling back to prior versions on
revocation, hiding future ``commit_seq`` / ``available_at``, honoring Overlay tombstones
and branch membership revocations/additions).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.store import _overlay_reads, readonly


def resolve_principal_tokens_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    branch: BranchScope | None,
) -> tuple[tuple[int, ...], bool, BranchScope | None, int]:
    """Return ``(tokens, use_live_fast_path, iso_branch, eff_base_seq)``."""
    iso = _overlay_reads.validate_branch_for_company(branch, company_id)
    frontier = readonly.fetch_company_frontier_state(cur, company_id=company_id, as_of=as_of)
    if frontier is None:
        return (), False, iso, snapshot_seq
    current_commit_seq, has_future_transition = frontier
    eff_base_seq = min(snapshot_seq, iso.base_snapshot_seq) if iso is not None else snapshot_seq
    base_is_live = eff_base_seq >= current_commit_seq and not has_future_transition

    if iso is not None:
        tokens = _overlay_reads.resolve_branch_principal_tokens(
            cur,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            branch=iso,
            base_is_live_frontier=base_is_live,
        )
        return tokens, False, iso, eff_base_seq

    if base_is_live:
        tokens = readonly.fetch_live_principal_tokens(
            cur, company_id=company_id, principal_id=principal_id
        )
        return tokens, True, None, eff_base_seq

    tokens = readonly.fetch_historical_principal_tokens(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
    )
    return tokens, False, None, eff_base_seq


def _row_to_record_summary(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "entity_id": str(row[0]),
        "version": int(row[1]),
        "entity_type": str(row[2]),
        "parent_entity_id": str(row[3]) if row[3] is not None else None,
        "commit_seq": int(row[4]),
        "occurred_at": row[5].isoformat() if hasattr(row[5], "isoformat") else str(row[5]),
        "available_at": row[6].isoformat() if hasattr(row[6], "isoformat") else str(row[6]),
        "actor_id": str(row[7]),
        "title": str(row[8]),
        "status": str(row[9]) if row[9] is not None else None,
        "has_binary": bool(row[10]),
    }


def list_visible_records_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    entity_type: str | None = None,
    status: str | None = None,
    parent_entity_id: str | None = None,
    limit: int = 25,
    offset: int = 0,
    branch: BranchScope | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Return directory summaries of ACL-authorized entities at ``(S, T)`` plus ``has_more``."""
    tokens, use_live, iso, eff_base_seq = resolve_principal_tokens_merged(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        branch=branch,
    )
    if not tokens or limit <= 0:
        return [], False

    tok_list = list(tokens)
    fetch_limit = limit + 1

    if iso is not None:
        slot_id = iso.slot_id
        bid = iso.branch_id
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
                       bev.commit_seq, bev.occurred_at, bev.available_at, bev.actor_id,
                       bev.title, bev.metadata_json->>'status' AS status_val,
                       (bev.binary_sha256 IS NOT NULL) AS has_binary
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
                   AND (%s::text IS NULL OR bev.entity_type = %s)
                   AND (
                       %s::text IS NULL
                       OR LOWER(COALESCE(bev.metadata_json->>'status', '')) = LOWER(%s)
                   )
                   AND (%s::text IS NULL OR bev.parent_entity_id = %s)
                UNION ALL
                SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                       ev.commit_seq, ev.occurred_at, ev.available_at, ev.actor_id,
                       ev.title, ev.metadata_json->>'status' AS status_val,
                       (ev.binary_sha256 IS NOT NULL) AS has_binary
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
                   AND (%s::text IS NULL OR ev.entity_type = %s)
                   AND (
                       %s::text IS NULL
                       OR LOWER(COALESCE(ev.metadata_json->>'status', '')) = LOWER(%s)
                   )
                   AND (%s::text IS NULL OR ev.parent_entity_id = %s)
                   AND NOT EXISTS (
                       SELECT 1 FROM branch_overridden bo WHERE bo.entity_id = ev.entity_id
                   )
            )
            SELECT entity_id, version, entity_type, parent_entity_id,
                   commit_seq, occurred_at, available_at, actor_id,
                   title, status_val, has_binary
              FROM merged
             ORDER BY available_at DESC, commit_seq DESC, entity_id ASC
             LIMIT %s OFFSET %s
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
                entity_type,
                entity_type,
                status,
                status,
                parent_entity_id,
                parent_entity_id,
                company_id,
                eff_base_seq,
                as_of,
                eff_base_seq,
                as_of,
                tok_list,
                entity_type,
                entity_type,
                status,
                status,
                parent_entity_id,
                parent_entity_id,
                fetch_limit,
                offset,
            ),
        )
    elif use_live:
        cur.execute(
            """
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                   ev.commit_seq, ev.occurred_at, ev.available_at, ev.actor_id,
                   ev.title, ev.metadata_json->>'status', (ev.binary_sha256 IS NOT NULL)
              FROM entity_versions ev
             WHERE ev.company_id = %s
               AND ev.superseded_seq IS NULL
               AND ev.is_deleted = FALSE
               AND ev.available_at <= %s
               AND ev.acl_tokens && %s::int4[]
               AND (%s::text IS NULL OR ev.entity_type = %s)
               AND (
                   %s::text IS NULL
                   OR LOWER(COALESCE(ev.metadata_json->>'status', '')) = LOWER(%s)
               )
               AND (%s::text IS NULL OR ev.parent_entity_id = %s)
             ORDER BY ev.available_at DESC, ev.commit_seq DESC, ev.entity_id ASC
             LIMIT %s OFFSET %s
            """,
            (
                company_id,
                as_of,
                tok_list,
                entity_type,
                entity_type,
                status,
                status,
                parent_entity_id,
                parent_entity_id,
                fetch_limit,
                offset,
            ),
        )
    else:
        cur.execute(
            """
            SELECT ev.entity_id, ev.version, ev.entity_type, ev.parent_entity_id,
                   ev.commit_seq, ev.occurred_at, ev.available_at, ev.actor_id,
                   ev.title, ev.metadata_json->>'status', (ev.binary_sha256 IS NOT NULL)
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
               AND (%s::text IS NULL OR ev.entity_type = %s)
               AND (
                   %s::text IS NULL
                   OR LOWER(COALESCE(ev.metadata_json->>'status', '')) = LOWER(%s)
               )
               AND (%s::text IS NULL OR ev.parent_entity_id = %s)
             ORDER BY ev.available_at DESC, ev.commit_seq DESC, ev.entity_id ASC
             LIMIT %s OFFSET %s
            """,
            (
                company_id,
                snapshot_seq,
                as_of,
                snapshot_seq,
                as_of,
                tok_list,
                entity_type,
                entity_type,
                status,
                status,
                parent_entity_id,
                parent_entity_id,
                fetch_limit,
                offset,
            ),
        )

    rows = list(cur.fetchall())
    has_more = len(rows) > limit
    return [_row_to_record_summary(tuple(r)) for r in rows[:limit]], has_more


def _format_obligation_item(row: tuple[Any, ...]) -> dict[str, Any]:
    raw_kind = str(row[4])
    due_val = row[6]
    return {
        "obligation_id": str(row[0]),
        "owner_id": str(row[1]),
        "requester_id": str(row[2]),
        "source_entity_id": str(row[3]),
        "obligation_kind": "routine" if raw_kind == "routine" else "outcome",
        "raw_obligation_kind": raw_kind,
        "state": str(row[5]),
        "due_at": due_val.isoformat() if hasattr(due_val, "isoformat") else None,
        "required_artifact": str(row[7]) if row[7] is not None else None,
        "witness_commit_seq": int(row[8]) if row[8] is not None else None,
    }


def list_actor_obligations_merged(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    state: str | None = None,
    limit: int = 25,
    branch: BranchScope | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Return bitemporal + branch-merged obligations for ``principal_id`` plus ``has_more``."""
    tokens, _use_live, iso, eff_base_seq = resolve_principal_tokens_merged(
        cur,
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        branch=branch,
    )
    if not tokens or limit <= 0:
        return [], False

    base_rows = readonly.fetch_actor_obligations_at_slice(
        cur,
        company_id=company_id,
        actor_id=principal_id,
        snapshot_seq=eff_base_seq,
        as_of=as_of,
        active_only=False,
    )

    merged_rows: list[tuple[Any, ...]]
    if iso is None:
        merged_rows = base_rows
    else:
        slot_id = iso.slot_id
        bid = iso.branch_id
        cur.execute(
            """
            SELECT obligation_id
              FROM branch_obligations
             WHERE slot_id = %s
               AND branch_id = %s
               AND company_id = %s
               AND updated_commit_seq <= %s
            """,
            (slot_id, bid, company_id, snapshot_seq),
        )
        overridden_ids = {str(r[0]) for r in cur.fetchall()}

        cur.execute(
            """
            SELECT bo.obligation_id, bo.owner_id, bo.requester_id, bo.source_entity_id,
                   bo.obligation_kind, bo.state, bo.due_at, bo.required_artifact,
                   bo.witness_commit_seq, bo.cadence_json
              FROM branch_obligations bo
             WHERE bo.slot_id = %s
               AND bo.branch_id = %s
               AND bo.company_id = %s
               AND bo.updated_commit_seq <= %s
               AND (bo.owner_id = %s OR bo.requester_id = %s)
               AND (
                   NOT EXISTS (
                       SELECT 1 FROM branch_entity_versions bev
                        WHERE bev.slot_id = bo.slot_id
                          AND bev.branch_id = bo.branch_id
                          AND bev.company_id = bo.company_id
                          AND bev.entity_id = bo.source_entity_id
                   )
                   AND NOT EXISTS (
                       SELECT 1 FROM entity_versions ev
                        WHERE ev.company_id = bo.company_id
                          AND ev.entity_id = bo.source_entity_id
                   )
                   OR EXISTS (
                       SELECT 1 FROM branch_entity_versions bev
                        WHERE bev.slot_id = bo.slot_id
                          AND bev.branch_id = bo.branch_id
                          AND bev.company_id = bo.company_id
                          AND bev.entity_id = bo.source_entity_id
                          AND bev.commit_seq <= %s
                          AND bev.available_at <= %s
                   )
                   OR EXISTS (
                       SELECT 1 FROM entity_versions ev
                        WHERE ev.company_id = bo.company_id
                          AND ev.entity_id = bo.source_entity_id
                          AND ev.commit_seq <= %s
                          AND ev.available_at <= %s
                   )
               )
            """,
            (
                slot_id,
                bid,
                company_id,
                snapshot_seq,
                principal_id,
                principal_id,
                snapshot_seq,
                as_of,
                eff_base_seq,
                as_of,
            ),
        )
        branch_rows: list[tuple[Any, ...]] = []
        for brow in cur.fetchall():
            raw_state = str(brow[5])
            raw_witness = int(brow[8]) if brow[8] is not None else None
            if raw_witness is not None and raw_witness > snapshot_seq:
                eff_state = "open" if raw_state in ("done", "cancelled", "missed") else raw_state
                eff_witness: int | None = None
            else:
                eff_state = raw_state
                eff_witness = raw_witness
            branch_rows.append(
                (
                    str(brow[0]),
                    str(brow[1]),
                    str(brow[2]),
                    str(brow[3]),
                    str(brow[4]),
                    eff_state,
                    brow[6],
                    str(brow[7]) if brow[7] is not None else None,
                    eff_witness,
                    dict(brow[9]) if isinstance(brow[9], dict) else None,
                )
            )
        merged_rows = [r for r in base_rows if str(r[0]) not in overridden_ids] + branch_rows
        merged_rows.sort(key=lambda r: (r[6] is None, r[6] or datetime.max, str(r[0])))

    eff_state_filter = "active" if state is None else state.strip().lower()
    filtered: list[dict[str, Any]] = []
    for row in merged_rows:
        st = str(row[5])
        if eff_state_filter == "active":
            if st not in ("open", "waiting"):
                continue
        elif eff_state_filter != "all" and st != eff_state_filter:
            continue
        filtered.append(_format_obligation_item(row))

    has_more = len(filtered) > limit
    return filtered[:limit], has_more


__all__ = [
    "list_actor_obligations_merged",
    "list_visible_records_merged",
    "resolve_principal_tokens_merged",
]
