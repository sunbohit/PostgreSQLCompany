"""Transactional write helpers for pooled ``UNLOGGED`` Overlay branch tables (TC-P1).

Deliberately excluded from ``_STORE_READONLY_MODULES`` in ``scripts/check_architecture.py`` so
``evaluation/`` and ``operations/`` can never bypass ``kernel/`` to mutate overlay state.
Every write lands strictly in ``branch_*`` ``UNLOGGED`` partitions — ZERO writes or locks on
any base company table!
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import (
    CommandConflictError,
    CommandReceipt,
    CompanyNotWritableError,
    GroupMembershipWrite,
    KernelCommand,
    PathConflictError,
    StaleEpochError,
    UnsupportedBranchError,
    VersionConflictError,
)
from pgcompany.store import _overlay_reads, _overlay_tool_reads

OVERLAY_BASE_ALLOWED_STATES: tuple[str, ...] = (
    "running",
    "initializing",
    "paused",
    "finished",
    "stopped",
)

_DEFAULT_CHUNK_SIZE = 1_200


def require_branch_id(branch: BranchScope) -> str:
    if branch.branch_id is None:
        raise UnsupportedBranchError("Expected isolated BranchScope with non-None branch_id")
    return branch.branch_id


def _split_chunks(
    body_text: str, chunk_size: int = _DEFAULT_CHUNK_SIZE
) -> list[tuple[int, int, str]]:
    if not body_text:
        return [(0, 0, "")]
    chunks: list[tuple[int, int, str]] = []
    pos = 0
    total = len(body_text)
    while pos < total:
        end = min(pos + chunk_size, total)
        chunks.append((pos, end, body_text[pos:end]))
        pos = end
    return chunks


def validate_pipelined_base_and_branch(
    *,
    base_row: tuple[Any, ...] | None,
    branch_row: tuple[Any, ...] | None,
    company_id: UUID,
    worker_epoch: int,
    branch: BranchScope,
) -> int:
    """Validate pipelined ``companies`` + locked ``branch_overlay_registry`` rows."""
    bid = require_branch_id(branch)
    if base_row is None:
        raise CompanyNotWritableError(f"Base company {company_id} does not exist")
    cur_epoch = int(base_row[0])
    lifecycle = str(base_row[1])
    base_live_seq = int(base_row[2])

    if cur_epoch != worker_epoch:
        raise StaleEpochError(company_id, worker_epoch, cur_epoch)
    if lifecycle not in OVERLAY_BASE_ALLOWED_STATES:
        raise CompanyNotWritableError(
            f"Base company {company_id} is in lifecycle_state={lifecycle!r}; cannot branch overlay"
        )
    if branch.base_snapshot_seq > base_live_seq:
        raise CompanyNotWritableError(
            f"BranchScope.base_snapshot_seq={branch.base_snapshot_seq} exceeds "
            f"base current_commit_seq={base_live_seq}"
        )
    if branch_row is None:
        raise CompanyNotWritableError(f"Failed to lock branch {bid!r}")
    reg_company, reg_seq, reg_cur_seq, reg_status = (
        branch_row[0],
        int(branch_row[1]),
        int(branch_row[2]),
        str(branch_row[3]),
    )
    if reg_company != company_id or reg_seq != branch.base_snapshot_seq:
        raise CommandConflictError(
            f"Branch ({branch.slot_id}, {bid!r}) is bound to "
            f"({reg_company}, seq={reg_seq}), not ({company_id}, seq={branch.base_snapshot_seq})"
        )
    if reg_status != "active":
        raise CompanyNotWritableError(
            f"Branch {bid!r} in slot {branch.slot_id} is already {reg_status!r}"
        )
    return reg_cur_seq


def parse_existing_branch_receipt(
    *,
    receipt_row: tuple[Any, ...] | None,
    company_id: UUID,
    command_id: str,
    payload_sha256: str,
) -> CommandReceipt | None:
    """Validate idempotency digest on a pipelined receipt row."""
    if receipt_row is None:
        return None
    stored_digest = str(receipt_row[0])
    if stored_digest != payload_sha256:
        raise CommandConflictError(
            f"Command ID {command_id!r} already committed with digest {stored_digest}, "
            f"cannot reuse for different payload digest {payload_sha256}"
        )
    result_json: dict[str, Any] = dict(receipt_row[4]) if isinstance(receipt_row[4], dict) else {}
    return CommandReceipt(
        company_id=company_id,
        command_id=command_id,
        payload_sha256=stored_digest,
        status=receipt_row[1],
        commit_seq=int(receipt_row[2]) if receipt_row[2] is not None else None,
        error_code=str(receipt_row[3]) if receipt_row[3] is not None else None,
        event_ordinals=tuple(int(x) for x in result_json.get("event_ordinals", ())),
        written_versions={
            str(k): int(v) for k, v in (result_json.get("written_versions") or {}).items()
        },
        result=result_json,
        replayed=True,
    )


def validate_pipelined_expected_versions(
    *,
    version_rows: Sequence[tuple[Any, ...]],
    expected_versions: dict[str, int],
) -> set[str]:
    """Verify optimistic locking on pipelined merged version rows; return in-branch IDs."""
    if not expected_versions:
        return set()
    actual_versions: dict[str, int] = {}
    in_branch_ids: set[str] = set()
    for r in version_rows:
        eid = str(r[0])
        actual_versions[eid] = int(r[1])
        if int(r[2]) == 0:
            in_branch_ids.add(eid)
    for eid in sorted(expected_versions.keys()):
        exp = expected_versions[eid]
        act = actual_versions.get(eid, 0)
        if act != exp:
            raise VersionConflictError(eid, exp, act)
    return in_branch_ids


def verify_base_company_and_lock_branch(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    branch: BranchScope,
) -> int:
    """Verify frozen base company without locking ``companies``, then lock ONLY the branch row."""
    if branch.branch_id is None:
        raise ValueError("Expected isolated BranchScope with non-None branch_id")

    # Plain SELECT (zero FOR UPDATE lock on companies -> 64+ concurrent rollouts never contend!)
    cur.execute(
        """
        SELECT current_epoch, lifecycle_state, current_commit_seq
          FROM companies
         WHERE company_id = %s
        """,
        (company_id,),
    )
    crow = cur.fetchone()
    if crow is None:
        raise CompanyNotWritableError(f"Base company {company_id} does not exist")
    cur_epoch = int(crow[0])
    lifecycle = str(crow[1])
    base_live_seq = int(crow[2])

    if cur_epoch != worker_epoch:
        raise StaleEpochError(company_id, worker_epoch, cur_epoch)
    if lifecycle not in OVERLAY_BASE_ALLOWED_STATES:
        raise CompanyNotWritableError(
            f"Base company {company_id} is in lifecycle_state={lifecycle!r}; cannot branch overlay"
        )
    if branch.base_snapshot_seq > base_live_seq:
        raise CompanyNotWritableError(
            f"BranchScope.base_snapshot_seq={branch.base_snapshot_seq} exceeds "
            f"base current_commit_seq={base_live_seq}"
        )

    # Ensure branch registry row exists AND acquire row lock in ONE single round-trip!
    cur.execute(
        """
        INSERT INTO branch_overlay_registry (
            slot_id, branch_id, base_company_id, base_snapshot_seq, current_commit_seq, status
        )
        VALUES (%s, %s, %s, %s, %s, 'active')
        ON CONFLICT (slot_id, branch_id)
        DO UPDATE SET updated_at = now()
        RETURNING base_company_id, base_snapshot_seq, current_commit_seq, status
        """,
        (
            branch.slot_id,
            branch.branch_id,
            company_id,
            branch.base_snapshot_seq,
            branch.base_snapshot_seq,
        ),
    )
    brow = cur.fetchone()
    if brow is None:
        raise CompanyNotWritableError(f"Failed to lock branch {branch.branch_id!r}")
    reg_company, reg_seq, reg_cur_seq, reg_status = (
        brow[0],
        int(brow[1]),
        int(brow[2]),
        str(brow[3]),
    )
    if reg_company != company_id or reg_seq != branch.base_snapshot_seq:
        raise CommandConflictError(
            f"Branch ({branch.slot_id}, {branch.branch_id!r}) is bound to "
            f"({reg_company}, seq={reg_seq}), not ({company_id}, seq={branch.base_snapshot_seq})"
        )
    if reg_status != "active":
        raise CompanyNotWritableError(
            f"Branch {branch.branch_id!r} in slot {branch.slot_id} is already {reg_status!r}"
        )
    return reg_cur_seq


def fetch_existing_branch_receipt(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    command_id: str,
    payload_sha256: str,
    branch: BranchScope,
) -> CommandReceipt | None:
    """Check idempotency in ``branch_command_receipts`` (and base receipts <= base_seq)."""
    bid = require_branch_id(branch)
    cur.execute(
        """
        SELECT payload_sha256, status, commit_seq, error_code, result_json
          FROM (
              SELECT 0 AS prio, payload_sha256, status, commit_seq, error_code, result_json
                FROM branch_command_receipts
               WHERE slot_id = %s AND branch_id = %s AND company_id = %s AND command_id = %s
              UNION ALL
              SELECT 1 AS prio, payload_sha256, status, commit_seq, error_code, result_json
                FROM command_receipts
               WHERE company_id = %s AND command_id = %s
                 AND (commit_seq IS NULL OR commit_seq <= %s)
          ) merged
         ORDER BY prio ASC
         LIMIT 1
        """,
        (
            branch.slot_id,
            bid,
            company_id,
            command_id,
            company_id,
            command_id,
            branch.base_snapshot_seq,
        ),
    )
    row = cur.fetchone()
    if row is None:
        return None
    stored_digest = str(row[0])
    if stored_digest != payload_sha256:
        raise CommandConflictError(
            f"Command ID {command_id!r} already committed with digest {stored_digest}, "
            f"cannot reuse for different payload digest {payload_sha256}"
        )
    result_json: dict[str, Any] = dict(row[4]) if isinstance(row[4], dict) else {}
    return CommandReceipt(
        company_id=company_id,
        command_id=command_id,
        payload_sha256=stored_digest,
        status=row[1],
        commit_seq=int(row[2]) if row[2] is not None else None,
        error_code=str(row[3]) if row[3] is not None else None,
        event_ordinals=tuple(int(x) for x in result_json.get("event_ordinals", ())),
        written_versions={
            str(k): int(v) for k, v in (result_json.get("written_versions") or {}).items()
        },
        result=result_json,
        replayed=True,
    )


def verify_branch_expected_versions(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    expected_versions: dict[str, int],
    branch: BranchScope,
) -> tuple[dict[str, int], set[str]]:
    """Verify optimistic locking over merged ``base(base_seq) ⊕ branch_entity_versions``.

    Returns ``(actual_versions, existing_in_branch_ids)`` in ONE single round-trip.
    """
    if not expected_versions:
        return {}, set()
    bid = require_branch_id(branch)
    ordered_ids = sorted(expected_versions.keys())

    cur.execute(
        """
        SELECT DISTINCT ON (entity_id) entity_id, version, prio
          FROM (
              SELECT 0 AS prio, entity_id, version
                FROM branch_entity_versions
               WHERE slot_id = %s
                 AND branch_id = %s
                 AND company_id = %s
                 AND entity_id = ANY(%s)
                 AND superseded_seq IS NULL
              UNION ALL
              SELECT 1 AS prio, entity_id, version
                FROM entity_versions
               WHERE company_id = %s
                 AND entity_id = ANY(%s)
                 AND commit_seq <= %s
          ) merged
         ORDER BY entity_id ASC, prio ASC, version DESC
        """,
        (
            branch.slot_id,
            bid,
            company_id,
            ordered_ids,
            company_id,
            ordered_ids,
            branch.base_snapshot_seq,
        ),
    )
    actual_versions: dict[str, int] = {}
    in_branch_ids: set[str] = set()
    for r in cur.fetchall():
        eid = str(r[0])
        actual_versions[eid] = int(r[1])
        if int(r[2]) == 0:
            in_branch_ids.add(eid)

    for eid in ordered_ids:
        exp = expected_versions[eid]
        act = actual_versions.get(eid, 0)
        if act != exp:
            raise VersionConflictError(eid, exp, act)
    return actual_versions, in_branch_ids


def advance_branch_commit_seq(
    cur: psycopg.Cursor[Any],
    *,
    branch: BranchScope,
) -> int:
    bid = require_branch_id(branch)
    cur.execute(
        """
        UPDATE branch_overlay_registry
           SET current_commit_seq = current_commit_seq + 1,
               updated_at = now()
         WHERE slot_id = %s AND branch_id = %s
        RETURNING current_commit_seq
        """,
        (branch.slot_id, bid),
    )
    row = cur.fetchone()
    if row is None:
        raise CompanyNotWritableError(f"Branch {bid!r} vanished during commit")
    return int(row[0])


def apply_branch_entity_writes(
    cur: psycopg.Cursor[Any],
    *,
    command: KernelCommand,
    commit_seq: int,
    branch: BranchScope,
    existing_in_branch_ids: set[str] | None = None,
) -> dict[str, int]:
    """Write entity updates/tombstones to ``branch_entity_versions`` & ``branch_search_chunks``."""
    bid = require_branch_id(branch)
    written_versions: dict[str, int] = {}
    ordered_writes = sorted(command.entity_writes, key=lambda w: w.entity_id)

    for ew in ordered_writes:
        raw_path = ew.metadata.get("path")
        if (
            not ew.is_deleted
            and isinstance(raw_path, str)
            and raw_path.strip()
            and _overlay_tool_reads.has_case_insensitive_path_conflict_merged(
                cur,
                company_id=command.company_id,
                normalized_path=raw_path.strip(),
                exclude_entity_id=ew.entity_id,
                parent_entity_id=ew.parent_entity_id,
                branch=branch,
            )
        ):
            raise PathConflictError(raw_path.strip(), ew.parent_entity_id)

    with cur.connection.pipeline():
        for ew in ordered_writes:
            prev_ver = command.expected_versions[ew.entity_id]
            next_ver = prev_ver + 1

            # Backfill superseded pointers only when a prior branch row exists
            if existing_in_branch_ids is None or ew.entity_id in existing_in_branch_ids:
                cur.execute(
                    """
                    UPDATE branch_entity_versions
                       SET superseded_seq = %s,
                           superseded_available_at = %s
                     WHERE slot_id = %s AND branch_id = %s
                       AND company_id = %s AND entity_id = %s
                       AND superseded_seq IS NULL
                    """,
                    (
                        commit_seq,
                        ew.available_at,
                        branch.slot_id,
                        bid,
                        command.company_id,
                        ew.entity_id,
                    ),
                )
                cur.execute(
                    """
                    UPDATE branch_search_chunks
                       SET superseded_seq = %s,
                           superseded_available_at = %s
                     WHERE slot_id = %s AND branch_id = %s
                       AND company_id = %s AND entity_id = %s
                       AND superseded_seq IS NULL
                    """,
                    (
                        commit_seq,
                        ew.available_at,
                        branch.slot_id,
                        bid,
                        command.company_id,
                        ew.entity_id,
                    ),
                )

            content_sha = canonical_sha256(
                {
                    "entity_id": ew.entity_id,
                    "entity_type": ew.entity_type,
                    "title": ew.title,
                    "body_text": ew.body_text,
                    "metadata": ew.metadata,
                    "binary_sha256": ew.binary_sha256,
                    "is_deleted": ew.is_deleted,
                }
            )
            cur.execute(
                """
                INSERT INTO branch_entity_versions (
                    slot_id, branch_id, company_id, entity_id, version, entity_type,
                    parent_entity_id, parent_title, commit_seq, occurred_at, available_at,
                    effective_time, actor_id, title, body_text, metadata_json, acl_tokens,
                    content_sha256, binary_sha256, is_deleted, command_id
                ) VALUES (
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
                """,
                (
                    branch.slot_id,
                    bid,
                    command.company_id,
                    ew.entity_id,
                    next_ver,
                    ew.entity_type,
                    ew.parent_entity_id,
                    ew.parent_title,
                    commit_seq,
                    command.occurred_at,
                    ew.available_at,
                    ew.effective_time,
                    command.actor_id,
                    ew.title,
                    ew.body_text,
                    Jsonb(ew.metadata),
                    list(ew.acl_tokens),
                    content_sha,
                    ew.binary_sha256,
                    ew.is_deleted,
                    command.command_id,
                ),
            )

            # Insert active chunks into branch_search_chunks ONLY for non-deleted entities
            if not ew.is_deleted:
                for c_start, c_end, c_text in _split_chunks(ew.body_text):
                    cur.execute(
                        """
                        INSERT INTO branch_search_chunks (
                            slot_id, branch_id, company_id, entity_id, version, entity_type,
                            parent_entity_id, parent_title, owner_actor_id, commit_seq,
                            available_at, char_start, char_end, title_text, chunk_text,
                            acl_tokens, is_deleted
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s, %s,
                            %s, FALSE
                        )
                        """,
                        (
                            branch.slot_id,
                            bid,
                            command.company_id,
                            ew.entity_id,
                            next_ver,
                            ew.entity_type,
                            ew.parent_entity_id,
                            ew.parent_title,
                            command.actor_id,
                            commit_seq,
                            ew.available_at,
                            c_start,
                            c_end,
                            ew.title,
                            c_text,
                            list(ew.acl_tokens),
                        ),
                    )
            written_versions[ew.entity_id] = next_ver
    return written_versions


def apply_branch_group_memberships(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    commit_seq: int,
    writes: Sequence[GroupMembershipWrite],
    branch: BranchScope,
) -> None:
    bid = require_branch_id(branch)
    ordered = sorted(writes, key=lambda g: not g.is_active)
    for gmw in ordered:
        cur.execute(
            """
            UPDATE branch_group_memberships
               SET superseded_seq = %s,
                   superseded_available_at = %s
             WHERE slot_id = %s AND branch_id = %s AND company_id = %s
               AND group_id = %s AND member_id = %s AND superseded_seq IS NULL
            """,
            (
                commit_seq,
                gmw.available_at,
                branch.slot_id,
                bid,
                company_id,
                gmw.group_id,
                gmw.member_id,
            ),
        )
        cur.execute(
            """
            INSERT INTO branch_group_memberships (
                slot_id, branch_id, company_id, group_id, member_id, member_kind,
                commit_seq, available_at, is_active, role_in_group
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                branch.slot_id,
                bid,
                company_id,
                gmw.group_id,
                gmw.member_id,
                gmw.member_kind,
                commit_seq,
                gmw.available_at,
                gmw.is_active,
                gmw.role_in_group,
            ),
        )


def invalidate_branch_revoked_entity_memories(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    new_acl_tokens: Sequence[int],
    is_deleted: bool,
    commit_seq: int,
    effective_at: datetime,
    branch: BranchScope,
) -> None:
    """Write branch-local ``strict_revoke`` memory invalidation tombstones without mutating base."""
    bid = require_branch_id(branch)
    new_tok_set = set(new_acl_tokens)

    # Find candidate memories referencing entity_id across base & branch
    cur.execute(
        """
        SELECT actor_id, memory_id, memory_kind, content_text, confidence,
               observed_seq, observed_at, source_entity_refs, metadata_json
          FROM branch_actor_memories
         WHERE slot_id = %s AND branch_id = %s AND company_id = %s
           AND %s = ANY(source_entity_refs)
           AND invalidated_at_seq IS NULL
        UNION ALL
        SELECT am.actor_id, am.memory_id, am.memory_kind, am.content_text, am.confidence,
               am.observed_seq, am.observed_at, am.source_entity_refs, am.metadata_json
          FROM actor_memories am
         WHERE am.company_id = %s
           AND am.observed_seq <= %s
           AND %s = ANY(am.source_entity_refs)
           AND (am.invalidated_at_seq IS NULL OR am.invalidated_at_seq > %s)
           AND NOT EXISTS (
               SELECT 1 FROM branch_actor_memories bm
                WHERE bm.slot_id = %s AND bm.branch_id = %s
                  AND bm.company_id = am.company_id
                  AND bm.actor_id = am.actor_id
                  AND bm.memory_id = am.memory_id
           )
        """,
        (
            branch.slot_id,
            bid,
            company_id,
            entity_id,
            company_id,
            branch.base_snapshot_seq,
            entity_id,
            branch.base_snapshot_seq,
            branch.slot_id,
            bid,
        ),
    )
    rows = cur.fetchall()
    if not rows:
        return

    token_cache: dict[str, set[int]] = {}
    for r in rows:
        aid = str(r[0])
        if not is_deleted:
            if aid not in token_cache:
                token_cache[aid] = set(
                    _overlay_reads.resolve_branch_principal_tokens(
                        cur,
                        company_id=company_id,
                        principal_id=aid,
                        snapshot_seq=commit_seq,
                        as_of=effective_at,
                        branch=branch,
                    )
                )
            if token_cache[aid] & new_tok_set:
                continue
        cur.execute(
            """
            INSERT INTO branch_actor_memories (
                slot_id, branch_id, company_id, actor_id, memory_id, memory_kind,
                content_text, confidence, observed_seq, observed_at, source_entity_refs,
                invalidated_at_seq, invalidated_at_time, metadata_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (slot_id, branch_id, actor_id, memory_id)
            DO UPDATE SET
                invalidated_at_seq = EXCLUDED.invalidated_at_seq,
                invalidated_at_time = EXCLUDED.invalidated_at_time
            """,
            (
                branch.slot_id,
                bid,
                company_id,
                aid,
                r[1],
                str(r[2]),
                str(r[3]),
                r[4],
                int(r[5]),
                r[6],
                list(r[7]),
                commit_seq,
                effective_at,
                Jsonb(dict(r[8]) if isinstance(r[8], dict) else {}),
            ),
        )
