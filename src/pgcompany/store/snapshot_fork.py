"""Sub-second logical snapshots and zero-copy counterfactual company fork (TC-17).

Design guarantees:
- **Logical snapshots (`create_logical_snapshot`)**: Single-row ``INSERT INTO company_snapshots``
  using an MVCC snapshot read (no ``FOR UPDATE`` lock on ``companies``), completing in ``< 10 ms``
  without blocking live simulation commits or copying any binary blobs.
- **Zero-copy counterfactual fork (`fork_company`)**: Server-side PostgreSQL ``INSERT ... SELECT``
  slicing all causal company tables at ``commit_seq <= fork_snapshot_seq``, resetting post-fork
  ``superseded_*`` / ``invalidated_*`` / obligation closures / post-fork reservation cancellations,
  recomputing ``principal_token_sets`` whenever late group membership changes exist after
  ``fork_snapshot_seq``, remapping forked ``resource_reservations`` UUIDs so child cancellations
  work cleanly, and atomically incrementing ``blob_objects.ref_count`` in deterministic
  ``binary_sha256 ASC`` order (**0 bytes copied in CAS**).
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg import errors as pg_errors
from psycopg.types.json import Jsonb

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.store import _fork_sql

_MAX_FORK_SERIALIZATION_RETRIES = 5

SnapshotKind = Literal["tick_0", "daily", "pre_fork", "manual"]
ForkLifecycleState = Literal["design", "initializing", "running", "paused"]

_VALID_SNAPSHOT_KINDS: frozenset[str] = frozenset({"tick_0", "daily", "pre_fork", "manual"})
_VALID_FORK_STATES: frozenset[str] = frozenset({"design", "initializing", "running", "paused"})


class SnapshotForkError(Exception):
    """Base error for logical snapshot and counterfactual company fork failures."""


class CompanyNotFoundError(SnapshotForkError):
    """Raised when the target company or logical snapshot does not exist."""


class MissingBlobReferenceError(SnapshotForkError):
    """Raised when an entity version references a ``binary_sha256`` absent from ``blob_objects``."""


@dataclass(frozen=True)
class LogicalSnapshot:
    snapshot_id: UUID
    company_id: UUID
    snapshot_kind: SnapshotKind
    snapshot_seq: int
    sim_clock: datetime
    created_at: datetime


@dataclass(frozen=True)
class ForkResult:
    child_company_id: UUID
    parent_company_id: UUID
    fork_snapshot_seq: int
    sim_clock: datetime
    pre_fork_snapshot_id: UUID | None
    copied_entity_versions: int
    copied_search_chunks: int
    shared_blob_count: int
    shared_blob_refs_added: int
    shared_blob_bytes: int


def create_logical_snapshot(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    snapshot_kind: SnapshotKind = "manual",
    snapshot_seq: int | None = None,
    sim_clock: datetime | None = None,
    snapshot_id: UUID | None = None,
) -> LogicalSnapshot:
    """Persist an O(1) logical snapshot pointer in ``company_snapshots`` without write locks."""
    if snapshot_kind not in _VALID_SNAPSHOT_KINDS:
        raise ValueError(
            f"Unsupported snapshot_kind={snapshot_kind!r}; "
            f"must be one of {sorted(_VALID_SNAPSHOT_KINDS)}"
        )
    if sim_clock is not None and sim_clock.tzinfo is None:
        raise ValueError("create_logical_snapshot() requires timezone-aware sim_clock")
    if snapshot_seq is not None and (type(snapshot_seq) is not int or snapshot_seq < 0):
        raise ValueError(f"snapshot_seq must be a non-negative integer, got {snapshot_seq!r}")

    snap_uuid = snapshot_id or uuid.uuid4()
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "SELECT current_commit_seq, sim_clock FROM companies WHERE company_id = %s",
            (company_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise CompanyNotFoundError(f"Company {company_id} does not exist")
        current_seq = int(row[0])
        company_clock: datetime = row[1]

        target_seq = current_seq if snapshot_seq is None else snapshot_seq
        if target_seq > current_seq:
            raise ValueError(
                f"Cannot snapshot future seq={target_seq} > "
                f"company current_commit_seq={current_seq}"
            )
        effective_clock = sim_clock if sim_clock is not None else company_clock

        cur.execute(
            """
            INSERT INTO company_snapshots (
                snapshot_id, company_id, snapshot_kind, snapshot_seq, sim_clock
            ) VALUES (%s, %s, %s, %s, %s)
            RETURNING created_at
            """,
            (snap_uuid, company_id, snapshot_kind, target_seq, effective_clock),
        )
        created_row = cur.fetchone()
        if created_row is None:
            raise SnapshotForkError(f"Failed inserting company_snapshots row {snap_uuid}")
        created_at: datetime = created_row[0]

    return LogicalSnapshot(
        snapshot_id=snap_uuid,
        company_id=company_id,
        snapshot_kind=snapshot_kind,
        snapshot_seq=target_seq,
        sim_clock=effective_clock,
        created_at=created_at,
    )


def list_company_snapshots(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
) -> tuple[LogicalSnapshot, ...]:
    """Return all logical snapshots for ``company_id`` ordered chronologically."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        cur.execute(
            """
            SELECT snapshot_id, company_id, snapshot_kind, snapshot_seq, sim_clock, created_at
              FROM company_snapshots
             WHERE company_id = %s
             ORDER BY snapshot_seq ASC, created_at ASC, snapshot_id ASC
            """,
            (company_id,),
        )
        return tuple(
            LogicalSnapshot(
                snapshot_id=r[0],
                company_id=r[1],
                snapshot_kind=r[2],
                snapshot_seq=int(r[3]),
                sim_clock=r[4],
                created_at=r[5],
            )
            for r in cur.fetchall()
        )


def _increment_shared_blob_refs(
    cur: psycopg.Cursor[Any],
    *,
    child_company_id: UUID,
    parent_company_id: UUID,
    verify_blob_refs: bool,
) -> tuple[int, int, int]:
    """Atomically increment ``blob_objects.ref_count`` for all CAS blobs in ``child_company_id``."""
    cur.execute(
        """
        SELECT binary_sha256, COUNT(DISTINCT entity_id)::bigint AS added_refs
          FROM entity_versions
         WHERE company_id = %s
           AND binary_sha256 IS NOT NULL
         GROUP BY binary_sha256
         ORDER BY binary_sha256 ASC
        """,
        (child_company_id,),
    )
    blob_deltas = [(str(r[0]), int(r[1])) for r in cur.fetchall()]
    if not blob_deltas:
        return 0, 0, 0

    shas = [b[0] for b in blob_deltas]
    deltas = [b[1] for b in blob_deltas]
    # Lock blob_objects in deterministic ASC order to eliminate deadlocks across concurrent forks
    cur.execute(
        """
        SELECT binary_sha256
          FROM blob_objects
         WHERE binary_sha256 = ANY(%s)
         ORDER BY binary_sha256 ASC
           FOR UPDATE
        """,
        (shas,),
    )
    existing_shas = {str(r[0]) for r in cur.fetchall()}
    missing = sorted(set(shas) - existing_shas)
    if missing and verify_blob_refs:
        raise MissingBlobReferenceError(
            f"Cannot fork company {parent_company_id}: missing blob_objects for {missing[:5]}"
        )

    cur.execute(
        """
        WITH inc AS (
            SELECT sha, delta
              FROM unnest(%s::char(64)[], %s::bigint[]) AS t(sha, delta)
        )
        UPDATE blob_objects bo
           SET ref_count = bo.ref_count + inc.delta
          FROM inc
         WHERE bo.binary_sha256 = inc.sha
        RETURNING bo.binary_sha256, inc.delta, bo.byte_size
        """,
        (shas, deltas),
    )
    shared_count = 0
    refs_added = 0
    shared_bytes = 0
    for _sha, delta, bsize in cur.fetchall():
        shared_count += 1
        refs_added += int(delta)
        shared_bytes += int(bsize)
    return shared_count, refs_added, shared_bytes


def _build_remapped_reservation_overrides(
    cur: psycopg.Cursor[Any],
    *,
    parent_company_id: UUID,
    fork_seq: int,
    res_id_map: dict[str, str],
) -> tuple[list[str], list[int], list[Jsonb], list[str]]:
    """Remap ``metadata_json['reservation_ids']`` and recompute canonical ``content_sha256``."""
    cur.execute(
        _fork_sql.SELECT_ENTITIES_WITH_RESERVATION_IDS_SQL,
        (parent_company_id, fork_seq),
    )
    eids: list[str] = []
    vers: list[int] = []
    metas: list[Jsonb] = []
    shas: list[str] = []

    for row in cur.fetchall():
        eid = str(row[0])
        ver = int(row[1])
        etype = str(row[2])
        parent_eid = str(row[3]) if row[3] is not None else None
        title = str(row[4])
        body_text = str(row[5])
        meta = dict(row[6]) if isinstance(row[6], dict) else {}
        bin_sha = str(row[7]) if row[7] is not None else None
        is_del = bool(row[8])

        raw_ids = meta.get("reservation_ids")
        if not isinstance(raw_ids, list):
            continue
        remapped = [res_id_map.get(str(item), str(item)) for item in raw_ids]
        if remapped == raw_ids:
            continue

        meta["reservation_ids"] = remapped
        new_sha = canonical_sha256(
            {
                "entity_type": etype,
                "parent_entity_id": parent_eid,
                "title": title,
                "body_text": body_text,
                "metadata": meta,
                "binary_sha256": bin_sha,
                "is_deleted": is_del,
            }
        )
        eids.append(eid)
        vers.append(ver)
        metas.append(Jsonb(meta))
        shas.append(new_sha)

    return eids, vers, metas, shas


def fork_company(
    conn: psycopg.Connection[Any],
    *,
    parent_company_id: UUID | None = None,
    fork_snapshot_seq: int | None = None,
    snapshot_id: UUID | None = None,
    child_company_id: UUID | None = None,
    org_name: str | None = None,
    lifecycle_state: ForkLifecycleState = "running",
    sim_clock: datetime | None = None,
    config_overrides: dict[str, Any] | None = None,
    record_pre_fork_snapshot: bool = True,
    verify_blob_refs: bool = True,
) -> ForkResult:
    """Create an isolated counterfactual child company at ``fork_snapshot_seq`` with 0 CAS copy.

    Executes under ``REPEATABLE READ`` MVCC isolation (zero write locks on parent company, zero
    cross-table snapshot tearing under concurrent parent commits) with bounded retry on
    ``SerializationFailure`` if concurrent forks contend on shared ``blob_objects.ref_count``.
    """
    if lifecycle_state not in _VALID_FORK_STATES:
        raise ValueError(
            f"Unsupported child lifecycle_state={lifecycle_state!r}; "
            f"must be one of {sorted(_VALID_FORK_STATES)}"
        )
    if sim_clock is not None and sim_clock.tzinfo is None:
        raise ValueError("fork_company() requires timezone-aware sim_clock")
    if fork_snapshot_seq is not None and (
        type(fork_snapshot_seq) is not int or fork_snapshot_seq < 0
    ):
        raise ValueError(
            f"fork_snapshot_seq must be a non-negative integer, got {fork_snapshot_seq!r}"
        )

    new_wid = child_company_id or uuid.uuid4()
    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            cur.execute("SHOW transaction_isolation")
            iso_row = cur.fetchone()
            iso = str(iso_row[0]).lower() if iso_row else ""
        if iso not in {"repeatable read", "serializable"}:
            raise SnapshotForkError(
                "fork_company() requires an idle connection or an active REPEATABLE READ / "
                f"SERIALIZABLE transaction (got active {iso!r} transaction); "
                "commit or roll back prior queries before calling fork_company()."
            )

    max_attempts = 1 if in_outer_tx else _MAX_FORK_SERIALIZATION_RETRIES
    for attempt in range(max_attempts):
        try:
            return _fork_company_once(
                conn,
                new_wid=new_wid,
                parent_company_id=parent_company_id,
                fork_snapshot_seq=fork_snapshot_seq,
                snapshot_id=snapshot_id,
                org_name=org_name,
                lifecycle_state=lifecycle_state,
                sim_clock=sim_clock,
                config_overrides=config_overrides,
                record_pre_fork_snapshot=record_pre_fork_snapshot,
                verify_blob_refs=verify_blob_refs,
                set_repeatable_read=not in_outer_tx,
            )
        except pg_errors.SerializationFailure:
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(0.005 * (attempt + 1))

    raise SnapshotForkError("Exhausted serialization retries during fork_company()")


def _fork_company_once(
    conn: psycopg.Connection[Any],
    *,
    new_wid: UUID,
    parent_company_id: UUID | None,
    fork_snapshot_seq: int | None,
    snapshot_id: UUID | None,
    org_name: str | None,
    lifecycle_state: ForkLifecycleState,
    sim_clock: datetime | None,
    config_overrides: dict[str, Any] | None,
    record_pre_fork_snapshot: bool,
    verify_blob_refs: bool,
    set_repeatable_read: bool,
) -> ForkResult:
    pre_fork_snap_id: UUID | None = None

    with conn.transaction(), conn.cursor() as cur:
        # Single consistent MVCC snapshot across all 15+ parent table reads (zero write locks!)
        if set_repeatable_read:
            cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ")

        # 1. Resolve fork point from snapshot_id or (parent_company_id, fork_snapshot_seq)
        snap_clock: datetime | None = None
        if snapshot_id is not None:
            cur.execute(
                """
                SELECT company_id, snapshot_seq, sim_clock
                  FROM company_snapshots
                 WHERE snapshot_id = %s
                """,
                (snapshot_id,),
            )
            srow = cur.fetchone()
            if srow is None:
                raise CompanyNotFoundError(f"Logical snapshot {snapshot_id} does not exist")
            resolved_parent: UUID = srow[0]
            if parent_company_id is not None and parent_company_id != resolved_parent:
                raise ValueError(
                    f"snapshot_id={snapshot_id} belongs to company {resolved_parent}, "
                    f"not {parent_company_id}"
                )
            resolved_seq = int(srow[1])
            if fork_snapshot_seq is not None and fork_snapshot_seq != resolved_seq:
                raise ValueError(
                    f"snapshot_id={snapshot_id} is at seq={resolved_seq}, "
                    f"not fork_snapshot_seq={fork_snapshot_seq}"
                )
            snap_clock = srow[2]
        else:
            if parent_company_id is None:
                raise ValueError("fork_company() requires either snapshot_id or parent_company_id")
            resolved_parent = parent_company_id
            resolved_seq = -1

        cur.execute(
            """
            SELECT org_name, domain_pack, domain_pack_ver, current_commit_seq,
                   sim_clock, horizon_end, schema_version, policy_version, config_json
              FROM companies
             WHERE company_id = %s
            """,
            (resolved_parent,),
        )
        wrow = cur.fetchone()
        if wrow is None:
            raise CompanyNotFoundError(f"Parent company {resolved_parent} does not exist")

        parent_org_name = str(wrow[0])
        domain_pack = str(wrow[1])
        domain_pack_ver = str(wrow[2])
        parent_head_seq = int(wrow[3])
        parent_clock: datetime = wrow[4]
        horizon_end: datetime = wrow[5]
        schema_version = str(wrow[6])
        policy_version = str(wrow[7])
        child_config: dict[str, Any] = dict(wrow[8]) if isinstance(wrow[8], dict) else {}
        if config_overrides:
            child_config.update(config_overrides)

        if snapshot_id is None:
            resolved_seq = parent_head_seq if fork_snapshot_seq is None else fork_snapshot_seq
        if resolved_seq > parent_head_seq:
            raise ValueError(
                f"Cannot fork at future seq={resolved_seq} > "
                f"parent current_commit_seq={parent_head_seq}"
            )

        if sim_clock is not None:
            effective_clock = sim_clock
        elif snap_clock is not None:
            effective_clock = snap_clock
        elif resolved_seq < parent_head_seq:
            cur.execute(
                "SELECT MAX(occurred_at) FROM events WHERE company_id = %s AND commit_seq <= %s",
                (resolved_parent, resolved_seq),
            )
            max_ev_row = cur.fetchone()
            effective_clock = (
                max_ev_row[0]
                if (max_ev_row is not None and max_ev_row[0] is not None)
                else parent_clock
            )
        else:
            effective_clock = parent_clock

        if record_pre_fork_snapshot:
            pre_fork_snap_id = uuid.uuid4()
            cur.execute(
                """
                INSERT INTO company_snapshots (
                    snapshot_id, company_id, snapshot_kind, snapshot_seq, sim_clock
                ) VALUES (%s, %s, 'pre_fork', %s, %s)
                """,
                (pre_fork_snap_id, resolved_parent, resolved_seq, effective_clock),
            )

        cur.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM group_memberships
                 WHERE company_id = %s AND commit_seq > %s
            )
            """,
            (resolved_parent, resolved_seq),
        )
        has_late_group_changes = bool((cur.fetchone() or (False,))[0])

        # Exact causal slice of resource_reservations (created_commit_seq <= resolved_seq)
        cur.execute(
            _fork_sql.SELECT_PARENT_RESERVATIONS_SQL,
            (resolved_seq, resolved_seq, resolved_seq, resolved_parent, resolved_seq),
        )
        parent_res_rows = cur.fetchall()
        res_id_map: dict[str, str] = {
            str(r[0]): str(uuid.uuid5(new_wid, f"fork-res:{r[0]}")) for r in parent_res_rows
        }

        # Precompute remapped metadata + exact canonical content_sha256 for entities with res_ids
        ov_eids: list[str] = []
        ov_vers: list[int] = []
        ov_metas: list[Jsonb] = []
        ov_shas: list[str] = []
        if res_id_map:
            ov_eids, ov_vers, ov_metas, ov_shas = _build_remapped_reservation_overrides(
                cur,
                parent_company_id=resolved_parent,
                fork_seq=resolved_seq,
                res_id_map=res_id_map,
            )

        # 2. Insert child company + copy actors, groups, ACL dictionary, memberships & reservations
        cur.execute(
            """
            INSERT INTO companies (
                company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                current_epoch, current_commit_seq, sim_clock, horizon_end,
                parent_company_id, fork_snapshot_seq,
                schema_version, policy_version, config_json
            ) VALUES (
                %s, %s, %s, %s, %s,
                1, %s, %s, %s,
                %s, %s,
                %s, %s, %s
            )
            """,
            (
                new_wid,
                org_name or parent_org_name,
                domain_pack,
                domain_pack_ver,
                lifecycle_state,
                resolved_seq,
                effective_clock,
                horizon_end,
                resolved_parent,
                resolved_seq,
                schema_version,
                policy_version,
                Jsonb(child_config),
            ),
        )

        with conn.pipeline():
            cur.execute(
                """
                INSERT INTO actors
                SELECT %s, actor_id, actor_kind, display_name, role_title, timezone,
                       work_schedule_json, profile_json, is_active
                  FROM actors WHERE company_id = %s
                """,
                (new_wid, resolved_parent),
            )
            cur.execute(
                """
                INSERT INTO org_groups
                SELECT %s, group_id, group_kind, display_name, acl_token_id, rules_json
                  FROM org_groups WHERE company_id = %s
                """,
                (new_wid, resolved_parent),
            )
            cur.execute(
                """
                INSERT INTO acl_token_dict
                SELECT %s, token_id, token_kind, token_key
                  FROM acl_token_dict WHERE company_id = %s
                """,
                (new_wid, resolved_parent),
            )
            cur.execute(
                """
                INSERT INTO group_memberships
                SELECT %s, group_id, member_id, member_kind, role_in_group, commit_seq,
                       available_at,
                       CASE WHEN superseded_seq <= %s THEN superseded_seq ELSE NULL END,
                       CASE WHEN superseded_seq <= %s THEN superseded_available_at ELSE NULL END,
                       is_active
                  FROM group_memberships
                 WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, resolved_seq, resolved_seq, resolved_parent, resolved_seq),
            )
            if not has_late_group_changes:
                cur.execute(
                    """
                    INSERT INTO principal_token_sets
                    SELECT %s, principal_id, token_ids, LEAST(policy_seq, %s), now()
                      FROM principal_token_sets WHERE company_id = %s
                    """,
                    (new_wid, resolved_seq, resolved_parent),
                )
            for r in parent_res_rows:
                cur.execute(
                    """
                    INSERT INTO resource_reservations (
                        reservation_id, company_id, resource_id, occupied_range,
                        activity_kind, owner_event_id, is_active,
                        created_commit_seq, cancelled_commit_seq
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        uuid.UUID(res_id_map[str(r[0])]),
                        new_wid,
                        r[1],
                        r[2],
                        r[3],
                        r[4],
                        r[6],
                        r[5],
                        r[7],
                    ),
                )

        if has_late_group_changes:
            cur.execute(
                _fork_sql.RECOMPUTE_PRINCIPAL_ACL_SETS_SQL,
                (new_wid, new_wid, new_wid, new_wid, new_wid, resolved_seq, new_wid),
            )

        # 3. Copy entity_versions (with exact recomputed content_sha256 for remapped rows) & chunks
        if ov_eids:
            cur.execute(
                _fork_sql.COPY_ENTITY_VERSIONS_WITH_REMAPPED_META_SQL,
                (
                    ov_eids,
                    ov_vers,
                    ov_metas,
                    ov_shas,
                    new_wid,
                    resolved_seq,
                    resolved_seq,
                    resolved_parent,
                    resolved_seq,
                ),
            )
        else:
            cur.execute(
                _fork_sql.COPY_ENTITY_VERSIONS_PLAIN_SQL,
                (new_wid, resolved_seq, resolved_seq, resolved_parent, resolved_seq),
            )
        copied_ev_count = max(cur.rowcount, 0)

        cur.execute(
            _fork_sql.COPY_SEARCH_CHUNKS_SQL,
            (new_wid, resolved_seq, resolved_seq, resolved_parent, resolved_seq),
        )
        copied_chunks_count = max(cur.rowcount, 0)

        # 4. Pipeline remaining causal/audit tables up to resolved_seq
        with conn.pipeline():
            cur.execute(
                """
                INSERT INTO company_index_watermarks (company_id, bm25_seq, embed_seq, updated_at)
                SELECT %s, LEAST(bm25_seq, %s), LEAST(embed_seq, %s), now()
                  FROM company_index_watermarks WHERE company_id = %s
                """,
                (new_wid, resolved_seq, resolved_seq, resolved_parent),
            )
            cur.execute(
                """
                INSERT INTO entity_edges
                SELECT %s, src_entity_id, edge_kind, dst_entity_id, commit_seq, available_at,
                       CASE WHEN superseded_seq <= %s THEN superseded_seq ELSE NULL END,
                       CASE WHEN superseded_seq <= %s THEN superseded_available_at ELSE NULL END,
                       is_active, metadata_json
                  FROM entity_edges WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, resolved_seq, resolved_seq, resolved_parent, resolved_seq),
            )
            cur.execute(
                _fork_sql.COPY_OBLIGATIONS_SQL,
                (new_wid, resolved_seq, resolved_seq, resolved_parent, resolved_seq),
            )
            cur.execute(
                """
                INSERT INTO actor_memories (
                    memory_id, company_id, actor_id, memory_kind, content_text,
                    confidence, observed_seq, observed_at, source_entity_refs,
                    invalidated_at_seq, metadata_json, invalidated_at_time
                )
                SELECT memory_id, %s, actor_id, memory_kind, content_text,
                       confidence, observed_seq, observed_at, source_entity_refs,
                       CASE WHEN invalidated_at_seq <= %s THEN invalidated_at_seq ELSE NULL END,
                       metadata_json,
                       CASE WHEN invalidated_at_seq <= %s THEN invalidated_at_time ELSE NULL END
                  FROM actor_memories WHERE company_id = %s AND observed_seq <= %s
                """,
                (new_wid, resolved_seq, resolved_seq, resolved_parent, resolved_seq),
            )
            cur.execute(
                """
                INSERT INTO events
                SELECT %s, commit_seq, event_ordinal, event_type, command_id, actor_id,
                       observed_seq, origin_kind, entity_refs, payload_json,
                       occurred_at, committed_at
                  FROM events WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, resolved_parent, resolved_seq),
            )
            cur.execute(
                """
                INSERT INTO command_receipts
                SELECT %s, command_id, payload_sha256, status, commit_seq,
                       error_code, result_json, created_at
                  FROM command_receipts
                 WHERE company_id = %s AND commit_seq IS NOT NULL AND commit_seq <= %s
                """,
                (new_wid, resolved_parent, resolved_seq),
            )
            cur.execute(
                """
                INSERT INTO visibility_receipts
                SELECT %s, principal_id, entity_id, version, receipt_kind,
                       at_sim_time, commit_seq
                  FROM visibility_receipts WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, resolved_parent, resolved_seq),
            )
            cur.execute(
                """
                INSERT INTO outbox (
                    company_id, commit_seq, topic, dedup_key, payload_json,
                    status, attempts, available_after, created_at
                )
                SELECT %s, commit_seq, topic, dedup_key, payload_json,
                       status, attempts, available_after, created_at
                  FROM outbox WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, resolved_parent, resolved_seq),
            )
            cur.execute(
                """
                INSERT INTO action_ledger (
                    company_id, actor_id, actor_kind, tool_name, action_status,
                    is_measurable_act, command_id, commit_seq, at_sim_time,
                    sim_cost_minutes, args_digest, created_at
                )
                SELECT %s, actor_id, actor_kind, tool_name, action_status,
                       is_measurable_act, command_id, commit_seq, at_sim_time,
                       sim_cost_minutes, args_digest, created_at
                  FROM action_ledger
                 WHERE company_id = %s AND commit_seq IS NOT NULL AND commit_seq <= %s
                """,
                (new_wid, resolved_parent, resolved_seq),
            )
            cur.execute(
                _fork_sql.COPY_SIM_EVENT_QUEUE_SQL,
                (
                    new_wid,
                    resolved_seq,
                    effective_clock,
                    resolved_seq,
                    resolved_parent,
                    resolved_seq,
                ),
            )
            cur.execute(
                """
                INSERT INTO control_interventions (
                    intervention_id, company_id, operator_or_rule, lifecycle_phase,
                    observed_seq, at_sim_time, reason, target_refs,
                    change_json, expected_effect, created_at
                )
                SELECT gen_random_uuid(), %s, operator_or_rule, lifecycle_phase,
                       observed_seq, at_sim_time, reason, target_refs,
                       change_json, expected_effect, created_at
                  FROM control_interventions WHERE company_id = %s AND observed_seq <= %s
                """,
                (new_wid, resolved_parent, resolved_seq),
            )

        # 5. Zero-copy CAS blob ref_count increment (0 disk bytes copied!)
        shared_count, refs_added, shared_bytes = _increment_shared_blob_refs(
            cur,
            child_company_id=new_wid,
            parent_company_id=resolved_parent,
            verify_blob_refs=verify_blob_refs,
        )

    return ForkResult(
        child_company_id=new_wid,
        parent_company_id=resolved_parent,
        fork_snapshot_seq=resolved_seq,
        sim_clock=effective_clock,
        pre_fork_snapshot_id=pre_fork_snap_id,
        copied_entity_versions=copied_ev_count,
        copied_search_chunks=copied_chunks_count,
        shared_blob_count=shared_count,
        shared_blob_refs_added=refs_added,
        shared_blob_bytes=shared_bytes,
    )
