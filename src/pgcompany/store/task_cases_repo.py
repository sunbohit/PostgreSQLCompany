"""Layer-4 Verification Metadata repository for ``task_cases`` (``FOR UPDATE SKIP LOCKED``).

Strict isolation invariants:
- Touches ONLY the Layer-4 evaluation metadata table ``task_cases`` — NEVER writes any
  Layer 1–3 enterprise state table (``companies``, ``entity_versions``, ``events``,
  ``obligations``, ``actor_memories``, etc.).
- Whitelisted ONLY for ``pgcompany.evaluation``; explicitly blocked from ``operations/``
  and ``Director`` / ``Inspector`` via ``R4-OPS-VIA-KERNEL`` and ``R11-DIRECTOR-NO-EVAL-SECRETS``.
- Enforces immutable ``input_sha256`` fingerprinting on resume so stale half-built items
  are NEVER silently reused when task inputs or prompt templates change.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from pgcompany.contracts.verification import TaskContract

TaskCaseStage = Literal["pending", "built", "verified", "failed", "dropped"]
FingerprintMismatchPolicy = Literal["reject", "reset"]

_VALID_STAGES: frozenset[str] = frozenset({"pending", "built", "verified", "failed", "dropped"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class TaskCaseRepositoryError(RuntimeError):
    """Base error for Layer-4 ``task_cases`` persistence and sharding."""


class InputFingerprintMismatchError(TaskCaseRepositoryError):
    """Raised when an existing ``task_cases`` row has a different ``input_sha256``."""

    def __init__(
        self,
        *,
        suite_id: UUID,
        case_index: int,
        existing_sha256: str,
        requested_sha256: str,
    ) -> None:
        self.suite_id = suite_id
        self.case_index = case_index
        self.existing_sha256 = existing_sha256
        self.requested_sha256 = requested_sha256
        super().__init__(
            f"task_cases({suite_id}, {case_index}) input_sha256 mismatch: "
            f"existing={existing_sha256[:12]} != requested={requested_sha256[:12]} "
            "(refusing to reuse stale checkpoint)"
        )


class TaskCaseClaimLostError(TaskCaseRepositoryError):
    """Raised when a worker attempts to checkpoint a row it no longer owns."""


@dataclass(frozen=True)
class TaskCaseEnqueueItem:
    """Single work item queued into ``task_cases`` for multi-worker sharding."""

    case_index: int
    company_id: UUID
    input_sha256: str
    initial_result_json: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if type(self.case_index) is not int or self.case_index < 0:
            raise ValueError(f"case_index must be a non-negative int, got {self.case_index!r}")
        if _SHA256_RE.fullmatch(self.input_sha256) is None:
            raise ValueError(f"input_sha256 must be 64-char lowercase hex: {self.input_sha256!r}")


@dataclass(frozen=True)
class TaskCaseRow:
    """Immutable snapshot of one row from ``task_cases``."""

    suite_id: UUID
    case_index: int
    company_id: UUID
    input_sha256: str
    stage: TaskCaseStage
    claimed_by: str | None
    claimed_at: datetime | None
    bundle_json: dict[str, Any] | None
    contract_json: dict[str, Any] | None
    result_json: dict[str, Any] | None
    approval_sha256: str | None


@dataclass(frozen=True)
class EnqueueSummary:
    """Exact counts returned by ``enqueue_task_cases()``."""

    inserted: int
    reused_unchanged: int
    reset_on_mismatch: int


def _as_stage(raw: str) -> TaskCaseStage:
    if raw == "pending":
        return "pending"
    if raw == "built":
        return "built"
    if raw == "verified":
        return "verified"
    if raw == "failed":
        return "failed"
    if raw == "dropped":
        return "dropped"
    raise TaskCaseRepositoryError(f"Unexpected task_cases.stage={raw!r}")


def _parse_row(raw: tuple[Any, ...]) -> TaskCaseRow:
    return TaskCaseRow(
        suite_id=UUID(str(raw[0])),
        case_index=int(raw[1]),
        company_id=UUID(str(raw[2])),
        input_sha256=str(raw[3]).strip(),
        stage=_as_stage(str(raw[4])),
        claimed_by=str(raw[5]) if raw[5] is not None else None,
        claimed_at=raw[6],
        bundle_json=dict(raw[7]) if isinstance(raw[7], Mapping) else None,
        contract_json=dict(raw[8]) if isinstance(raw[8], Mapping) else None,
        result_json=dict(raw[9]) if isinstance(raw[9], Mapping) else None,
        approval_sha256=str(raw[10]).strip() if raw[10] is not None else None,
    )


def enqueue_task_cases(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    items: Sequence[TaskCaseEnqueueItem],
    on_fingerprint_mismatch: FingerprintMismatchPolicy = "reject",
) -> EnqueueSummary:
    """Idempotently enqueue suite items into ``task_cases`` with ``input_sha256`` verification."""
    if on_fingerprint_mismatch not in ("reject", "reset"):
        raise ValueError(f"Unsupported on_fingerprint_mismatch={on_fingerprint_mismatch!r}")
    if not items:
        return EnqueueSummary(inserted=0, reused_unchanged=0, reset_on_mismatch=0)

    seen_indices: set[int] = set()
    for item in items:
        if item.case_index in seen_indices:
            raise ValueError(f"Duplicate case_index={item.case_index} in enqueue_task_cases()")
        seen_indices.add(item.case_index)

    inserted = 0
    reused = 0
    reset_count = 0

    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            SELECT case_index, company_id, input_sha256
              FROM task_cases
             WHERE suite_id = %s
               AND case_index = ANY(%s::int4[])
             FOR UPDATE
            """,
            (suite_id, sorted(seen_indices)),
        )
        existing: dict[int, tuple[UUID, str]] = {
            int(r[0]): (UUID(str(r[1])), str(r[2]).strip()) for r in cur.fetchall()
        }

        for item in sorted(items, key=lambda x: x.case_index):
            prev = existing.get(item.case_index)
            if prev is None:
                cur.execute(
                    """
                    INSERT INTO task_cases (
                        suite_id, case_index, company_id, input_sha256, stage, result_json
                    ) VALUES (%s, %s, %s, %s, 'pending', %s)
                    """,
                    (
                        suite_id,
                        item.case_index,
                        item.company_id,
                        item.input_sha256,
                        Jsonb(item.initial_result_json)
                        if item.initial_result_json is not None
                        else None,
                    ),
                )
                inserted += 1
            else:
                prev_cid, prev_sha = prev
                if prev_sha == item.input_sha256 and prev_cid == item.company_id:
                    reused += 1
                elif on_fingerprint_mismatch == "reject":
                    raise InputFingerprintMismatchError(
                        suite_id=suite_id,
                        case_index=item.case_index,
                        existing_sha256=prev_sha,
                        requested_sha256=item.input_sha256,
                    )
                else:
                    cur.execute(
                        """
                        UPDATE task_cases
                           SET company_id = %s,
                               input_sha256 = %s,
                               stage = 'pending',
                               claimed_by = NULL,
                               claimed_at = NULL,
                               bundle_json = NULL,
                               contract_json = NULL,
                               result_json = %s,
                               approval_sha256 = NULL
                         WHERE suite_id = %s AND case_index = %s
                        """,
                        (
                            item.company_id,
                            item.input_sha256,
                            Jsonb(item.initial_result_json)
                            if item.initial_result_json is not None
                            else None,
                            suite_id,
                            item.case_index,
                        ),
                    )
                    reset_count += 1

    return EnqueueSummary(
        inserted=inserted,
        reused_unchanged=reused,
        reset_on_mismatch=reset_count,
    )


def claim_next_task_cases(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    worker_id: str,
    batch_size: int = 1,
    lease_timeout_seconds: float = 300.0,
    claimable_stages: Sequence[TaskCaseStage] = ("pending", "built"),
) -> tuple[TaskCaseRow, ...]:
    """Atomically claim up to ``batch_size`` unfinished items via ``FOR UPDATE SKIP LOCKED``."""
    if not worker_id.strip():
        raise ValueError("worker_id must be non-empty")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    if (
        isinstance(lease_timeout_seconds, bool)
        or not isinstance(lease_timeout_seconds, (int, float))
        or not math.isfinite(float(lease_timeout_seconds))
        or float(lease_timeout_seconds) < 0.0
    ):
        raise ValueError(
            f"lease_timeout_seconds must be a finite float >= 0.0, got {lease_timeout_seconds!r}"
        )
    stages_list = [s for s in claimable_stages if s in ("pending", "built")]
    if not stages_list:
        raise ValueError("claimable_stages must include 'pending' and/or 'built'")

    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            WITH picked AS (
                SELECT suite_id, case_index
                  FROM task_cases
                 WHERE suite_id = %s
                   AND stage = ANY(%s::text[])
                   AND (
                       claimed_by IS NULL
                       OR claimed_at IS NULL
                       OR claimed_at <= now() - make_interval(secs => %s)
                   )
                 ORDER BY case_index ASC
                 LIMIT %s
                 FOR UPDATE SKIP LOCKED
            )
            UPDATE task_cases tc
               SET claimed_by = %s,
                   claimed_at = now()
              FROM picked
             WHERE tc.suite_id = picked.suite_id
               AND tc.case_index = picked.case_index
            RETURNING tc.suite_id, tc.case_index, tc.company_id, tc.input_sha256, tc.stage,
                      tc.claimed_by, tc.claimed_at, tc.bundle_json, tc.contract_json,
                      tc.result_json, tc.approval_sha256
            """,
            (
                suite_id,
                stages_list,
                float(lease_timeout_seconds),
                batch_size,
                worker_id.strip(),
            ),
        )
        rows = [_parse_row(r) for r in cur.fetchall()]
    rows.sort(key=lambda r: r.case_index)
    return tuple(rows)


def save_task_case_checkpoint(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    case_index: int,
    worker_id: str,
    expected_input_sha256: str,
    stage: TaskCaseStage,
    bundle_json: Mapping[str, Any] | None = None,
    contract_json: Mapping[str, Any] | None = None,
    result_json: Mapping[str, Any] | None = None,
    release_claim: bool = True,
) -> TaskCaseRow:
    """Persist a fenced checkpoint for a claimed ``task_cases`` row."""
    if stage not in _VALID_STAGES:
        raise ValueError(f"Unsupported stage={stage!r}")
    if _SHA256_RE.fullmatch(expected_input_sha256) is None:
        raise ValueError("expected_input_sha256 must be 64-char lowercase hex")

    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            SELECT input_sha256, claimed_by
              FROM task_cases
             WHERE suite_id = %s AND case_index = %s
             FOR UPDATE
            """,
            (suite_id, case_index),
        )
        existing = cur.fetchone()
        if existing is None:
            raise TaskCaseRepositoryError(f"task_cases({suite_id}, {case_index}) does not exist")
        db_sha = str(existing[0]).strip()
        db_owner = str(existing[1]) if existing[1] is not None else None
        if db_sha != expected_input_sha256:
            raise InputFingerprintMismatchError(
                suite_id=suite_id,
                case_index=case_index,
                existing_sha256=db_sha,
                requested_sha256=expected_input_sha256,
            )
        if db_owner != worker_id.strip():
            raise TaskCaseClaimLostError(
                f"Worker {worker_id!r} lost claim on ({suite_id}, {case_index}); "
                f"current owner is {db_owner!r}"
            )

        cur.execute(
            """
            UPDATE task_cases
               SET stage = %s,
                   bundle_json = COALESCE(%s, bundle_json),
                   contract_json = COALESCE(%s, contract_json),
                   result_json = COALESCE(%s, result_json),
                   claimed_by = CASE WHEN %s THEN NULL ELSE claimed_by END,
                   claimed_at = CASE WHEN %s THEN NULL ELSE claimed_at END
             WHERE suite_id = %s AND case_index = %s
            RETURNING suite_id, case_index, company_id, input_sha256, stage,
                      claimed_by, claimed_at, bundle_json, contract_json,
                      result_json, approval_sha256
            """,
            (
                stage,
                Jsonb(dict(bundle_json)) if bundle_json is not None else None,
                Jsonb(dict(contract_json)) if contract_json is not None else None,
                Jsonb(dict(result_json)) if result_json is not None else None,
                release_claim,
                release_claim,
                suite_id,
                case_index,
            ),
        )
        updated = cur.fetchone()
        if updated is None:
            raise TaskCaseRepositoryError(
                f"Failed to persist checkpoint for task_cases({suite_id}, {case_index})"
            )
        return _parse_row(updated)


def release_worker_claims(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    worker_id: str,
) -> int:
    """Release all active leases held by ``worker_id`` (e.g. graceful shutdown or test kill)."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            UPDATE task_cases
               SET claimed_by = NULL,
                   claimed_at = NULL
             WHERE suite_id = %s
               AND claimed_by = %s
               AND stage IN ('pending', 'built')
            """,
            (suite_id, worker_id.strip()),
        )
        return int(cur.rowcount)


def release_specific_claims(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    worker_id: str,
    case_indices: Sequence[int],
) -> int:
    """Release leases held by ``worker_id`` ONLY for the specified ``case_indices``."""
    idx_list = sorted({int(i) for i in case_indices})
    if not idx_list:
        return 0
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            UPDATE task_cases
               SET claimed_by = NULL,
                   claimed_at = NULL
             WHERE suite_id = %s
               AND claimed_by = %s
               AND case_index = ANY(%s::int4[])
               AND stage IN ('pending', 'built')
            """,
            (suite_id, worker_id.strip(), idx_list),
        )
        return int(cur.rowcount)


def set_task_case_approval(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    case_index: int,
    approval_sha256: str,
    expected_task_id: str | None = None,
) -> TaskCaseRow:
    """Bind content-addressed ``approval_sha256`` to a ``stage='verified'`` ``task_cases`` row.

    Locks the row ``FOR UPDATE``, verifies ``stage == 'verified'`` and that the stored
    ``contract_json`` canonical ``content_sha256()`` matches ``approval_sha256`` (preventing
    TOCTOU and cross-task/dropped-row approval), and relies on PostgreSQL trigger
    ``trg_task_cases_invalidate_approval`` to clear approval on any later content mutation.
    """
    if _SHA256_RE.fullmatch(approval_sha256) is None:
        raise ValueError(f"approval_sha256 must be 64-char lowercase hex: {approval_sha256!r}")
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            SELECT stage, contract_json
              FROM task_cases
             WHERE suite_id = %s AND case_index = %s
             FOR UPDATE
            """,
            (suite_id, case_index),
        )
        row = cur.fetchone()
        if row is None:
            raise TaskCaseRepositoryError(
                f"Cannot approve task_cases({suite_id}, {case_index}): row does not exist"
            )
        db_stage = str(row[0])
        if db_stage != "verified":
            raise TaskCaseRepositoryError(
                f"Cannot approve task_cases({suite_id}, {case_index}): "
                f"stage={db_stage!r} (only stage='verified' may be approved)"
            )
        raw_contract = row[1]
        if not isinstance(raw_contract, Mapping):
            raise TaskCaseRepositoryError(
                f"Cannot approve task_cases({suite_id}, {case_index}): contract_json is missing"
            )
        try:
            db_contract = TaskContract.from_dict(raw_contract)
        except Exception as exc:
            raise TaskCaseRepositoryError(
                f"Cannot approve task_cases({suite_id}, {case_index}): "
                f"invalid stored contract_json: {exc}"
            ) from exc
        if expected_task_id is not None and db_contract.task_id != expected_task_id:
            raise TaskCaseRepositoryError(
                f"Cannot approve task_cases({suite_id}, {case_index}): "
                f"DB task_id={db_contract.task_id!r} != expected {expected_task_id!r}"
            )
        db_sha = db_contract.content_sha256()
        if db_sha != approval_sha256:
            raise TaskCaseRepositoryError(
                f"Cannot approve task_cases({suite_id}, {case_index}): "
                f"DB contract content_sha256={db_sha[:12]} != requested {approval_sha256[:12]}"
            )
        cur.execute(
            """
            UPDATE task_cases
               SET approval_sha256 = %s
             WHERE suite_id = %s
               AND case_index = %s
               AND stage = 'verified'
            RETURNING suite_id, case_index, company_id, input_sha256, stage,
                      claimed_by, claimed_at, bundle_json, contract_json,
                      result_json, approval_sha256
            """,
            (approval_sha256, suite_id, case_index),
        )
        updated = cur.fetchone()
        if updated is None:
            raise TaskCaseRepositoryError(
                f"Cannot approve task_cases({suite_id}, {case_index}): concurrent state change"
            )
        return _parse_row(updated)


def append_task_case_result_list_entry(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    case_index: int,
    list_key: str,
    entry: Mapping[str, Any],
    unique_id_field: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Atomically append an immutable entry to ``result_json[list_key]`` under ``FOR UPDATE``."""
    if not list_key.strip():
        raise ValueError("list_key must be non-empty")
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            SELECT result_json
              FROM task_cases
             WHERE suite_id = %s AND case_index = %s
             FOR UPDATE
            """,
            (suite_id, case_index),
        )
        row = cur.fetchone()
        if row is None:
            raise TaskCaseRepositoryError(f"task_cases({suite_id}, {case_index}) does not exist")
        cur_res: dict[str, Any] = dict(row[0]) if isinstance(row[0], Mapping) else {}
        raw_list = cur_res.get(list_key)
        items: list[dict[str, Any]] = (
            [dict(it) for it in raw_list if isinstance(it, Mapping)]
            if isinstance(raw_list, list)
            else []
        )
        if unique_id_field is not None:
            new_id = entry.get(unique_id_field)
            if new_id is not None and any(it.get(unique_id_field) == new_id for it in items):
                raise ValueError(
                    f"Duplicate {unique_id_field}={new_id!r} in task_cases"
                    f"({suite_id}, {case_index}).result_json[{list_key!r}]"
                )
        stamped = dict(entry)
        stamped["revision_index"] = len(items)
        items.append(stamped)
        cur_res[list_key] = items
        cur.execute(
            """
            UPDATE task_cases
               SET result_json = %s
             WHERE suite_id = %s AND case_index = %s
            """,
            (Jsonb(cur_res), suite_id, case_index),
        )
    return tuple(items)


def update_task_case_result_json(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    case_index: int,
    result_json: Mapping[str, Any],
) -> TaskCaseRow:
    """Update ONLY ``result_json`` on a ``task_cases`` row (never alters bundle/contract)."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            UPDATE task_cases
               SET result_json = %s
             WHERE suite_id = %s AND case_index = %s
            RETURNING suite_id, case_index, company_id, input_sha256, stage,
                      claimed_by, claimed_at, bundle_json, contract_json,
                      result_json, approval_sha256
            """,
            (Jsonb(dict(result_json)), suite_id, case_index),
        )
        updated = cur.fetchone()
        if updated is None:
            raise TaskCaseRepositoryError(f"task_cases({suite_id}, {case_index}) does not exist")
        return _parse_row(updated)


@dataclass(frozen=True)
class VerifiedTaskSupplySummary:
    """Read-only ``T1``/``T2`` task supply and independent evidence-cluster summary."""

    verified_tasks: int
    unique_evidence_clusters: int
    missing_cluster_id_tasks: int
    low_shortcut_tasks: int
    non_low_realism_tasks: int
    paired_twin_tasks: int
    by_task_kind: dict[str, int]


def fetch_company_verified_task_supply_on_cursor(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    suite_id: UUID | None = None,
) -> VerifiedTaskSupplySummary:
    """Read ``T1``/``T2`` verified task counts & independent evidence clusters on caller cursor."""
    cur.execute(
        """
        SELECT COUNT(*)::int AS verified_tasks,
               COUNT(
                   DISTINCT NULLIF(
                       btrim(
                           result_json->'quality_facets'->'grounding_depth'->>'evidence_cluster_id'
                       ),
                       ''
                   )
               )::int AS unique_clusters,
               COUNT(*) FILTER (
                   WHERE NULLIF(
                       btrim(
                           result_json->'quality_facets'->'grounding_depth'->>'evidence_cluster_id'
                       ),
                       ''
                   ) IS NULL
               )::int AS missing_cluster_id_tasks,
               COUNT(*) FILTER (
                   WHERE (result_json->'quality_facets'->'shortcut_resistance'->>'shortcut_risk')
                         = 'low'
               )::int AS low_shortcut,
               COUNT(*) FILTER (
                   WHERE (result_json->'quality_facets'->'realism_audit'->>'realism_band')
                         IN ('high', 'medium')
               )::int AS non_low_realism,
               COUNT(*) FILTER (
                   WHERE LOWER(
                       btrim(
                           COALESCE(
                               result_json->'quality_facets'->'discriminability_and_balance'
                               ->>'has_counterfactual_twin',
                               ''
                           )
                       )
                   ) = 'true'
               )::int AS paired_twins
          FROM task_cases
         WHERE company_id = %s
           AND stage = 'verified'
           AND (%s::uuid IS NULL OR suite_id = %s::uuid)
        """,
        (company_id, suite_id, suite_id),
    )
    row = cur.fetchone()
    cur.execute(
        """
        SELECT COALESCE(contract_json->>'task_kind', 'unknown') AS tk,
               COUNT(*)::int AS cnt
          FROM task_cases
         WHERE company_id = %s
           AND stage = 'verified'
           AND (%s::uuid IS NULL OR suite_id = %s::uuid)
         GROUP BY tk
         ORDER BY tk ASC
        """,
        (company_id, suite_id, suite_id),
    )
    by_kind = {str(r[0]): int(r[1]) for r in cur.fetchall()}
    if row is None:
        return VerifiedTaskSupplySummary(0, 0, 0, 0, 0, 0, by_kind)
    return VerifiedTaskSupplySummary(
        verified_tasks=int(row[0]),
        unique_evidence_clusters=int(row[1]),
        missing_cluster_id_tasks=int(row[2]),
        low_shortcut_tasks=int(row[3]),
        non_low_realism_tasks=int(row[4]),
        paired_twin_tasks=int(row[5]),
        by_task_kind=by_kind,
    )


def fetch_task_case(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    case_index: int,
) -> TaskCaseRow | None:
    """Read one ``task_cases`` row inside a ``READ ONLY`` transaction."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        cur.execute(
            """
            SELECT suite_id, case_index, company_id, input_sha256, stage,
                   claimed_by, claimed_at, bundle_json, contract_json,
                   result_json, approval_sha256
              FROM task_cases
             WHERE suite_id = %s AND case_index = %s
            """,
            (suite_id, case_index),
        )
        row = cur.fetchone()
        return _parse_row(row) if row is not None else None


def list_suite_cases(
    conn: psycopg.Connection[Any],
    suite_id: UUID,
) -> tuple[TaskCaseRow, ...]:
    """Read all ``task_cases`` rows for ``suite_id`` ordered by ``case_index ASC``."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        cur.execute(
            """
            SELECT suite_id, case_index, company_id, input_sha256, stage,
                   claimed_by, claimed_at, bundle_json, contract_json,
                   result_json, approval_sha256
              FROM task_cases
             WHERE suite_id = %s
             ORDER BY case_index ASC
            """,
            (suite_id,),
        )
        return tuple(_parse_row(r) for r in cur.fetchall())


def purge_suite_cases(conn: psycopg.Connection[Any], suite_id: UUID) -> int:
    """Delete all ``task_cases`` rows belonging to ``suite_id`` (test/suite cleanup)."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM task_cases WHERE suite_id = %s", (suite_id,))
        return int(cur.rowcount)


__all__ = [
    "EnqueueSummary",
    "FingerprintMismatchPolicy",
    "InputFingerprintMismatchError",
    "TaskCaseClaimLostError",
    "TaskCaseEnqueueItem",
    "TaskCaseRepositoryError",
    "TaskCaseRow",
    "TaskCaseStage",
    "VerifiedTaskSupplySummary",
    "append_task_case_result_list_entry",
    "claim_next_task_cases",
    "enqueue_task_cases",
    "fetch_company_verified_task_supply_on_cursor",
    "fetch_task_case",
    "list_suite_cases",
    "purge_suite_cases",
    "release_specific_claims",
    "release_worker_claims",
    "save_task_case_checkpoint",
    "set_task_case_approval",
    "update_task_case_result_json",
]
