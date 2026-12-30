"""PostgreSQL transactional write repository for the Company Kernel (TC-06).

This module is deliberately excluded from ``_STORE_READONLY_MODULES`` in
``scripts/check_architecture.py`` so ``agents/``, ``evaluation/``, and ``operations/``
cannot bypass ``kernel.commit_command`` to mutate company state directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg import errors as pg_errors
from psycopg.types.json import Jsonb
from psycopg.types.range import Range

from pgcompany.contracts.kernel import (
    ActorKind,
    CommandConflictError,
    CommandReceipt,
    CompanyNotWritableError,
    EdgeWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
    OutboxWrite,
    PathConflictError,
    ReservationConflictError,
    ReservationSpec,
    ScheduledEventWrite,
    StaleEpochError,
    VersionConflictError,
)
from pgcompany.store.sim_queue_repo import allocate_event_seqs as allocate_event_seqs


def lock_company_and_verify_epoch(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    allowed_states: Sequence[str],
) -> tuple[int, int]:
    """Lock the single ``companies`` row, verify lifecycle & fencing epoch.

    Returns ``(current_epoch, current_commit_seq)``.
    """
    cur.execute(
        """
        SELECT current_epoch, current_commit_seq, lifecycle_state
          FROM companies
         WHERE company_id = %s
           FOR UPDATE
        """,
        (company_id,),
    )
    row = cur.fetchone()
    if row is None:
        raise CompanyNotWritableError(f"Company {company_id} does not exist")

    current_epoch = int(row[0])
    current_commit_seq = int(row[1])
    lifecycle_state = str(row[2])

    if current_epoch != worker_epoch:
        raise StaleEpochError(company_id, worker_epoch, current_epoch)
    if lifecycle_state not in allowed_states:
        raise CompanyNotWritableError(
            f"Company {company_id} is in lifecycle_state={lifecycle_state!r} "
            f"(allowed: {tuple(allowed_states)})"
        )
    return current_epoch, current_commit_seq


def fetch_existing_receipt(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    command_id: str,
    payload_sha256: str,
) -> CommandReceipt | None:
    """Return prior ``CommandReceipt`` on matching retry; raise on digest mismatch."""
    cur.execute(
        """
        SELECT payload_sha256, status, commit_seq, error_code, result_json
          FROM command_receipts
         WHERE company_id = %s AND command_id = %s
        """,
        (company_id, command_id),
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
    raw_ordinals = result_json.get("event_ordinals", [])
    raw_versions = result_json.get("written_versions", {})
    return CommandReceipt(
        company_id=company_id,
        command_id=command_id,
        payload_sha256=stored_digest,
        status=row[1],
        commit_seq=int(row[2]) if row[2] is not None else None,
        error_code=str(row[3]) if row[3] is not None else None,
        event_ordinals=tuple(int(x) for x in raw_ordinals),
        written_versions={str(k): int(v) for k, v in raw_versions.items()},
        result=result_json,
        replayed=True,
    )


def lock_and_verify_expected_versions(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    expected_versions: dict[str, int],
) -> dict[str, int]:
    """Lock target live entity versions in strict lexicographical order and verify versions."""
    if not expected_versions:
        return {}

    ordered_ids = sorted(expected_versions.keys())
    cur.execute(
        """
        SELECT entity_id, version
          FROM entity_versions
         WHERE company_id = %s
           AND entity_id = ANY(%s)
           AND superseded_seq IS NULL
         ORDER BY entity_id ASC
           FOR UPDATE
        """,
        (company_id, ordered_ids),
    )
    actual_versions: dict[str, int] = {str(r[0]): int(r[1]) for r in cur.fetchall()}

    for entity_id in ordered_ids:
        expected = expected_versions[entity_id]
        actual = actual_versions.get(entity_id, 0)
        if actual != expected:
            raise VersionConflictError(entity_id, expected, actual)
    return actual_versions


def advance_commit_seq(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
) -> int:
    """Atomically increment ``companies.current_commit_seq`` guarded by ``current_epoch``."""
    cur.execute(
        """
        UPDATE companies
           SET current_commit_seq = current_commit_seq + 1,
               updated_at = now()
         WHERE company_id = %s
           AND current_epoch = %s
        RETURNING current_commit_seq
        """,
        (company_id, worker_epoch),
    )
    row = cur.fetchone()
    if row is None:
        raise StaleEpochError(company_id, worker_epoch, -1)
    return int(row[0])


def _split_chunks(body_text: str, chunk_size: int) -> list[tuple[int, int, str]]:
    if not body_text:
        return [(0, 0, "")]
    chunks: list[tuple[int, int, str]] = []
    total = len(body_text)
    start = 0
    while start < total:
        end = min(start + chunk_size, total)
        chunks.append((start, end, body_text[start:end]))
        start = end
    return chunks


def apply_entity_writes(
    cur: psycopg.Cursor[Any],
    *,
    command: KernelCommand,
    commit_seq: int,
) -> tuple[dict[str, int], list[OutboxWrite]]:
    """Insert new immutable entity versions, backfill prior superseded pointers & BM25 chunks.

    Enforces logical-delete consistency: when ``ew.is_deleted`` is True, prior ``search_chunks``
    are backfilled with ``superseded_seq/superseded_available_at`` and NO new chunks or
    ``search_embed`` outbox messages are created.
    """
    written_versions: dict[str, int] = {}
    auto_outbox: list[OutboxWrite] = []
    ordered_writes = sorted(command.entity_writes, key=lambda item: item.entity_id)

    for ew in ordered_writes:
        prev_ver = command.expected_versions[ew.entity_id]
        new_ver = prev_ver + 1
        written_versions[ew.entity_id] = new_ver

        if prev_ver > 0:
            cur.execute(
                """
                UPDATE entity_versions
                   SET superseded_seq = %s,
                       superseded_available_at = %s
                 WHERE company_id = %s
                   AND entity_id = %s
                   AND version = %s
                """,
                (commit_seq, ew.available_at, command.company_id, ew.entity_id, prev_ver),
            )
            cur.execute(
                """
                UPDATE search_chunks
                   SET superseded_seq = %s,
                       superseded_available_at = %s
                 WHERE company_id = %s
                   AND entity_id = %s
                   AND version = %s
                   AND superseded_seq IS NULL
                """,
                (commit_seq, ew.available_at, command.company_id, ew.entity_id, prev_ver),
            )

        try:
            cur.execute(
                """
                INSERT INTO entity_versions (
                    company_id, entity_id, version, entity_type, parent_entity_id,
                    commit_seq, occurred_at, available_at, effective_time,
                    acl_tokens, origin_kind, actor_id, actor_kind,
                    title, body_text, metadata_json, binary_sha256,
                    content_sha256, command_id, is_deleted
                ) VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s
                )
                """,
                (
                    command.company_id,
                    ew.entity_id,
                    new_ver,
                    ew.entity_type,
                    ew.parent_entity_id,
                    commit_seq,
                    command.occurred_at,
                    ew.available_at,
                    ew.effective_time,
                    list(ew.acl_tokens),
                    command.origin_kind,
                    command.actor_id,
                    command.actor_kind,
                    ew.title,
                    ew.body_text,
                    Jsonb(ew.metadata),
                    ew.binary_sha256,
                    ew.content_sha256(),
                    command.command_id,
                    ew.is_deleted,
                ),
            )
        except pg_errors.UniqueViolation as exc:
            constraint = getattr(exc.diag, "constraint_name", "") or ""
            if "lower" in constraint or "path" in constraint:
                raise PathConflictError(
                    f"Concurrent case-insensitive path conflict on entity {ew.entity_id!r}"
                ) from exc
            raise

        if not ew.is_deleted:
            chunks = _split_chunks(ew.body_text, ew.chunk_size_chars)
            for ordinal, (char_start, char_end, chunk_text) in enumerate(chunks):
                cur.execute(
                    """
                    INSERT INTO search_chunks (
                        company_id, entity_id, version, chunk_ordinal, entity_type,
                        parent_entity_id, parent_title, owner_actor_id,
                        commit_seq, available_at, acl_tokens,
                        char_start, char_end, title_text, chunk_text
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s,
                        %s, %s, %s, %s
                    )
                    """,
                    (
                        command.company_id,
                        ew.entity_id,
                        new_ver,
                        ordinal,
                        ew.entity_type,
                        ew.parent_entity_id,
                        ew.parent_title,
                        command.actor_id,
                        commit_seq,
                        ew.available_at,
                        list(ew.acl_tokens),
                        char_start,
                        char_end,
                        ew.title,
                        chunk_text,
                    ),
                )
            auto_outbox.append(
                OutboxWrite(
                    topic="search_embed",
                    dedup_key=f"{command.command_id}:search_embed:{ew.entity_id}:v{new_ver}",
                    payload={
                        "entity_id": ew.entity_id,
                        "version": new_ver,
                        "commit_seq": commit_seq,
                    },
                )
            )

    if ordered_writes:
        if not auto_outbox:
            # Pure logical-delete commit writes 0 new search_chunks; if no earlier chunks
            # remain NULL, align embed_seq with bm25_seq so deletes never deadlock watermarks.
            cur.execute(
                """
                INSERT INTO company_index_watermarks (
                    company_id, bm25_seq, embed_seq, updated_at
                )
                VALUES (
                    %s,
                    %s,
                    CASE WHEN EXISTS (
                        SELECT 1 FROM search_chunks
                         WHERE company_id = %s AND embedding IS NULL
                    ) THEN 0 ELSE %s END,
                    now()
                )
                ON CONFLICT (company_id)
                DO UPDATE SET
                    bm25_seq = GREATEST(
                        company_index_watermarks.bm25_seq, EXCLUDED.bm25_seq
                    ),
                    embed_seq = GREATEST(
                        company_index_watermarks.embed_seq,
                        CASE WHEN EXISTS (
                            SELECT 1 FROM search_chunks
                             WHERE company_id = %s AND embedding IS NULL
                        ) THEN company_index_watermarks.embed_seq
                          ELSE EXCLUDED.bm25_seq
                        END
                    ),
                    updated_at = now()
                """,
                (
                    command.company_id,
                    commit_seq,
                    command.company_id,
                    commit_seq,
                    command.company_id,
                ),
            )
        else:
            cur.execute(
                """
                INSERT INTO company_index_watermarks (
                    company_id, bm25_seq, embed_seq, updated_at
                )
                VALUES (%s, %s, 0, now())
                ON CONFLICT (company_id)
                DO UPDATE SET
                    bm25_seq = GREATEST(
                        company_index_watermarks.bm25_seq, EXCLUDED.bm25_seq
                    ),
                    updated_at = now()
                """,
                (command.company_id, commit_seq),
            )

    return written_versions, auto_outbox


def apply_edge_writes(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    commit_seq: int,
    edges: Sequence[EdgeWrite],
) -> None:
    for edge in edges:
        if edge.supersede_by_src_kind:
            cur.execute(
                """
                UPDATE entity_edges
                   SET superseded_seq = %s,
                       superseded_available_at = %s
                 WHERE company_id = %s
                   AND src_entity_id = %s
                   AND edge_kind = %s
                   AND superseded_seq IS NULL
                """,
                (
                    commit_seq,
                    edge.available_at,
                    company_id,
                    edge.src_entity_id,
                    edge.edge_kind,
                ),
            )
        elif edge.supersede_prior:
            cur.execute(
                """
                UPDATE entity_edges
                   SET superseded_seq = %s,
                       superseded_available_at = %s
                 WHERE company_id = %s
                   AND src_entity_id = %s
                   AND edge_kind = %s
                   AND dst_entity_id = %s
                   AND superseded_seq IS NULL
                """,
                (
                    commit_seq,
                    edge.available_at,
                    company_id,
                    edge.src_entity_id,
                    edge.edge_kind,
                    edge.dst_entity_id,
                ),
            )
        cur.execute(
            """
            INSERT INTO entity_edges (
                company_id, src_entity_id, edge_kind, dst_entity_id,
                commit_seq, available_at, is_active, metadata_json
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                company_id,
                edge.src_entity_id,
                edge.edge_kind,
                edge.dst_entity_id,
                commit_seq,
                edge.available_at,
                edge.is_active,
                Jsonb(edge.metadata),
            ),
        )


def apply_obligation_writes(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    commit_seq: int,
    obligations: Sequence[ObligationWrite],
) -> None:
    for ob in obligations:
        witness = commit_seq if ob.close_with_witness else None
        cur.execute(
            """
            INSERT INTO obligations (
                company_id, obligation_id, owner_id, requester_id, source_entity_id,
                obligation_kind, state, due_at, required_artifact,
                witness_commit_seq, cadence_json, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
            ON CONFLICT (company_id, obligation_id)
            DO UPDATE SET
                owner_id = EXCLUDED.owner_id,
                requester_id = EXCLUDED.requester_id,
                source_entity_id = EXCLUDED.source_entity_id,
                obligation_kind = EXCLUDED.obligation_kind,
                state = EXCLUDED.state,
                due_at = EXCLUDED.due_at,
                required_artifact = EXCLUDED.required_artifact,
                witness_commit_seq = COALESCE(
                    obligations.witness_commit_seq, EXCLUDED.witness_commit_seq
                ),
                cadence_json = EXCLUDED.cadence_json,
                updated_at = now()
            """,
            (
                company_id,
                ob.obligation_id,
                ob.owner_id,
                ob.requester_id,
                ob.source_entity_id,
                ob.obligation_kind,
                ob.state,
                ob.due_at,
                ob.required_artifact,
                witness,
                Jsonb(ob.cadence) if ob.cadence is not None else None,
            ),
        )


def insert_reservation_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    spec: ReservationSpec,
    commit_seq: int = 0,
) -> None:
    occupied = Range[datetime](spec.start_at, spec.end_at, bounds="[)")
    try:
        cur.execute(
            """
            INSERT INTO resource_reservations (
                reservation_id, company_id, resource_id, occupied_range,
                activity_kind, owner_event_id, is_active, created_commit_seq
            ) VALUES (%s, %s, %s, %s, %s, %s, TRUE, %s)
            """,
            (
                spec.reservation_id,
                company_id,
                spec.resource_id,
                occupied,
                spec.activity_kind,
                spec.owner_event_id,
                commit_seq,
            ),
        )
    except pg_errors.ExclusionViolation as exc:
        raise ReservationConflictError(
            f"Resource {spec.resource_id!r} already occupied during "
            f"[{spec.start_at.isoformat()}, {spec.end_at.isoformat()})"
        ) from exc


def deactivate_reservation_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    reservation_id: UUID,
    commit_seq: int | None = None,
) -> bool:
    cur.execute(
        """
        UPDATE resource_reservations
           SET is_active = FALSE,
               cancelled_commit_seq = COALESCE(%s, cancelled_commit_seq)
         WHERE company_id = %s
           AND reservation_id = %s
           AND is_active = TRUE
        """,
        (commit_seq, company_id, reservation_id),
    )
    return cur.rowcount > 0


def insert_events(
    cur: psycopg.Cursor[Any],
    *,
    command: KernelCommand,
    commit_seq: int,
    events: Sequence[EventSpec],
) -> tuple[int, ...]:
    ordinals: list[int] = []
    for ordinal, spec in enumerate(events):
        cur.execute(
            """
            INSERT INTO events (
                company_id, commit_seq, event_ordinal, event_type, command_id,
                actor_id, observed_seq, origin_kind, entity_refs,
                payload_json, occurred_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                command.company_id,
                commit_seq,
                ordinal,
                spec.event_type,
                command.command_id,
                command.actor_id,
                command.observed_seq,
                command.origin_kind,
                list(spec.entity_refs),
                Jsonb(spec.payload),
                command.occurred_at,
            ),
        )
        ordinals.append(ordinal)
    return tuple(ordinals)


def insert_action_ledger_row(
    cur: psycopg.Cursor[Any],
    *,
    command: KernelCommand,
    commit_seq: int,
    payload_sha256: str,
) -> None:
    cur.execute(
        """
        INSERT INTO action_ledger (
            company_id, actor_id, actor_kind, tool_name, action_status,
            is_measurable_act, command_id, commit_seq, at_sim_time,
            sim_cost_minutes, args_digest
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            command.company_id,
            command.actor_id,
            command.actor_kind,
            command.tool_name,
            command.status,
            command.is_measurable_act,
            command.command_id,
            commit_seq,
            command.occurred_at,
            command.sim_cost_minutes,
            payload_sha256,
        ),
    )


def insert_rejected_action_ledger_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
    actor_kind: ActorKind,
    tool_name: str,
    command_id: str,
    at_sim_time: datetime,
    args_digest: str,
    is_measurable_act: bool = True,
) -> None:
    """Record a rejected tool invocation with ``commit_seq = NULL`` (no company seq increment)."""
    cur.execute(
        """
        INSERT INTO action_ledger (
            company_id, actor_id, actor_kind, tool_name, action_status,
            is_measurable_act, command_id, commit_seq, at_sim_time,
            sim_cost_minutes, args_digest
        ) VALUES (%s, %s, %s, %s, 'rejected', %s, %s, NULL, %s, 0.0, %s)
        """,
        (
            company_id,
            actor_id,
            actor_kind,
            tool_name,
            is_measurable_act,
            command_id,
            at_sim_time,
            args_digest,
        ),
    )


def insert_scheduled_events(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    commit_seq: int,
    scheduled_events: Sequence[ScheduledEventWrite],
    reserved_seqs: Sequence[int] | None = None,
) -> None:
    """Enqueue future discrete-event completions atomically with the scheduling commit."""
    if not scheduled_events:
        return
    if reserved_seqs is None:
        seqs: Sequence[int] = allocate_event_seqs(
            cur, company_id=company_id, count=len(scheduled_events)
        )
    else:
        if len(reserved_seqs) != len(scheduled_events):
            raise ValueError("reserved_seqs length must match scheduled_events length")
        seqs = reserved_seqs

    for sev, reserved_seq in zip(scheduled_events, seqs, strict=True):
        cur.execute(
            """
            INSERT INTO sim_event_queue (
                company_id, scheduled_time, phase, reserved_seq,
                event_kind, actor_id, dedup_token, payload_json, status,
                created_commit_seq
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending', %s)
            """,
            (
                company_id,
                sev.scheduled_time,
                sev.phase,
                reserved_seq,
                sev.event_kind,
                sev.actor_id,
                sev.dedup_token,
                Jsonb(sev.payload),
                commit_seq,
            ),
        )


def complete_scheduled_events(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    dedup_tokens: Sequence[str],
    commit_seq: int | None = None,
) -> None:
    """Transition due ``sim_event_queue`` entries to ``done`` inside the delivery transaction.

    Returns ``None`` intentionally because callers may invoke this inside ``conn.pipeline()``,
    where ``cur.rowcount`` is not populated until pipeline sync.
    """
    if not dedup_tokens:
        return
    cur.execute(
        """
        UPDATE sim_event_queue
           SET status = 'done',
               completed_commit_seq = COALESCE(%s, completed_commit_seq)
         WHERE company_id = %s
           AND dedup_token = ANY(%s)
           AND status IN ('pending', 'in_flight')
        """,
        (commit_seq, company_id, list(dedup_tokens)),
    )


def insert_outbox_rows(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    commit_seq: int,
    messages: Sequence[OutboxWrite],
) -> None:
    for msg in messages:
        if msg.available_after is None:
            cur.execute(
                """
                INSERT INTO outbox (company_id, commit_seq, topic, dedup_key, payload_json)
                VALUES (%s, %s, %s, %s, %s)
                """,
                (company_id, commit_seq, msg.topic, msg.dedup_key, Jsonb(msg.payload)),
            )
        else:
            cur.execute(
                """
                INSERT INTO outbox (
                    company_id, commit_seq, topic, dedup_key, payload_json, available_after
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    company_id,
                    commit_seq,
                    msg.topic,
                    msg.dedup_key,
                    Jsonb(msg.payload),
                    msg.available_after,
                ),
            )


def insert_command_receipt(
    cur: psycopg.Cursor[Any],
    *,
    receipt: CommandReceipt,
) -> None:
    cur.execute(
        """
        INSERT INTO command_receipts (
            company_id, command_id, payload_sha256, status,
            commit_seq, error_code, result_json
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
        """,
        (
            receipt.company_id,
            receipt.command_id,
            receipt.payload_sha256,
            receipt.status,
            receipt.commit_seq,
            receipt.error_code,
            Jsonb(receipt.result),
        ),
    )
