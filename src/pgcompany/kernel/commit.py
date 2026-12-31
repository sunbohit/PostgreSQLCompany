"""Five-in-one ACID Company Kernel commit pipeline (TC-06).

Executes inside a single short PostgreSQL transaction (< 5 ms target):
1. Locks the target ``companies`` row, enforces ``current_epoch == worker_epoch`` fencing,
   and verifies writable ``lifecycle_state``.
2. Enforces ``command_id`` idempotency via ``command_receipts`` (same digest -> replay
   without bumping ``commit_seq`` or writing duplicate outbox; changed digest -> conflict).
3. Enforces multi-entity optimistic locking on ``expected_versions`` (locking rows in
   strict lexicographical ``entity_id`` order to prevent deadlocks).
4. Atomically writes ``entity_versions`` (backfilling prior ``superseded_*`` on both
   ``entity_versions`` and ``search_chunks``), ``entity_edges``, ``resource_reservations``,
   ``obligations``, ``events`` (1..N), ``action_ledger``, ``outbox``, and ``command_receipts``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import (
    CommandReceipt,
    KernelCommand,
)
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.kernel.acl import (
    invalidate_revoked_entity_memories,
    record_group_membership,
    revoke_actor_acl,
)
from pgcompany.kernel.reservations import cancel_reservations, reserve_resources
from pgcompany.store import _control_repo, kernel_repo, overlay_adapter

DEFAULT_WRITABLE_STATES: tuple[str, ...] = ("running", "initializing")


def commit_command(
    conn: psycopg.Connection[Any],
    command: KernelCommand,
    *,
    branch: BranchScope | None = None,
    allowed_lifecycle_states: Sequence[str] = DEFAULT_WRITABLE_STATES,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    extra_result: dict[str, Any] | None = None,
    _before_commit_hook: Callable[[], None] | None = None,
) -> CommandReceipt:
    """Atomically validate and commit a ``KernelCommand`` in a single PostgreSQL transaction."""
    if branch is not None and branch.is_isolated:
        return overlay_adapter.commit_branch_command(
            conn,
            command,
            branch=branch,
            memory_revocation_mode=memory_revocation_mode,
            extra_result=extra_result,
            _before_commit_hook=_before_commit_hook,
        )

    payload_digest = command.payload_sha256()

    with conn.transaction(), conn.cursor() as cur:
        # 1. Lock company row + verify storage-level fencing epoch & lifecycle
        kernel_repo.lock_company_and_verify_epoch(
            cur,
            company_id=command.company_id,
            worker_epoch=command.worker_epoch,
            allowed_states=allowed_lifecycle_states,
        )

        # 2. Idempotency check BEFORE advancing commit_seq (zero sequence gaps on retry)
        existing = kernel_repo.fetch_existing_receipt(
            cur,
            company_id=command.company_id,
            command_id=command.command_id,
            payload_sha256=payload_digest,
        )
        if existing is not None:
            return existing

        # 3. Multi-entity optimistic lock check in deterministic lexicographical order
        kernel_repo.lock_and_verify_expected_versions(
            cur,
            company_id=command.company_id,
            expected_versions=command.expected_versions,
        )

        # 4. Advance per-company monotonic commit_seq guarded by current_epoch
        commit_seq = kernel_repo.advance_commit_seq(
            cur,
            company_id=command.company_id,
            worker_epoch=command.worker_epoch,
        )

        # 5. Atomic multi-table writes (entity_versions + search_chunks + group_memberships +
        #    write-time memory invalidation + reservations + edges + obligations + events +
        #    action_ledger + outbox + command_receipts)
        written_versions, auto_outbox = kernel_repo.apply_entity_writes(
            cur,
            command=command,
            commit_seq=commit_seq,
        )
        # Apply group_membership_writes BEFORE entity-level memory invalidation (and additions
        # before removals) so principal_token_sets reflects the post-command membership before
        # strict_revoke checks whether an actor lost access to any updated entity.
        ordered_gmws = sorted(command.group_membership_writes, key=lambda g: not g.is_active)
        for gmw in ordered_gmws:
            record_group_membership(
                cur,
                company_id=command.company_id,
                group_id=gmw.group_id,
                member_id=gmw.member_id,
                member_kind=gmw.member_kind,
                commit_seq=commit_seq,
                available_at=gmw.available_at,
                is_active=gmw.is_active,
                role_in_group=gmw.role_in_group,
                memory_revocation_mode=memory_revocation_mode,
            )
        for revoked_aid in command.revoked_actor_ids:
            revoke_actor_acl(
                cur,
                company_id=command.company_id,
                actor_id=revoked_aid,
                commit_seq=commit_seq,
                effective_at=command.occurred_at,
                memory_revocation_mode=memory_revocation_mode,
            )
        # Write-time revocation invalidation: in strict_revoke mode, atomically invalidate
        # subjective memories of actors who lost access to an updated/deleted entity.
        if memory_revocation_mode == "strict_revoke":
            for ew in command.entity_writes:
                if command.expected_versions[ew.entity_id] > 0:
                    invalidate_revoked_entity_memories(
                        cur,
                        company_id=command.company_id,
                        entity_id=ew.entity_id,
                        new_acl_tokens=ew.acl_tokens,
                        is_deleted=ew.is_deleted,
                        commit_seq=commit_seq,
                        effective_at=ew.available_at,
                    )
        cancelled_reservation_count = 0
        if command.cancel_reservation_ids:
            cancelled_reservation_count = cancel_reservations(
                cur,
                company_id=command.company_id,
                reservation_ids=command.cancel_reservation_ids,
                commit_seq=commit_seq,
            )
        if command.reservations:
            reserve_resources(
                cur,
                company_id=command.company_id,
                reservations=command.reservations,
                commit_seq=commit_seq,
            )

        # Pipeline pure-append tail writes into a single protocol round-trip
        all_outbox = [*auto_outbox, *command.outbox_writes]
        event_ordinals = tuple(range(len(command.events)))
        written_obligation_ids = sorted({ob.obligation_id for ob in command.obligation_writes})
        result_payload: dict[str, Any] = {
            "commit_seq": commit_seq,
            "event_ordinals": list(event_ordinals),
            "written_versions": written_versions,
            "written_obligation_ids": written_obligation_ids,
            "outbox_count": len(all_outbox),
            **(
                {"cancelled_reservation_count": cancelled_reservation_count}
                if command.cancel_reservation_ids
                else {}
            ),
            **(extra_result or {}),
        }
        receipt = CommandReceipt(
            company_id=command.company_id,
            command_id=command.command_id,
            payload_sha256=payload_digest,
            status=command.status,
            commit_seq=commit_seq,
            error_code=None,
            event_ordinals=event_ordinals,
            written_versions=written_versions,
            result=result_payload,
            replayed=False,
        )
        scheduled_event_seqs: tuple[int, ...] = ()
        if command.scheduled_events:
            scheduled_event_seqs = kernel_repo.allocate_event_seqs(
                cur,
                company_id=command.company_id,
                count=len(command.scheduled_events),
            )

        with conn.pipeline():
            kernel_repo.apply_edge_writes(
                cur,
                company_id=command.company_id,
                commit_seq=commit_seq,
                edges=command.edge_writes,
            )
            kernel_repo.apply_obligation_writes(
                cur,
                company_id=command.company_id,
                commit_seq=commit_seq,
                obligations=command.obligation_writes,
            )
            if command.scheduled_events:
                kernel_repo.insert_scheduled_events(
                    cur,
                    company_id=command.company_id,
                    commit_seq=commit_seq,
                    scheduled_events=command.scheduled_events,
                    reserved_seqs=scheduled_event_seqs,
                )
            if command.complete_scheduled_dedup_tokens:
                kernel_repo.complete_scheduled_events(
                    cur,
                    company_id=command.company_id,
                    dedup_tokens=command.complete_scheduled_dedup_tokens,
                    commit_seq=commit_seq,
                )
            if command.intervention_write is not None:
                _control_repo.insert_control_intervention_row(
                    cur,
                    company_id=command.company_id,
                    observed_seq=command.observed_seq,
                    commit_seq=commit_seq,
                    at_sim_time=command.occurred_at,
                    write=command.intervention_write,
                )
            if command.config_patch:
                _control_repo.merge_company_config_json(
                    cur,
                    company_id=command.company_id,
                    worker_epoch=command.worker_epoch,
                    config_patch=command.config_patch,
                )
            kernel_repo.insert_events(
                cur,
                command=command,
                commit_seq=commit_seq,
                events=command.events,
            )
            kernel_repo.insert_action_ledger_row(
                cur,
                command=command,
                commit_seq=commit_seq,
                payload_sha256=payload_digest,
            )
            kernel_repo.insert_outbox_rows(
                cur,
                company_id=command.company_id,
                commit_seq=commit_seq,
                messages=all_outbox,
            )
            kernel_repo.insert_command_receipt(cur, receipt=receipt)

        if _before_commit_hook is not None:
            _before_commit_hook()

        return receipt
