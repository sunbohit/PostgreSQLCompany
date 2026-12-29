"""Deterministic ``< 1 ms`` tool compiler and transaction executor (TC-08).

Executes every Agent tool call through a strict, zero-LLM three-step pipeline:
1. Short ``SET LOCAL TRANSACTION READ ONLY`` pre-check transaction:
   - Loads trusted world metadata and trusted ``ActorIdentity`` from PostgreSQL.
   - Rejects forbidden raw CRUD tools, unknown tools, and unauthorized tools.
   - Resolves layered ``ToolShellProfile`` aliases and strips all spoofable system keys.
   - Runs ``DomainPack.compile_tool(ctx, canonical_name, clean_args)`` inside the read-only
     transaction (PG engine physically prevents any unguarded write during compilation).
2. Trusted-context invariant audit on any compiled ``KernelCommand`` (a DomainPack cannot
   forge ``actor_id``, ``actor_kind``, ``occurred_at``, ``origin_kind``, or ``worker_epoch``).
3. Dispatches:
   - Pure reads -> returns ``ToolExecutionReceipt(status='committed', commit_seq=None)``.
   - Business rejections (compile-time or ``VersionConflictError`` /
     ``ReservationConflictError``) -> records an audit row in ``action_ledger``
     (``action_status='rejected', commit_seq=NULL``) inside an independent short write
     transaction without ever advancing ``worlds.current_commit_seq``.
   - Valid writes / long actions -> delegates to ``kernel.commit.commit_command()``.
   - Infrastructure / fencing / tampering errors (``StaleEpochError``,
     ``WorldNotWritableError``, ``CommandConflictError``, ``AuthorizationUnavailableError``,
     ``UnsupportedBranchError``) propagate unmasked (never disguised as business rejections).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, cast
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import (
    ActorKind,
    KernelCommand,
    ObligationKind,
    ObligationState,
    OriginKind,
    ReservationConflictError,
    StaleEpochError,
    UnsupportedBranchError,
    VersionConflictError,
    WorldNotWritableError,
)
from pgcompany.contracts.observation import (
    NEUTRAL_UNAVAILABLE_MESSAGE,
    AccessDeniedError,
    MemoryRevocationMode,
    ObservedRecord,
)
from pgcompany.contracts.tools import (
    ERR_FORBIDDEN_CRUD_TOOL,
    ERR_RESERVATION_CONFLICT,
    ERR_UNAUTHORIZED_TOOL,
    ERR_UNKNOWN_TOOL,
    ERR_VERSION_CONFLICT,
    ActorIdentity,
    AuthorizedEntityHead,
    CompiledToolAction,
    GroupInfo,
    GroupKind,
    ObligationSnapshot,
    RecipientCandidate,
    RecipientResolution,
    ToolCallRequest,
    ToolExecutionReceipt,
    ToolShellProfile,
    is_forbidden_crud_tool_name,
)
from pgcompany.kernel.acl import INTERNAL_TOKEN_KEY, freeze_mail_group_recipient_tokens
from pgcompany.kernel.commit import DEFAULT_WRITABLE_STATES, commit_command
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.simulation.observe import read_entity_as
from pgcompany.store import kernel_repo, tool_queries


class KernelCompileContext:
    """Read-only implementation of ``ToolCompileContext`` backed by a PostgreSQL cursor."""

    def __init__(
        self,
        *,
        conn: psycopg.Connection[Any],
        cur: psycopg.Cursor[Any],
        request: ToolCallRequest,
        actor: ActorIdentity,
        branch: BranchScope | None,
    ) -> None:
        self._conn = conn
        self._cur = cur
        self._request = request
        self._actor = actor
        self._branch = branch

    @property
    def world_id(self) -> UUID:
        return self._request.world_id

    @property
    def command_id(self) -> str:
        return self._request.command_id

    @property
    def worker_epoch(self) -> int:
        return self._request.worker_epoch

    @property
    def actor(self) -> ActorIdentity:
        return self._actor

    @property
    def observed_seq(self) -> int:
        return self._request.observed_seq

    @property
    def as_of(self) -> datetime:
        return self._request.as_of

    @property
    def origin_kind(self) -> OriginKind:
        return self._request.origin_kind

    def resolve_recipient(self, ref: str) -> RecipientResolution:
        rows = tool_queries.resolve_recipient_rows(self._cur, world_id=self.world_id, ref=ref)
        if not rows:
            return RecipientResolution(status="not_found", query=ref)
        if len(rows) > 1:
            return RecipientResolution(status="ambiguous", query=ref, ambiguous_count=len(rows))
        target_id, target_kind, display_name, actor_kind = rows[0]
        return RecipientResolution(
            status="resolved",
            query=ref,
            candidate=RecipientCandidate(
                target_id=target_id,
                target_kind=cast(Any, target_kind),
                display_name=display_name,
                actor_kind=cast(ActorKind | None, actor_kind),
            ),
        )

    def read_authorized_entity(self, entity_id: str) -> ObservedRecord | None:
        try:
            return read_entity_as(
                self._conn,
                world_id=self.world_id,
                principal_id=self._actor.actor_id,
                entity_id=entity_id,
                snapshot_seq=self.observed_seq,
                as_of=self.as_of,
                branch=self._branch,
            )
        except AccessDeniedError:
            return None

    def fetch_authorized_entity_head(self, entity_id: str) -> AuthorizedEntityHead | None:
        # Enforce full observe() ACL + bitemporal authorization gate BEFORE reading head fields.
        if self.read_authorized_entity(entity_id) is None:
            return None
        row = tool_queries.fetch_live_entity_head_row(
            self._cur, world_id=self.world_id, entity_id=entity_id
        )
        if row is None:
            return None
        return AuthorizedEntityHead(
            entity_id=str(row[0]),
            version=int(row[1]),
            entity_type=str(row[2]),
            parent_entity_id=str(row[3]) if row[3] is not None else None,
            title=str(row[4]),
            body_text=str(row[5]),
            metadata=dict(row[6]) if isinstance(row[6], dict) else {},
            acl_tokens=tuple(int(t) for t in row[7]),
            content_sha256=str(row[8]),
            available_at=row[9],
            binary_sha256=str(row[10]) if row[10] is not None else None,
            actor_id=str(row[11]),
        )

    def entity_exists_any_version(self, entity_id: str) -> bool:
        return tool_queries.entity_exists_any_version(
            self._cur, world_id=self.world_id, entity_id=entity_id
        )

    def has_case_insensitive_path_conflict(
        self,
        path: str,
        *,
        exclude_entity_id: str | None = None,
        parent_entity_id: str | None = None,
    ) -> bool:
        return tool_queries.has_case_insensitive_path_conflict(
            self._cur,
            world_id=self.world_id,
            normalized_path=path,
            exclude_entity_id=exclude_entity_id,
            parent_entity_id=parent_entity_id,
        )

    def get_group_info(self, group_id: str) -> GroupInfo | None:
        row = tool_queries.fetch_group_info_row(
            self._cur, world_id=self.world_id, group_id=group_id
        )
        if row is None:
            return None
        return GroupInfo(
            world_id=self.world_id,
            group_id=str(row[0]),
            group_kind=cast(GroupKind, str(row[1])),
            display_name=str(row[2]),
            acl_token_id=int(row[3]) if row[3] is not None else None,
            rules=dict(row[4]) if isinstance(row[4], dict) else {},
        )

    def is_actor_in_group(self, actor_id: str, group_id: str) -> bool:
        return tool_queries.is_actor_in_group_bitemporal(
            self._cur,
            world_id=self.world_id,
            actor_id=actor_id,
            group_id=group_id,
            snapshot_seq=self.observed_seq,
            as_of=self.as_of,
        )

    def get_actor_token(self, actor_id: str) -> int | None:
        return tool_queries.fetch_acl_token_by_key(
            self._cur, world_id=self.world_id, token_key=actor_id
        )

    def get_internal_token(self) -> int | None:
        return tool_queries.fetch_acl_token_by_key(
            self._cur, world_id=self.world_id, token_key=INTERNAL_TOKEN_KEY
        )

    def freeze_mail_group_tokens(self, group_id: str) -> tuple[int, ...]:
        return freeze_mail_group_recipient_tokens(
            self._cur,
            world_id=self.world_id,
            group_ids=(group_id,),
            extra_actor_ids=(),
            snapshot_seq=self.observed_seq,
            as_of=self.as_of,
        )

    def fetch_obligation(self, obligation_id: str) -> ObligationSnapshot | None:
        row = tool_queries.fetch_obligation_row(
            self._cur, world_id=self.world_id, obligation_id=obligation_id
        )
        if row is None:
            return None
        return ObligationSnapshot(
            obligation_id=str(row[0]),
            owner_id=str(row[1]),
            requester_id=str(row[2]),
            source_entity_id=str(row[3]),
            obligation_kind=cast(ObligationKind, str(row[4])),
            state=cast(ObligationState, str(row[5])),
            due_at=row[6],
            required_artifact=str(row[7]) if row[7] is not None else None,
            witness_commit_seq=int(row[8]) if row[8] is not None else None,
            cadence=dict(row[9]) if isinstance(row[9], dict) else None,
        )


def _assert_trusted_command_invariants(
    command: KernelCommand,
    request: ToolCallRequest,
    actor: ActorIdentity,
) -> None:
    """Defense-in-depth: prevent any DomainPack from forging kernel-trusted metadata."""
    if command.world_id != request.world_id:
        raise ValueError("Compiled KernelCommand forged world_id")
    if command.command_id != request.command_id:
        raise ValueError("Compiled KernelCommand forged command_id")
    if command.worker_epoch != request.worker_epoch:
        raise ValueError("Compiled KernelCommand forged worker_epoch")
    if command.actor_id != actor.actor_id:
        raise ValueError("Compiled KernelCommand forged actor_id")
    if command.actor_kind != actor.actor_kind:
        raise ValueError("Compiled KernelCommand forged actor_kind")
    if command.origin_kind != request.origin_kind:
        raise ValueError("Compiled KernelCommand forged origin_kind")
    if command.occurred_at != request.as_of:
        raise ValueError("Compiled KernelCommand forged occurred_at")
    if command.observed_seq != request.observed_seq:
        raise ValueError("Compiled KernelCommand forged observed_seq")


def _record_rejected_audit(
    conn: psycopg.Connection[Any],
    *,
    request: ToolCallRequest,
    actor_kind: ActorKind,
    canonical_tool_name: str,
    is_measurable_act: bool,
) -> None:
    """Persist rejected action in an independent short write transaction (zero seq bump)."""
    args_digest = canonical_sha256(
        {
            "tool_name": request.tool_name,
            "canonical_tool_name": canonical_tool_name,
            "arguments": request.arguments,
        }
    )
    with conn.transaction(), conn.cursor() as cur:
        kernel_repo.insert_rejected_action_ledger_row(
            cur,
            world_id=request.world_id,
            actor_id=request.actor_id,
            actor_kind=actor_kind,
            tool_name=canonical_tool_name,
            command_id=request.command_id,
            at_sim_time=request.as_of,
            args_digest=args_digest,
            is_measurable_act=is_measurable_act,
        )


def _build_actor_identity(world_id: UUID, row: tuple[Any, ...]) -> ActorIdentity:
    return ActorIdentity(
        world_id=world_id,
        actor_id=str(row[0]),
        actor_kind=cast(ActorKind, str(row[1])),
        display_name=str(row[2]),
        role_title=str(row[3]),
        timezone=str(row[4]),
        profile=dict(row[5]) if isinstance(row[5], dict) else {},
        is_active=bool(row[6]),
    )


def execute_tool(
    conn: psycopg.Connection[Any],
    request: ToolCallRequest,
    *,
    registry: DomainPackRegistry,
    shell_profile: ToolShellProfile | None = None,
    branch: BranchScope | None = None,
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
    record_audit_on_reject: bool = True,
) -> ToolExecutionReceipt:
    """Compile and execute one Agent tool call through the active ``DomainPack`` + Kernel."""
    if branch is not None and branch.branch_id is not None:
        raise UnsupportedBranchError(
            f"Isolated branch_id={branch.branch_id!r} requires OverlayStoreAdapter (TC-P1)"
        )

    profile = shell_profile or ToolShellProfile()
    canonical_tool_name = request.tool_name
    exposed_tool_name = request.tool_name
    actor_kind_for_audit: ActorKind = "external"
    actor: ActorIdentity | None = None
    compiled: CompiledToolAction

    # Phase 1: Pure read-only pre-check & deterministic compilation (< 1 ms target)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")

        world_meta = tool_queries.fetch_world_tool_meta(cur, world_id=request.world_id)
        if world_meta is None:
            raise WorldNotWritableError(f"World {request.world_id} does not exist")
        domain_pack_id, lifecycle_state, current_epoch, _current_seq = world_meta

        pack = registry.get(domain_pack_id)
        actor_row = tool_queries.fetch_actor_identity_row(
            cur, world_id=request.world_id, actor_id=request.actor_id
        )
        if actor_row is not None:
            actor = _build_actor_identity(request.world_id, actor_row)
            actor_kind_for_audit = actor.actor_kind

        if is_forbidden_crud_tool_name(request.tool_name):
            # Enforce write fencing before auditing so stale zombie workers still fail fenced.
            if request.worker_epoch != current_epoch:
                raise StaleEpochError(request.world_id, request.worker_epoch, current_epoch)
            compiled = CompiledToolAction.reject(
                ERR_FORBIDDEN_CRUD_TOOL,
                "Raw CRUD tools are forbidden",
            )
        else:
            resolved = profile.resolve_exposed_call(request.tool_name, pack.canonical_tools())
            if resolved is None:
                if request.worker_epoch != current_epoch:
                    raise StaleEpochError(request.world_id, request.worker_epoch, current_epoch)
                compiled = CompiledToolAction.reject(
                    ERR_UNKNOWN_TOOL,
                    f"Unknown tool {request.tool_name!r}",
                )
            else:
                canonical_spec, active_shell = resolved
                canonical_tool_name = canonical_spec.canonical_name
                exposed_tool_name = active_shell.exposed_name

                if canonical_spec.kind in ("write", "long_action"):
                    if lifecycle_state not in DEFAULT_WRITABLE_STATES:
                        raise WorldNotWritableError(
                            f"World {request.world_id} is in non-writable state {lifecycle_state!r}"
                        )
                    if request.worker_epoch != current_epoch:
                        raise StaleEpochError(request.world_id, request.worker_epoch, current_epoch)

                if actor is None or not pack.is_tool_authorized(actor, canonical_spec):
                    compiled = CompiledToolAction.reject(
                        ERR_UNAUTHORIZED_TOOL,
                        "Tool is not authorized for this actor",
                    )
                else:
                    clean_args, _ignored_spoofed = profile.translate_arguments(
                        active_shell, request.arguments
                    )
                    ctx = KernelCompileContext(
                        conn=conn,
                        cur=cur,
                        request=request,
                        actor=actor,
                        branch=branch,
                    )
                    compiled = pack.compile_tool(ctx, canonical_spec.canonical_name, clean_args)

    # Phase 2 & 3: Dispatch read / rejected / ACID commit (read-only txn is now closed)
    if compiled.kind == "read_result":
        if compiled.read_result is None:
            raise RuntimeError("CompiledToolAction(kind='read_result') missing read_result")
        return ToolExecutionReceipt(
            world_id=request.world_id,
            command_id=request.command_id,
            canonical_tool_name=canonical_tool_name,
            exposed_tool_name=exposed_tool_name,
            status="committed",
            commit_seq=None,
            error_code=None,
            message="OK",
            result=compiled.read_result,
            replayed=False,
        )

    if compiled.kind == "rejected":
        if record_audit_on_reject:
            _record_rejected_audit(
                conn,
                request=request,
                actor_kind=actor_kind_for_audit,
                canonical_tool_name=canonical_tool_name,
                is_measurable_act=compiled.is_measurable_act,
            )
        return ToolExecutionReceipt(
            world_id=request.world_id,
            command_id=request.command_id,
            canonical_tool_name=canonical_tool_name,
            exposed_tool_name=exposed_tool_name,
            status="rejected",
            commit_seq=None,
            error_code=compiled.error_code,
            message=compiled.error_message or NEUTRAL_UNAVAILABLE_MESSAGE,
            result={},
            replayed=False,
        )

    # compiled.kind == "command"
    if compiled.command is None or actor is None:
        raise RuntimeError("CompiledToolAction(kind='command') missing command or actor")
    _assert_trusted_command_invariants(compiled.command, request, actor)

    try:
        cmd_receipt = commit_command(
            conn,
            compiled.command,
            branch=branch,
            memory_revocation_mode=memory_revocation_mode,
        )
    except VersionConflictError:
        if record_audit_on_reject:
            _record_rejected_audit(
                conn,
                request=request,
                actor_kind=actor.actor_kind,
                canonical_tool_name=canonical_tool_name,
                is_measurable_act=compiled.is_measurable_act,
            )
        return ToolExecutionReceipt(
            world_id=request.world_id,
            command_id=request.command_id,
            canonical_tool_name=canonical_tool_name,
            exposed_tool_name=exposed_tool_name,
            status="rejected",
            commit_seq=None,
            error_code=ERR_VERSION_CONFLICT,
            message="Optimistic lock version conflict",
            result={},
            replayed=False,
        )
    except ReservationConflictError:
        if record_audit_on_reject:
            _record_rejected_audit(
                conn,
                request=request,
                actor_kind=actor.actor_kind,
                canonical_tool_name=canonical_tool_name,
                is_measurable_act=compiled.is_measurable_act,
            )
        return ToolExecutionReceipt(
            world_id=request.world_id,
            command_id=request.command_id,
            canonical_tool_name=canonical_tool_name,
            exposed_tool_name=exposed_tool_name,
            status="rejected",
            commit_seq=None,
            error_code=ERR_RESERVATION_CONFLICT,
            message="Resource reservation time range conflict",
            result={},
            replayed=False,
        )

    merged_result = {**cmd_receipt.result, **compiled.extra_result}
    return ToolExecutionReceipt(
        world_id=cmd_receipt.world_id,
        command_id=cmd_receipt.command_id,
        canonical_tool_name=canonical_tool_name,
        exposed_tool_name=exposed_tool_name,
        status=cmd_receipt.status,
        commit_seq=cmd_receipt.commit_seq,
        error_code=cmd_receipt.error_code,
        message="OK",
        result=merged_result,
        replayed=cmd_receipt.replayed,
    )
