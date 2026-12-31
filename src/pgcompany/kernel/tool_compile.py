"""Deterministic ``< 1 ms`` tool compiler and transaction executor (TC-08).

Executes every Agent tool call through a strict, zero-LLM three-step pipeline:
1. Short ``SET LOCAL TRANSACTION READ ONLY`` pre-check transaction:
   - Loads trusted company metadata and trusted ``ActorIdentity`` from PostgreSQL.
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
     transaction without ever advancing ``companies.current_commit_seq``.
   - Valid writes / long actions -> delegates to ``kernel.commit.commit_command()``.
   - Infrastructure / fencing / tampering errors (``StaleEpochError``,
     ``CompanyNotWritableError``, ``CommandConflictError``, ``AuthorizationUnavailableError``,
     ``UnsupportedBranchError``) propagate unmasked (never disguised as business rejections).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any, cast
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import (
    ActorKind,
    CommandConflictError,
    CompanyNotWritableError,
    KernelCommand,
    ObligationKind,
    ObligationState,
    OriginKind,
    PathConflictError,
    ReceiptStatus,
    ReservationConflictError,
    StaleEpochError,
    VersionConflictError,
)
from pgcompany.contracts.observation import (
    NEUTRAL_UNAVAILABLE_MESSAGE,
    AccessDeniedError,
    MemoryRevocationMode,
    ObservedRecord,
)
from pgcompany.contracts.tools import (
    ERR_FORBIDDEN_CRUD_TOOL,
    ERR_INVALID_ARGUMENTS,
    ERR_PATH_CASE_CONFLICT,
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
from pgcompany.store import (
    _overlay_reads,
    _overlay_tool_reads,
    _overlay_writes,
    kernel_repo,
    overlay_adapter,
    tool_queries,
)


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
    def company_id(self) -> UUID:
        return self._request.company_id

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
        rows = tool_queries.resolve_recipient_rows(self._cur, company_id=self.company_id, ref=ref)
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
                company_id=self.company_id,
                principal_id=self._actor.actor_id,
                entity_id=entity_id,
                snapshot_seq=self.observed_seq,
                as_of=self.as_of,
                branch=self._branch,
            )
        except AccessDeniedError:
            return None

    def fetch_authorized_entity_head(self, entity_id: str) -> AuthorizedEntityHead | None:
        # Strict bitemporal slice binding: read ONLY the exact version authorized at
        # (observed_seq, as_of) — never peek ahead at a newer live head.
        rec = self.read_authorized_entity(entity_id)
        if rec is None:
            return None
        row = _overlay_tool_reads.fetch_entity_version_row_merged(
            self._cur,
            company_id=self.company_id,
            entity_id=entity_id,
            version=rec.version,
            branch=self._branch,
        )
        if row is None:
            return None
        return AuthorizedEntityHead(
            entity_id=str(row[0]),
            version=int(row[1]),
            entity_type=str(row[2]),
            parent_entity_id=str(row[3]) if row[3] is not None else None,
            parent_title=rec.parent_title,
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
        return _overlay_tool_reads.entity_exists_any_version_merged(
            self._cur, company_id=self.company_id, entity_id=entity_id, branch=self._branch
        )

    def has_case_insensitive_path_conflict(
        self,
        path: str,
        *,
        exclude_entity_id: str | None = None,
        parent_entity_id: str | None = None,
    ) -> bool:
        return _overlay_tool_reads.has_case_insensitive_path_conflict_merged(
            self._cur,
            company_id=self.company_id,
            normalized_path=path,
            exclude_entity_id=exclude_entity_id,
            parent_entity_id=parent_entity_id,
            branch=self._branch,
        )

    def get_group_info(self, group_id: str) -> GroupInfo | None:
        row = tool_queries.fetch_group_info_row(
            self._cur, company_id=self.company_id, group_id=group_id
        )
        if row is None:
            return None
        return GroupInfo(
            company_id=self.company_id,
            group_id=str(row[0]),
            group_kind=cast(GroupKind, str(row[1])),
            display_name=str(row[2]),
            acl_token_id=int(row[3]) if row[3] is not None else None,
            rules=dict(row[4]) if isinstance(row[4], dict) else {},
        )

    def is_actor_in_group(self, actor_id: str, group_id: str) -> bool:
        return _overlay_reads.is_actor_in_group_merged(
            self._cur,
            company_id=self.company_id,
            actor_id=actor_id,
            group_id=group_id,
            snapshot_seq=self.observed_seq,
            as_of=self.as_of,
            branch=self._branch,
        )

    def get_actor_token(self, actor_id: str) -> int | None:
        return tool_queries.fetch_acl_token_by_key(
            self._cur, company_id=self.company_id, token_key=actor_id
        )

    def get_internal_token(self) -> int | None:
        return tool_queries.fetch_acl_token_by_key(
            self._cur, company_id=self.company_id, token_key=INTERNAL_TOKEN_KEY
        )

    def freeze_mail_group_tokens(self, group_id: str) -> tuple[int, ...]:
        return freeze_mail_group_recipient_tokens(
            self._cur,
            company_id=self.company_id,
            group_ids=(group_id,),
            extra_actor_ids=(),
            snapshot_seq=self.observed_seq,
            as_of=self.as_of,
            branch=self._branch,
        )

    def fetch_obligation(self, obligation_id: str) -> ObligationSnapshot | None:
        row = _overlay_tool_reads.fetch_obligation_row_merged(
            self._cur,
            company_id=self.company_id,
            obligation_id=obligation_id,
            branch=self._branch,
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

    def blob_exists(self, binary_sha256: str) -> bool:
        return tool_queries.blob_object_exists(self._cur, binary_sha256=binary_sha256)

    def fetch_actor_identity(self, actor_id: str) -> ActorIdentity | None:
        row = tool_queries.fetch_actor_identity_row(
            self._cur, company_id=self.company_id, actor_id=actor_id
        )
        if row is None:
            return None
        return ActorIdentity(
            company_id=self.company_id,
            actor_id=str(row[0]),
            actor_kind=cast(ActorKind, str(row[1])),
            display_name=str(row[2]),
            role_title=str(row[3]),
            timezone=str(row[4]),
            profile=dict(row[5]) if isinstance(row[5], dict) else {},
            is_active=bool(row[6]),
        )

    def list_child_entity_heads(
        self,
        parent_entity_id: str,
        *,
        entity_types: Sequence[str] | None = None,
    ) -> tuple[AuthorizedEntityHead, ...]:
        parent_rec = self.read_authorized_entity(parent_entity_id)
        if parent_rec is None:
            return ()
        rows = _overlay_tool_reads.fetch_child_entity_rows_merged(
            self._cur,
            company_id=self.company_id,
            parent_entity_id=parent_entity_id,
            snapshot_seq=self.observed_seq,
            as_of=self.as_of,
            entity_types=entity_types,
            branch=self._branch,
        )
        return tuple(
            AuthorizedEntityHead(
                entity_id=str(r[0]),
                version=int(r[1]),
                entity_type=str(r[2]),
                parent_entity_id=str(r[3]) if r[3] is not None else None,
                parent_title=parent_rec.title,
                title=str(r[4]),
                body_text=str(r[5]),
                metadata=dict(r[6]) if isinstance(r[6], dict) else {},
                acl_tokens=tuple(int(t) for t in r[7]),
                content_sha256=str(r[8]),
                available_at=r[9],
                binary_sha256=str(r[10]) if r[10] is not None else None,
                actor_id=str(r[11]),
            )
            for r in rows
        )


def _assert_trusted_command_invariants(
    command: KernelCommand,
    request: ToolCallRequest,
    actor: ActorIdentity,
) -> None:
    """Defense-in-depth: prevent any DomainPack from forging kernel-trusted metadata."""
    if command.company_id != request.company_id:
        raise ValueError("Compiled KernelCommand forged company_id")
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
    error_code: str = "REJECTED",
    branch: BranchScope | None = None,
) -> None:
    """Persist rejected action in an independent short write transaction (zero seq bump)."""
    args_digest = canonical_sha256(
        {
            "tool_name": request.tool_name,
            "canonical_tool_name": canonical_tool_name,
            "arguments": request.arguments,
        }
    )
    if branch is not None and branch.is_isolated:
        overlay_adapter.record_branch_rejected_action(
            conn,
            company_id=request.company_id,
            command_id=request.command_id,
            actor_id=request.actor_id,
            actor_kind=actor_kind,
            origin_kind=request.origin_kind,
            tool_name=canonical_tool_name,
            occurred_at=request.as_of,
            error_code=error_code,
            payload_sha256=args_digest,
            is_measurable_act=is_measurable_act,
            branch=branch,
        )
        return
    with conn.transaction(), conn.cursor() as cur:
        kernel_repo.insert_rejected_action_ledger_row(
            cur,
            company_id=request.company_id,
            actor_id=request.actor_id,
            actor_kind=actor_kind,
            tool_name=canonical_tool_name,
            command_id=request.command_id,
            at_sim_time=request.as_of,
            args_digest=args_digest,
            is_measurable_act=is_measurable_act,
        )


def _build_actor_identity(company_id: UUID, row: tuple[Any, ...]) -> ActorIdentity:
    return ActorIdentity(
        company_id=company_id,
        actor_id=str(row[0]),
        actor_kind=cast(ActorKind, str(row[1])),
        display_name=str(row[2]),
        role_title=str(row[3]),
        timezone=str(row[4]),
        profile=dict(row[5]) if isinstance(row[5], dict) else {},
        is_active=bool(row[6]),
    )


def load_session_bootstrap_cur(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    principal_id: str,
    branch: BranchScope | None = None,
    snapshot_seq: int | None = None,
) -> tuple[str, ActorIdentity]:
    """Load ``(domain_pack, ActorIdentity)`` using an existing read-only cursor.

    When an isolated ``branch`` is provided, verifies (locking ``branch_overlay_registry``
    first) that the branch is registered, ``active``, bound to ``(company_id, base_snapshot_seq)``,
    and that ``snapshot_seq`` lies within ``[base_snapshot_seq, current_commit_seq]``.
    """
    iso_branch = _overlay_reads.validate_branch_for_company(branch, company_id)
    if iso_branch is not None:
        reg_row = _overlay_reads.fetch_branch_registry_row(cur, branch=iso_branch)
        reg_cur_seq = _overlay_reads.validate_active_branch_registry_row(
            reg_row,
            company_id=company_id,
            branch=iso_branch,
        )
        if snapshot_seq is not None and not (
            iso_branch.base_snapshot_seq <= snapshot_seq <= reg_cur_seq
        ):
            raise ValueError(
                f"anchor.snapshot_seq={snapshot_seq} is outside isolated branch "
                f"{iso_branch.branch_id!r} timeline "
                f"[{iso_branch.base_snapshot_seq}, {reg_cur_seq}]"
            )
    company_meta = tool_queries.fetch_company_tool_meta(cur, company_id=company_id)
    if company_meta is None:
        raise CompanyNotWritableError(f"Company {company_id} does not exist")
    domain_pack_id = company_meta[0]
    actor_row = tool_queries.fetch_actor_identity_row(
        cur, company_id=company_id, actor_id=principal_id
    )
    if actor_row is None:
        raise ValueError(f"Actor {principal_id!r} does not exist in company {company_id}")
    actor = _build_actor_identity(company_id, actor_row)
    if not actor.is_active:
        raise ValueError(f"Actor {principal_id!r} is inactive in company {company_id}")
    return domain_pack_id, actor


def load_session_bootstrap(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
) -> tuple[str, ActorIdentity]:
    """Load ``(domain_pack, ActorIdentity)`` inside a short ``READ ONLY`` transaction.

    Used by ``agents/env_session.py`` so ``agents/`` never imports ``store/`` directly.
    """
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return load_session_bootstrap_cur(cur, company_id=company_id, principal_id=principal_id)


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
    iso_branch = _overlay_reads.validate_branch_for_company(branch, request.company_id)
    writable_states = (
        _overlay_writes.OVERLAY_BASE_ALLOWED_STATES
        if iso_branch is not None
        else DEFAULT_WRITABLE_STATES
    )

    profile = shell_profile or ToolShellProfile()
    canonical_tool_name = request.tool_name
    exposed_tool_name = request.tool_name
    actor_kind_for_audit: ActorKind = "external"
    actor: ActorIdentity | None = None
    request_digest: str | None = None
    replayed_receipt: ToolExecutionReceipt | None = None
    compiled: CompiledToolAction = CompiledToolAction.reject(ERR_UNKNOWN_TOOL, "Uncompiled")

    # Phase 1: Pure read-only pre-check & deterministic compilation (< 1 ms target)
    with conn.transaction(), conn.cursor() as cur:
        with conn.pipeline():
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            c_branch = (
                conn.execute(
                    "SELECT base_company_id, base_snapshot_seq, current_commit_seq, status "
                    "FROM branch_overlay_registry WHERE slot_id = %s AND branch_id = %s",
                    (iso_branch.slot_id, iso_branch.branch_id),
                )
                if iso_branch is not None
                else None
            )
            c_meta = conn.execute(
                "SELECT domain_pack, lifecycle_state, current_epoch, current_commit_seq "
                "FROM companies WHERE company_id = %s",
                (request.company_id,),
            )
            c_actor = conn.execute(
                "SELECT actor_id, actor_kind, display_name, role_title, timezone, "
                "profile_json, is_active FROM actors WHERE company_id = %s AND actor_id = %s",
                (request.company_id, request.actor_id),
            )
        if iso_branch is not None and c_branch is not None:
            _overlay_reads.validate_active_branch_registry_row(
                c_branch.fetchone(),
                company_id=request.company_id,
                branch=iso_branch,
            )
        meta_row = c_meta.fetchone()
        if meta_row is None:
            raise CompanyNotWritableError(f"Company {request.company_id} does not exist")
        domain_pack_id, lifecycle_state, current_epoch, _current_seq = (
            str(meta_row[0]),
            str(meta_row[1]),
            int(meta_row[2]),
            int(meta_row[3]),
        )

        pack = registry.get(domain_pack_id)
        actor_row = c_actor.fetchone()
        if actor_row is not None:
            actor = _build_actor_identity(request.company_id, actor_row)
            actor_kind_for_audit = actor.actor_kind

        if is_forbidden_crud_tool_name(request.tool_name):
            # Enforce write fencing before auditing so stale zombie workers still fail fenced.
            if request.worker_epoch != current_epoch:
                raise StaleEpochError(request.company_id, request.worker_epoch, current_epoch)
            compiled = CompiledToolAction.reject(
                ERR_FORBIDDEN_CRUD_TOOL,
                "Raw CRUD tools are forbidden",
            )
        else:
            resolved = profile.resolve_exposed_call(request.tool_name, pack.canonical_tools())
            if resolved is None:
                if request.worker_epoch != current_epoch:
                    raise StaleEpochError(request.company_id, request.worker_epoch, current_epoch)
                compiled = CompiledToolAction.reject(
                    ERR_UNKNOWN_TOOL,
                    f"Unknown tool {request.tool_name!r}",
                )
            else:
                canonical_spec, active_shell = resolved
                canonical_tool_name = canonical_spec.canonical_name
                exposed_tool_name = active_shell.exposed_name

                if canonical_spec.kind in ("write", "long_action"):
                    if lifecycle_state not in writable_states:
                        raise CompanyNotWritableError(
                            f"Company {request.company_id} is in non-writable state "
                            f"{lifecycle_state!r}"
                        )
                    if request.worker_epoch != current_epoch:
                        raise StaleEpochError(
                            request.company_id, request.worker_epoch, current_epoch
                        )

                if actor is None or not pack.is_tool_authorized(actor, canonical_spec):
                    compiled = CompiledToolAction.reject(
                        ERR_UNAUTHORIZED_TOOL,
                        "Tool is not authorized for this actor",
                    )
                else:
                    try:
                        clean_args, _ignored_spoofed = profile.translate_arguments(
                            active_shell, request.arguments
                        )
                    except ValueError as exc:
                        compiled = CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, str(exc))
                    else:
                        if canonical_spec.kind in ("write", "long_action"):
                            request_digest = canonical_sha256(
                                {
                                    "company_id": request.company_id,
                                    "actor_id": actor.actor_id,
                                    "origin_kind": request.origin_kind,
                                    "observed_seq": request.observed_seq,
                                    "as_of": request.as_of,
                                    "canonical_tool_name": canonical_tool_name,
                                    "clean_args": clean_args,
                                }
                            )
                            existing_row = _overlay_tool_reads.fetch_command_receipt_row_merged(
                                cur,
                                company_id=request.company_id,
                                command_id=request.command_id,
                                branch=iso_branch,
                            )
                            if existing_row is not None:
                                stored_status = cast(ReceiptStatus, str(existing_row[0]))
                                stored_seq = (
                                    int(existing_row[1]) if existing_row[1] is not None else None
                                )
                                stored_err = (
                                    str(existing_row[2]) if existing_row[2] is not None else None
                                )
                                stored_res = (
                                    dict(existing_row[3])
                                    if isinstance(existing_row[3], dict)
                                    else {}
                                )
                                stored_req_digest = stored_res.pop("_tool_request_sha256", None)
                                if stored_req_digest != request_digest:
                                    raise CommandConflictError(
                                        f"command_id={request.command_id!r} already committed with "
                                        "a different canonical tool payload"
                                    )
                                replayed_receipt = ToolExecutionReceipt(
                                    company_id=request.company_id,
                                    command_id=request.command_id,
                                    canonical_tool_name=canonical_tool_name,
                                    exposed_tool_name=exposed_tool_name,
                                    status=stored_status,
                                    commit_seq=stored_seq,
                                    error_code=stored_err,
                                    message="OK",
                                    result=stored_res,
                                    replayed=True,
                                )

                        if replayed_receipt is None:
                            ctx = KernelCompileContext(
                                conn=conn,
                                cur=cur,
                                request=request,
                                actor=actor,
                                branch=branch,
                            )
                            compiled = pack.compile_tool(
                                ctx, canonical_spec.canonical_name, clean_args
                            )

    if replayed_receipt is not None:
        return replayed_receipt

    # Phase 2 & 3: Dispatch read / rejected / ACID commit (read-only txn is now closed)
    if compiled.kind == "read_result":
        if compiled.read_result is None:
            raise RuntimeError("CompiledToolAction(kind='read_result') missing read_result")
        return ToolExecutionReceipt(
            company_id=request.company_id,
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
                error_code=compiled.error_code or "REJECTED",
                branch=iso_branch,
            )
        return ToolExecutionReceipt(
            company_id=request.company_id,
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

    persisted_extra = dict(compiled.extra_result)
    if request_digest is not None:
        persisted_extra["_tool_request_sha256"] = request_digest

    try:
        cmd_receipt = commit_command(
            conn,
            compiled.command,
            branch=iso_branch,
            memory_revocation_mode=memory_revocation_mode,
            extra_result=persisted_extra,
        )
    except (VersionConflictError, ReservationConflictError, PathConflictError) as exc:
        if isinstance(exc, VersionConflictError):
            err_code, err_msg = ERR_VERSION_CONFLICT, "Optimistic lock version conflict"
        elif isinstance(exc, ReservationConflictError):
            err_code, err_msg = ERR_RESERVATION_CONFLICT, "Resource reservation time range conflict"
        else:
            err_code, err_msg = ERR_PATH_CASE_CONFLICT, "Concurrent case-insensitive path conflict"
        if record_audit_on_reject:
            _record_rejected_audit(
                conn,
                request=request,
                actor_kind=actor.actor_kind,
                canonical_tool_name=canonical_tool_name,
                is_measurable_act=compiled.is_measurable_act,
                error_code=err_code,
                branch=iso_branch,
            )
        return ToolExecutionReceipt(
            company_id=request.company_id,
            command_id=request.command_id,
            canonical_tool_name=canonical_tool_name,
            exposed_tool_name=exposed_tool_name,
            status="rejected",
            commit_seq=None,
            error_code=err_code,
            message=err_msg,
            result={},
            replayed=False,
        )

    merged_result = {**cmd_receipt.result, **compiled.extra_result}
    merged_result.pop("_tool_request_sha256", None)
    return ToolExecutionReceipt(
        company_id=cmd_receipt.company_id,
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
