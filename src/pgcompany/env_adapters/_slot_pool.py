"""Pooled ``UNLOGGED`` Overlay slot balancer & O(1) idle-slot recycler (TC-P2)."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import psycopg
import psycopg_pool

from pgcompany.agents.env_session import ConnFactory, LocalEnvSession
from pgcompany.contracts.branch import OVERLAY_SLOT_COUNT, BranchScope
from pgcompany.contracts.observation import (
    NEUTRAL_UNAVAILABLE_MESSAGE,
    AccessDeniedError,
    ObservationEnvelope,
)
from pgcompany.contracts.reactive import PreloadedContextTurn
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ToolCallRequest,
    ToolExecutionReceipt,
    ToolShellProfile,
    ToolShellSpec,
)
from pgcompany.contracts.trajectory import InfraErrorInfo
from pgcompany.contracts.verification import TaskAnchor, TaskContract, VerificationResult
from pgcompany.env_adapters._export_validators import QualityFacets, TrajectoryArtifact
from pgcompany.env_adapters._gym_serializers import (
    EpisodeManagerConfig,
    GymProtocolError,
    build_closed_tombstone,
    build_episode_state_payload,
    build_search_response_payload,
)
from pgcompany.env_adapters.shell_randomizer import RandomizedShellBundle
from pgcompany.env_adapters.split_firewall import (
    BoundedParetoTracker,
    ManifestFramework,
    ParetoObservation,
    SplitTagFirewall,
    TaskCatalog,
    export_rlvr_prompt_manifest,
    fetch_db_company_splits,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.retrieval._exploration_tools import (
    EXPLORATION_ALLOWED_KEYS,
    execute_exploration_tool,
)
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.record_reader import read_record_page
from pgcompany.retrieval.session_tools import (
    SESSION_RETRIEVAL_CANONICAL_TOOLS,
    parse_read_page_arguments,
    serialize_record_page_payload,
)
from pgcompany.store.overlay_adapter import OverlayStoreAdapter


def build_pool_conn_factory(
    dsn: str | None,
    conn_factory: ConnFactory | None,
    cfg: EpisodeManagerConfig,
) -> tuple[psycopg_pool.ConnectionPool[psycopg.Connection[Any]] | None, ConnFactory]:
    """Create either an owned bounded ``ConnectionPool`` or validate an injected factory."""
    if (dsn is None) == (conn_factory is None):
        raise ValueError("Provide exactly one of 'dsn' or 'conn_factory'")
    if dsn is not None:
        owned = psycopg_pool.ConnectionPool(
            dsn,
            min_size=cfg.pool_min_size,
            max_size=cfg.pool_max_size,
            timeout=cfg.pool_timeout_seconds,
            open=True,
            kwargs={"connect_timeout": 10, "autocommit": False},
        )

        def _pool_factory() -> AbstractContextManager[psycopg.Connection[Any]]:
            return owned.connection()

        return owned, _pool_factory
    if conn_factory is None:
        raise ValueError("Provide exactly one of 'dsn' or 'conn_factory'")
    return None, conn_factory


@dataclass
class ManagedEpisode:
    """In-memory state of an open async RLVR episode over one overlay branch."""

    episode_id: str
    task_id: str | None
    domain_pack: str
    split_tag: str
    anchor: TaskAnchor
    branch: BranchScope
    session: LocalEnvSession
    contract: TaskContract | None
    auto_verify_on_done: bool
    created_at_utc: datetime
    created_mono: float
    last_activity_mono: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    max_steps: int = 32
    step_count: int = 0
    side_channel_reads: int = 0
    closed: bool = False
    had_infra_error: bool = False
    last_infra_error: InfraErrorInfo | None = None
    last_verification: dict[str, Any] | None = None
    last_verification_obj: VerificationResult | None = None
    recorded_pareto: bool = False


def build_tombstone_from_episode(
    ep: ManagedEpisode, *, current_seq: int, reason: str
) -> dict[str, Any]:
    return build_closed_tombstone(
        episode_id=ep.episode_id,
        task_id=ep.task_id,
        domain_pack=ep.domain_pack,
        split_tag=ep.split_tag,
        step_count=ep.step_count,
        current_seq=current_seq,
        reason=reason,
        had_infra_error=ep.had_infra_error,
        slot_id=ep.branch.slot_id,
        branch_id=ep.branch.branch_id,
    )


def build_state_from_episode(ep: ManagedEpisode) -> dict[str, Any]:
    st = ep.session.snapshot_state()
    return build_episode_state_payload(
        episode_id=ep.episode_id,
        task_id=ep.task_id,
        domain_pack=ep.domain_pack,
        split_tag=ep.split_tag,
        step_count=ep.step_count,
        current_seq=st.current_seq,
        done=ep.session.done,
        closed=ep.closed,
        had_infra_error=ep.had_infra_error,
        last_infra_error=ep.last_infra_error,
        prefix_sha256=ep.session.prefix_sha256,
        slot_id=ep.branch.slot_id,
        branch_id=ep.branch.branch_id,
        turns=ep.session.turns,
        created_at_iso=ep.created_at_utc.isoformat(),
        last_activity_mono=ep.last_activity_mono,
        step_mode=ep.anchor.step_mode,
    )


def build_episode_artifact(
    *,
    session: LocalEnvSession,
    episode_id: str,
    task_id: str | None,
    contract: TaskContract | None,
    verification: VerificationResult,
    shell_profile: ToolShellProfile | None,
    facets: QualityFacets | None,
) -> TrajectoryArtifact:
    """Assemble a ``TrajectoryArtifact`` from a verified ``LocalEnvSession`` (TC-P2 -> TC-P3)."""
    tid = task_id or (contract.task_id if contract is not None else episode_id)
    gid = contract.counterfactual_group_id if contract is not None else None
    rec = session.build_trajectory(
        task_id=tid,
        verification=verification,
        counterfactual_group_id=gid,
        trajectory_id=f"traj-{episode_id}",
    )
    tools = session.visible_tools
    declared = {t.exposed_name for t in tools}
    extra_tools: list[ToolShellSpec] = []
    for turn in rec.turns:
        if turn.tool_name is None or turn.tool_name in declared:
            continue
        for spec in SESSION_RETRIEVAL_CANONICAL_TOOLS:
            if turn.tool_name == spec.default_shell.exposed_name:
                extra_tools.append(spec.default_shell)
                declared.add(turn.tool_name)
    if extra_tools:
        tools = (*tools, *extra_tools)
    return TrajectoryArtifact(
        record=rec,
        task_prompt=contract.prompt if contract is not None else "",
        visible_tools=tools,
        facets=facets,
        causal_subgraph_id=gid or tid,
        shell_profile_id=shell_profile.profile_id if shell_profile is not None else "default",
    )


def resolve_verify_contract(
    ep: ManagedEpisode,
    *,
    task_id: str | None,
    catalog: TaskCatalog,
    firewall: SplitTagFirewall,
) -> TaskContract:
    """Resolve and validate the ``TaskContract`` for an episode ``verify()`` request."""
    contract = ep.contract
    if task_id is not None:
        entry = catalog.get(task_id)
        if entry is None:
            raise GymProtocolError(404, "TASK_NOT_FOUND", f"Unknown task_id {task_id!r}")
        firewall.assert_split_allowed(
            entry.contract.anchor.split_tag,
            task_id=entry.contract.task_id,
            company_id=entry.contract.anchor.company_id,
        )
        if (
            entry.contract.anchor.company_id != ep.anchor.company_id
            or entry.contract.anchor.principal_id != ep.anchor.principal_id
        ):
            raise GymProtocolError(
                400,
                "ANCHOR_MISMATCH",
                f"task_id {task_id!r} anchor does not match episode {ep.episode_id!r}",
            )
        contract = entry.contract
    if contract is None:
        raise GymProtocolError(
            400,
            "MISSING_TASK_CONTRACT",
            "Episode was opened without a TaskContract; provide a registered task_id.",
        )
    return contract


def record_pareto_observation(
    tracker: BoundedParetoTracker,
    ep: ManagedEpisode,
    contract: TaskContract,
    *,
    execution_status: str,
    overall_passed: bool | None,
    safe_reward: float | None,
) -> None:
    if ep.recorded_pareto:
        return
    ep.recorded_pareto = True
    tracker.record(
        ParetoObservation(
            episode_id=ep.episode_id,
            task_id=contract.task_id,
            domain_pack=ep.domain_pack,
            counterfactual_group_id=contract.counterfactual_group_id,
            pair_polarity=contract.pair_polarity,
            execution_status=execution_status,
            overall_passed=overall_passed,
            safe_outcome_reward=safe_reward,
        )
    )


def verify_batch_db_splits_sync(
    conn_factory: ConnFactory,
    firewall: SplitTagFirewall,
    parsed_specs: Sequence[tuple[TaskAnchor, TaskContract | None, str | None]],
) -> None:
    """Atomically verify DB authoritative ``split_tag`` for every item in a batch reset."""
    with conn_factory() as conn:
        firewall.assert_batch_allowed(
            [(tid, a.company_id, a.split_tag) for a, _c, tid in parsed_specs],
            conn=conn,
        )


def open_episode_branch_sync(
    conn_factory: ConnFactory,
    *,
    firewall: SplitTagFirewall,
    registry: DomainPackRegistry,
    shell_profile: ToolShellProfile | None,
    shell_bundle: RandomizedShellBundle | None = None,
    verifier: SQLTaskVerifier,
    cfg: EpisodeManagerConfig,
    anchor: TaskAnchor,
    contract: TaskContract | None,
    task_id: str | None,
    auto_verify_on_done: bool,
    episode_id: str,
    slot_id: int,
    max_steps: int,
    refresh_observation_on_write: bool | None = None,
    preloaded_context_turns: Sequence[PreloadedContextTurn] = (),
) -> tuple[ManagedEpisode, ObservationEnvelope]:
    """Verify DB split_tag, allocate pooled overlay branch, and reset ``LocalEnvSession``."""
    responder = None
    if anchor.step_mode == "reactive_sim":
        if cfg.reactive_responder_factory is None:
            raise GymProtocolError(
                400,
                "UNSUPPORTED_STEP_MODE",
                "step_mode='reactive_sim' requires configuring reactive_responder_factory.",
            )
        responder = cfg.reactive_responder_factory(anchor, contract)
        if responder is None:
            raise GymProtocolError(
                400,
                "UNSUPPORTED_STEP_MODE",
                "reactive_responder_factory returned None for step_mode='reactive_sim'.",
            )

    with conn_factory() as conn:
        firewall.assert_db_company_allowed(
            conn,
            company_id=anchor.company_id,
            declared_split=anchor.split_tag,
            task_id=contract.task_id if contract is not None else None,
        )
        branch = OverlayStoreAdapter.create_branch(
            conn,
            base_company_id=anchor.company_id,
            base_snapshot_seq=anchor.snapshot_seq,
            branch_id=episode_id,
            slot_id=slot_id,
        )
    eff_profile = shell_bundle.profile if shell_bundle is not None else shell_profile
    eff_refresh = (
        cfg.refresh_observation_on_write
        if refresh_observation_on_write is None
        else refresh_observation_on_write
    )
    session = LocalEnvSession(
        conn_factory,
        registry=registry,
        shell_profile=eff_profile,
        memory_revocation_mode=cfg.memory_revocation_mode,
        system_instructions=cfg.system_instructions,
        verifier=verifier,
        max_steps=max_steps,
        record_shown_receipts=cfg.record_shown_receipts,
        refresh_observation_on_write=eff_refresh,
        enable_retrieval_tools=cfg.enable_retrieval_tools,
        read_record_max_chars=cfg.read_record_max_chars,
        response_formatter=shell_bundle.response_formatter if shell_bundle is not None else None,
        fault_injector=shell_bundle.build_fault_injector() if shell_bundle is not None else None,
        session_id=episode_id,
        reactive_responder=responder,
        preloaded_context_turns=preloaded_context_turns,
    )
    try:
        obs = asyncio.run(session.reset(anchor, branch=branch, step_mode=anchor.step_mode))
    except Exception:
        with contextlib.suppress(Exception), conn_factory() as c_clean:
            OverlayStoreAdapter.release_branch(c_clean, branch)
        raise
    now_mono = time.monotonic()
    ep = ManagedEpisode(
        episode_id=episode_id,
        task_id=task_id,
        domain_pack=session.snapshot_state().domain_pack,
        split_tag=anchor.split_tag,
        anchor=anchor,
        branch=branch,
        session=session,
        contract=contract,
        auto_verify_on_done=auto_verify_on_done,
        created_at_utc=datetime.now(UTC),
        created_mono=now_mono,
        last_activity_mono=now_mono,
        max_steps=max_steps,
    )
    return ep, obs


def run_episode_search_sync(
    conn_factory: ConnFactory,
    retriever: PgHybridRetriever,
    *,
    episode_id: str,
    anchor: TaskAnchor,
    branch: BranchScope,
    snapshot_seq: int,
    query_text: str,
    limit: int,
    enable_vector: bool,
) -> dict[str, Any]:
    q = RetrievalQuery(
        company_id=anchor.company_id,
        principal_id=anchor.principal_id,
        query_text=query_text,
        snapshot_seq=snapshot_seq,
        as_of=anchor.as_of,
        limit=limit,
        enable_vector=enable_vector,
        branch=branch,
    )
    with conn_factory() as conn:
        res = retriever.search(conn, q)
    return build_search_response_payload(
        episode_id=episode_id,
        snapshot_seq=snapshot_seq,
        result=res,
    )


def run_episode_read_page_sync(
    conn_factory: ConnFactory,
    *,
    episode_id: str,
    anchor: TaskAnchor,
    branch: BranchScope,
    snapshot_seq: int,
    raw_args: dict[str, Any],
    session: LocalEnvSession,
) -> dict[str, Any]:
    """Execute ACL-enforced ``read_record_page`` inside an episode's branch with full session
    trajectory, ``canonical_tool_calls`` (Leg-3d), and cumulative ``ReadCoverage`` auditing.
    """
    try:
        eid, at_span, search_term, page_chars = parse_read_page_arguments(raw_args)
    except ValueError as exc:
        raise GymProtocolError(400, "INVALID_REQUEST", str(exc)) from exc

    clean_args: dict[str, Any] = {"entity_id": eid}
    if at_span is not None:
        clean_args["char_start"] = at_span.char_start
        clean_args["char_end"] = at_span.char_end
    if search_term is not None:
        clean_args["search_term"] = search_term
    if raw_args.get("page_chars") is not None:
        clean_args["page_chars"] = page_chars
    cmd_id = f"{episode_id}:read_page-{len(session.turns)}"

    try:
        with conn_factory() as conn:
            try:
                page = read_record_page(
                    conn,
                    company_id=anchor.company_id,
                    principal_id=anchor.principal_id,
                    entity_id=eid,
                    snapshot_seq=snapshot_seq,
                    as_of=anchor.as_of,
                    at=at_span,
                    search_term=search_term,
                    page_chars=page_chars,
                    clamp_end=True,
                    branch=branch,
                )
            except AccessDeniedError as exc:
                rej = ToolExecutionReceipt(
                    company_id=anchor.company_id,
                    command_id=cmd_id,
                    canonical_tool_name="read_record_page",
                    exposed_tool_name="read_record_page",
                    status="rejected",
                    commit_seq=None,
                    error_code=ERR_RESOURCE_UNAVAILABLE,
                    message=NEUTRAL_UNAVAILABLE_MESSAGE,
                )
                session.record_audited_read_tool_call(
                    canonical_tool_name="read_record_page",
                    canonical_arguments=clean_args,
                    receipt=rej,
                )
                raise GymProtocolError(
                    404, "RESOURCE_UNAVAILABLE", NEUTRAL_UNAVAILABLE_MESSAGE
                ) from exc

            cum_cov = session.merge_read_coverage(page)
            payload = serialize_record_page_payload(
                page, cumulative_coverage=cum_cov, episode_id=episode_id
            )
            ok = ToolExecutionReceipt(
                company_id=anchor.company_id,
                command_id=cmd_id,
                canonical_tool_name="read_record_page",
                exposed_tool_name="read_record_page",
                status="committed",
                commit_seq=None,
                error_code=None,
                message="OK",
                result=payload,
            )
            session.record_audited_read_tool_call(
                canonical_tool_name="read_record_page",
                canonical_arguments=clean_args,
                receipt=ok,
                conn=conn,
            )
            return payload
    except GymProtocolError:
        raise
    except ValueError as exc:
        raise GymProtocolError(400, "INVALID_REQUEST", str(exc)) from exc


_ENVELOPE_TRANSPORT_KEYS: frozenset[str] = frozenset({"episode_id", "type", "request_id"})


def run_episode_exploration_sync(
    conn_factory: ConnFactory,
    *,
    tool_name: Literal["list_records", "list_obligations", "lookup_directory"],
    episode_id: str,
    anchor: TaskAnchor,
    branch: BranchScope,
    snapshot_seq: int,
    raw_args: Mapping[str, Any],
    session: LocalEnvSession,
) -> dict[str, Any]:
    """Run audited ``list_records``/``list_obligations``/``lookup_directory`` inside a branch."""
    allowed = EXPLORATION_ALLOWED_KEYS[tool_name]
    clean_args = {k: v for k, v in raw_args.items() if k not in _ENVELOPE_TRANSPORT_KEYS}
    unknown = sorted(k for k in clean_args if k not in allowed)
    if unknown:
        raise GymProtocolError(
            400,
            "INVALID_REQUEST",
            f"{tool_name} received unexpected argument(s): {', '.join(unknown)}",
        )
    cmd_id = f"{episode_id}:{tool_name}-{len(session.turns)}"
    req = ToolCallRequest(
        company_id=anchor.company_id,
        command_id=cmd_id,
        worker_epoch=anchor.worker_epoch,
        actor_id=anchor.principal_id,
        observed_seq=snapshot_seq,
        as_of=anchor.as_of,
        tool_name=tool_name,
        arguments=clean_args,
    )
    with conn_factory() as conn:
        rcpt = execute_exploration_tool(
            conn,
            req,
            canonical_name=tool_name,
            exposed_name=tool_name,
            canon_args=clean_args,
            branch=branch,
        )
    session.record_audited_read_tool_call(
        canonical_tool_name=tool_name,
        canonical_arguments=clean_args,
        receipt=rcpt,
    )
    if rcpt.status == "rejected":
        if rcpt.error_code == ERR_INVALID_ARGUMENTS:
            raise GymProtocolError(400, "INVALID_REQUEST", rcpt.message)
        if rcpt.error_code == ERR_RESOURCE_UNAVAILABLE:
            raise GymProtocolError(404, "RESOURCE_UNAVAILABLE", rcpt.message)
        if rcpt.error_code == ERR_AMBIGUOUS_RECIPIENT:
            return {
                "episode_id": episode_id,
                "status": "rejected",
                "error_code": rcpt.error_code,
                "message": rcpt.message,
                **rcpt.result,
            }
        raise GymProtocolError(400, rcpt.error_code or "REJECTED", rcpt.message)
    return {"episode_id": episode_id, **rcpt.result}


def build_manifest_sync(
    conn_factory: ConnFactory,
    *,
    contracts: Sequence[TaskContract],
    firewall: SplitTagFirewall,
    registry: DomainPackRegistry,
    shell_profile: ToolShellProfile | None,
    system_instructions: str,
    target_framework: ManifestFramework,
    server_url: str,
) -> list[dict[str, Any]]:
    with conn_factory() as conn:
        return export_rlvr_prompt_manifest(
            contracts,
            conn=conn,
            firewall=firewall,
            registry=registry,
            shell_profile=shell_profile,
            system_instructions=system_instructions,
            target_framework=target_framework,
            server_url=server_url,
        )


def list_public_tasks_verified_sync(
    conn_factory: ConnFactory,
    catalog: TaskCatalog,
    firewall: SplitTagFirewall,
) -> tuple[dict[str, Any], ...]:
    """Filter ``TaskCatalog`` descriptors against BOTH declared and live DB ``split_tag``."""
    candidates = [
        e for e in catalog.all_entries() if e.contract.anchor.split_tag in firewall.allowed_splits
    ]
    if not candidates:
        return ()
    with conn_factory() as conn:
        db_splits = fetch_db_company_splits(
            conn, [e.contract.anchor.company_id for e in candidates]
        )
    out: list[dict[str, Any]] = []
    for entry in candidates:
        db_tag = db_splits.get(entry.contract.anchor.company_id, "eval_holdout")
        if db_tag in firewall.allowed_splits:
            out.append(entry.to_public_descriptor())
    return tuple(out)


class OverlaySlotPool:
    """Balances active episodes across the 8 pre-created ``UNLOGGED`` overlay slots.

    Relies on migration ``0011_overlay_truncate_lock`` for deadlock-free, TOCTOU-free
    ``pgcompany_truncate_overlay_slot(slot_id, force=False)`` recycling without blocking
    concurrent rollouts on other slots, and tracks failed ``release_branch()`` calls in
    ``_pending_releases`` so transient DB outages never create permanent zombie slots.
    """

    def __init__(self, conn_factory: ConnFactory, *, truncate_threshold: int = 16) -> None:
        self._conn_factory = conn_factory
        self._threshold = max(1, truncate_threshold)
        self._lock = asyncio.Lock()
        self._active: list[int] = [0] * OVERLAY_SLOT_COUNT
        self._dirty: list[int] = [0] * OVERLAY_SLOT_COUNT
        self._pending_releases: list[list[BranchScope]] = [[] for _ in range(OVERLAY_SLOT_COUNT)]
        self._cursor: int = 0

    async def acquire(self) -> int:
        async with self._lock:
            best = min(
                range(OVERLAY_SLOT_COUNT),
                key=lambda s: (self._active[s], (s - self._cursor) % OVERLAY_SLOT_COUNT),
            )
            self._cursor = (best + 1) % OVERLAY_SLOT_COUNT
            self._active[best] += 1
            return best

    async def rollback_acquire(self, slot_id: int) -> None:
        async with self._lock:
            self._active[slot_id] = max(0, self._active[slot_id] - 1)

    async def release_branch_and_recycle(
        self,
        branch: BranchScope,
        *,
        truncate_if_idle: bool = False,
    ) -> bool:
        """Release ``branch`` in PG (queuing for retry on transient DB fault) and recycle slot."""
        slot_id = branch.slot_id

        def _rel() -> None:
            with self._conn_factory() as conn:
                OverlayStoreAdapter.release_branch(conn, branch)

        release_ok = False
        try:
            await asyncio.to_thread(_rel)
            release_ok = True
        except Exception:
            release_ok = False

        should_truncate = False
        async with self._lock:
            if not release_ok:
                self._pending_releases[slot_id].append(branch)
            self._active[slot_id] = max(0, self._active[slot_id] - 1)
            self._dirty[slot_id] += 1
            if (
                release_ok
                and self._active[slot_id] == 0
                and (truncate_if_idle or self._dirty[slot_id] >= self._threshold)
            ):
                should_truncate = True
        if should_truncate:
            return await self.try_truncate_idle_slot(slot_id)
        return False

    async def _drain_pending_releases(self, slot_id: int) -> bool:
        """Retry any previously failed ``release_branch()`` calls for ``slot_id``."""
        async with self._lock:
            pending = list(self._pending_releases[slot_id])
            self._pending_releases[slot_id].clear()
        if not pending:
            return True

        def _retry_all(branches: list[BranchScope]) -> list[BranchScope]:
            still_failed: list[BranchScope] = []
            for br in branches:
                try:
                    with self._conn_factory() as conn:
                        OverlayStoreAdapter.release_branch(conn, br)
                except Exception:
                    still_failed.append(br)
            return still_failed

        remaining = await asyncio.to_thread(_retry_all, pending)
        if remaining:
            async with self._lock:
                self._pending_releases[slot_id].extend(remaining)
            return False
        return True

    async def try_truncate_idle_slot(self, slot_id: int) -> bool:
        if not await self._drain_pending_releases(slot_id):
            return False

        def _trunc() -> bool:
            with self._conn_factory() as conn:
                try:
                    OverlayStoreAdapter.truncate_slot(conn, slot_id, force=False)
                    return True
                except psycopg.errors.RaiseException:
                    return False

        try:
            ok = await asyncio.to_thread(_trunc)
        except Exception:
            return False
        if ok:
            async with self._lock:
                if self._active[slot_id] == 0 and not self._pending_releases[slot_id]:
                    self._dirty[slot_id] = 0
        return ok

    async def recycle_all_idle_dirty(self) -> int:
        async with self._lock:
            idle_dirty = [
                s
                for s in range(OVERLAY_SLOT_COUNT)
                if self._active[s] == 0 and (self._dirty[s] > 0 or bool(self._pending_releases[s]))
            ]
        recycled = 0
        for s in idle_dirty:
            if await self.try_truncate_idle_slot(s):
                recycled += 1
        return recycled

    async def truncate_all_force(self) -> None:
        def _trunc_all() -> None:
            with self._conn_factory() as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)

        with contextlib.suppress(Exception):
            await asyncio.to_thread(_trunc_all)
        async with self._lock:
            for s in range(OVERLAY_SLOT_COUNT):
                if self._active[s] == 0:
                    self._dirty[s] = 0
                    self._pending_releases[s].clear()

    async def snapshot_counts(self) -> tuple[list[int], list[int], list[int]]:
        async with self._lock:
            return (
                list(self._active),
                list(self._dirty),
                [len(q) for q in self._pending_releases],
            )


__all__ = [
    "ManagedEpisode",
    "OverlaySlotPool",
    "build_episode_artifact",
    "build_manifest_sync",
    "build_pool_conn_factory",
    "build_state_from_episode",
    "build_tombstone_from_episode",
    "list_public_tasks_verified_sync",
    "open_episode_branch_sync",
    "record_pareto_observation",
    "resolve_verify_contract",
    "run_episode_read_page_sync",
    "run_episode_search_sync",
    "verify_batch_db_splits_sync",
]
