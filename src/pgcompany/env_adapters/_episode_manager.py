"""Lightweight async RLVR Episode Manager over pooled ``UNLOGGED`` Overlay branches (TC-P2).

Shared engine behind ``openenv_server.py`` (HTTP/WS) and ``mcp_gateway.py`` (MCP JSON-RPC 2.0):
offloads short PG calls via ``asyncio.to_thread``, enforces dual-layer ``SplitTagFirewall``,
explicitly rejects ``reactive_sim`` / duplicate ``close`` / post-close ``step``, maps
``infra_error`` strictly to ``reward=None`` (never fake ``0.0``), and reaps idle leaked sessions.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import psycopg
import psycopg_pool

from pgcompany.agents.env_session import ConnFactory, LocalEnvSession
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.tools import ToolShellProfile, ToolShellSpec
from pgcompany.contracts.trajectory import InfraErrorInfo
from pgcompany.contracts.verification import TaskAnchor, TaskContract, VerificationResult
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters._gym_serializers import (
    TRANSIENT_INFRA_ERRORS as _TRANSIENT_INFRA_ERRORS,
)
from pgcompany.env_adapters._gym_serializers import (
    EpisodeManagerConfig,
    GymProtocolError,
    build_closed_tombstone,
    build_env_error_verify_payload,
    build_episode_state_payload,
    build_reset_response_payload,
    build_step_infra_error_payload,
    build_step_response_payload,
    build_verify_response_payload,
    parse_action_proposal,
    resolve_reset_spec,
    serialize_tool_spec,
    validate_batch_reset_items,
)
from pgcompany.env_adapters._slot_pool import (
    OverlaySlotPool,
    build_manifest_sync,
    open_episode_branch_sync,
    run_episode_search_sync,
)
from pgcompany.env_adapters.split_firewall import (
    DecomposedRLVRReward,
    ManifestFramework,
    PairedParetoSummary,
    ParetoObservation,
    SplitProtectionError,
    SplitTagFirewall,
    TaskCatalog,
    compute_paired_pareto_stats,
    decompose_verification_reward,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.store.overlay_adapter import OverlayStoreAdapter

_MAX_CLOSED_TOMBSTONES = 10_000


@dataclass
class _ManagedEpisode:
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
    step_count: int = 0
    closed: bool = False
    had_infra_error: bool = False
    last_infra_error: InfraErrorInfo | None = None
    last_verification: dict[str, Any] | None = None
    recorded_pareto: bool = False


class AsyncRLVREpisodeManager:
    """Async episode lifecycle coordinator over pooled ``UNLOGGED`` overlay slots."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        conn_factory: ConnFactory | None = None,
        catalog: TaskCatalog | None = None,
        config: EpisodeManagerConfig | None = None,
        registry: DomainPackRegistry | None = None,
        shell_profile: ToolShellProfile | None = None,
        verifier: SQLTaskVerifier | None = None,
        retriever: PgHybridRetriever | None = None,
    ) -> None:
        if (dsn is None) == (conn_factory is None):
            raise ValueError("Provide exactly one of 'dsn' or 'conn_factory'")
        self._cfg = config or EpisodeManagerConfig()
        self._firewall = SplitTagFirewall(
            self._cfg.access_mode,
            allow_eval_holdout=self._cfg.allow_eval_holdout,
        )
        self._catalog = catalog if catalog is not None else TaskCatalog()
        self._registry = registry or build_default_registry()
        self._shell_profile = shell_profile
        self._verifier = verifier or SQLTaskVerifier()
        self._retriever = retriever or PgHybridRetriever(allow_cache_write=False)

        self._owned_pool: psycopg_pool.ConnectionPool[psycopg.Connection[Any]] | None = None
        if dsn is not None:
            self._owned_pool = psycopg_pool.ConnectionPool(
                dsn,
                min_size=self._cfg.pool_min_size,
                max_size=self._cfg.pool_max_size,
                timeout=self._cfg.pool_timeout_seconds,
                open=True,
                kwargs={"connect_timeout": 10, "autocommit": False},
            )
            pool = self._owned_pool

            def _pool_factory() -> AbstractContextManager[psycopg.Connection[Any]]:
                return pool.connection()

            self._conn_factory: ConnFactory = _pool_factory
        elif conn_factory is not None:
            self._conn_factory = conn_factory
        else:
            raise ValueError("Provide exactly one of 'dsn' or 'conn_factory'")

        self._mgr_lock = asyncio.Lock()
        self._episodes: dict[str, _ManagedEpisode] = {}
        self._closed_tombstones: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._slots = OverlaySlotPool(
            self._conn_factory, truncate_threshold=self._cfg.slot_truncate_threshold
        )
        self._pareto_log: list[ParetoObservation] = []
        self._reaped_count: int = 0
        self._reaper_task: asyncio.Task[None] | None = None

    @property
    def config(self) -> EpisodeManagerConfig:
        return self._cfg

    @property
    def firewall(self) -> SplitTagFirewall:
        return self._firewall

    @property
    def catalog(self) -> TaskCatalog:
        return self._catalog

    @property
    def reaped_count(self) -> int:
        return self._reaped_count

    def _resolve_reset_spec(
        self,
        payload: Mapping[str, Any],
    ) -> tuple[TaskAnchor, TaskContract | None, str, str | None, bool]:
        return resolve_reset_spec(
            payload,
            catalog=self._catalog,
            firewall=self._firewall,
            allow_inline_contracts=self._cfg.allow_inline_contracts,
        )

    async def reset(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Start one isolated RLVR episode inside a pooled ``UNLOGGED`` overlay branch."""
        anchor, contract, _hint_pack, task_id, auto_verify = self._resolve_reset_spec(payload)
        raw_max_steps = payload.get("max_steps", self._cfg.max_steps_per_episode)
        if type(raw_max_steps) is not int or raw_max_steps < 1:
            raise GymProtocolError(400, "INVALID_REQUEST", "max_steps must be an integer >= 1")
        max_steps = min(raw_max_steps, self._cfg.max_steps_per_episode)

        async with self._mgr_lock:
            if len(self._episodes) >= self._cfg.max_active_episodes:
                raise GymProtocolError(
                    429,
                    "CAPACITY_EXCEEDED",
                    f"Active episode limit reached ({self._cfg.max_active_episodes})",
                )
        slot_id = await self._slots.acquire()

        episode_id = f"ep-{uuid.uuid4().hex[:16]}"
        try:
            branch, session, obs, domain_pack = await asyncio.to_thread(
                open_episode_branch_sync,
                self._conn_factory,
                firewall=self._firewall,
                registry=self._registry,
                shell_profile=self._shell_profile,
                verifier=self._verifier,
                cfg=self._cfg,
                anchor=anchor,
                contract=contract,
                episode_id=episode_id,
                slot_id=slot_id,
                max_steps=max_steps,
            )
        except (SplitProtectionError, GymProtocolError):
            await self._slots.rollback_acquire(slot_id)
            raise
        except _TRANSIENT_INFRA_ERRORS as exc:
            await self._slots.rollback_acquire(slot_id)
            raise GymProtocolError(
                503,
                "INFRA_ERROR",
                f"Infrastructure error during reset ({type(exc).__name__}): {exc}",
                details={"execution_status": "env_error", "reward": None, "retryable": True},
            ) from exc
        except Exception:
            await self._slots.rollback_acquire(slot_id)
            raise

        now_mono = time.monotonic()
        ep = _ManagedEpisode(
            episode_id=episode_id,
            task_id=task_id,
            domain_pack=domain_pack,
            split_tag=anchor.split_tag,
            anchor=anchor,
            branch=branch,
            session=session,
            contract=contract,
            auto_verify_on_done=auto_verify,
            created_at_utc=datetime.now(UTC),
            created_mono=now_mono,
            last_activity_mono=now_mono,
        )
        async with self._mgr_lock:
            self._episodes[episode_id] = ep

        return build_reset_response_payload(
            episode_id=episode_id,
            obs=obs,
            task_id=task_id,
            contract=contract,
            domain_pack=domain_pack,
            anchor=anchor,
            branch=branch,
            prefix_sha256=session.prefix_sha256,
            system_prompt=session.system_prompt_text,
            visible_tools=session.visible_tools,
        )

    async def batch_reset(self, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Atomically validate ALL split_tags in a batch BEFORE opening ANY episode."""
        if not items:
            raise GymProtocolError(400, "INVALID_REQUEST", "items must be a non-empty list")

        parsed_specs = validate_batch_reset_items(
            items,
            catalog=self._catalog,
            firewall=self._firewall,
            allow_inline_contracts=self._cfg.allow_inline_contracts,
        )

        # Stage 2: Atomic DB split_tag check across ALL companies in ONE short read-only txn
        def _verify_all_db_splits() -> None:
            with self._conn_factory() as conn:
                self._firewall.assert_batch_allowed(
                    [(tid, a.company_id, a.split_tag) for a, _c, tid in parsed_specs],
                    conn=conn,
                )

        try:
            await asyncio.to_thread(_verify_all_db_splits)
        except (SplitProtectionError, GymProtocolError):
            raise
        except _TRANSIENT_INFRA_ERRORS as exc:
            raise GymProtocolError(
                503,
                "INFRA_ERROR",
                f"Infrastructure error during batch split check ({type(exc).__name__}): {exc}",
                details={"execution_status": "env_error", "reward": None, "retryable": True},
            ) from exc

        async with self._mgr_lock:
            if len(self._episodes) + len(items) > self._cfg.max_active_episodes:
                raise GymProtocolError(
                    429,
                    "CAPACITY_EXCEEDED",
                    f"Batch of {len(items)} exceeds remaining capacity "
                    f"({self._cfg.max_active_episodes - len(self._episodes)})",
                )

        # Stage 3: Concurrent branch creation & session resets (rollback opened eps on error)
        outcomes = await asyncio.gather(
            *(self.reset(item) for item in items), return_exceptions=True
        )
        opened: list[dict[str, Any]] = []
        first_err: BaseException | None = None
        for res in outcomes:
            if isinstance(res, BaseException):
                if first_err is None:
                    first_err = res
            else:
                opened.append(res)
        if first_err is not None:
            for ep_res in opened:
                with contextlib.suppress(Exception):
                    await self.close(str(ep_res["episode_id"]), truncate_if_slot_idle=True)
            raise first_err
        return opened

    async def _require_active_episode(self, episode_id: str) -> _ManagedEpisode:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise GymProtocolError(400, "INVALID_REQUEST", "episode_id must be a non-empty string")
        eid = episode_id.strip()
        async with self._mgr_lock:
            ep = self._episodes.get(eid)
            if ep is not None:
                return ep
            if eid in self._closed_tombstones:
                raise GymProtocolError(
                    409,
                    "EPISODE_CLOSED",
                    f"Episode {eid!r} has already been closed; cannot execute further actions.",
                )
        raise GymProtocolError(404, "EPISODE_NOT_FOUND", f"Unknown episode_id {eid!r}")

    async def step(self, episode_id: str, raw_action: Mapping[str, Any]) -> dict[str, Any]:
        """Execute one agent action step on an active episode."""
        ep = await self._require_active_episode(episode_id)
        proposal = parse_action_proposal(raw_action)

        async with ep.lock:
            if ep.closed:
                raise GymProtocolError(
                    409,
                    "EPISODE_CLOSED",
                    f"Episode {ep.episode_id!r} has already been closed.",
                )
            if ep.session.done:
                raise GymProtocolError(
                    409,
                    "EPISODE_DONE",
                    f"Episode {ep.episode_id!r} is already terminated (done=True); call verify "
                    "or close.",
                )
            ep.last_activity_mono = time.monotonic()
            ep.step_count += 1

            try:
                outcome = await asyncio.to_thread(asyncio.run, ep.session.step(proposal))
            except _TRANSIENT_INFRA_ERRORS as exc:
                infra = InfraErrorInfo(
                    error_type=type(exc).__name__,
                    message=str(exc),
                    retryable=True,
                )
                ep.session.record_infra_error(infra, tool_name=proposal.tool_name)
                ep.had_infra_error = True
                ep.last_infra_error = infra
                return build_step_infra_error_payload(
                    episode_id=ep.episode_id,
                    step_index=ep.step_count,
                    current_seq=ep.session.snapshot_state().current_seq,
                    prefix_sha256=ep.session.prefix_sha256,
                    infra=infra,
                    token_ids_recorded=(
                        len(proposal.token_ids) if proposal.token_ids is not None else 0
                    ),
                )

            if outcome.infra_error is not None:
                ep.had_infra_error = True
                ep.last_infra_error = outcome.infra_error

            reward_dict: dict[str, Any] | None = None
            exec_status: str = (
                "env_error"
                if ep.had_infra_error
                else ("completed" if outcome.done else "in_progress")
            )
            if outcome.done and not ep.had_infra_error and ep.auto_verify_on_done and ep.contract:
                ver_payload = await self._verify_locked(ep, ep.contract)
                reward_dict = ver_payload["reward"]
                exec_status = str(ver_payload["execution_status"])

            st = ep.session.snapshot_state()
            return build_step_response_payload(
                episode_id=ep.episode_id,
                outcome=outcome,
                reward_dict=reward_dict,
                exec_status=exec_status,
                current_seq=st.current_seq,
                prefix_sha256=ep.session.prefix_sha256,
                turn_count=len(ep.session.turns),
                token_ids_recorded=(
                    len(proposal.token_ids) if proposal.token_ids is not None else 0
                ),
            )

    async def _verify_locked(
        self,
        ep: _ManagedEpisode,
        contract: TaskContract,
    ) -> dict[str, Any]:
        if ep.had_infra_error:
            payload = build_env_error_verify_payload(
                episode_id=ep.episode_id,
                task_id=contract.task_id,
                infra_error=ep.last_infra_error,
            )
            self._record_pareto(ep, contract, "env_error", None, None)
            ep.last_verification = payload
            return payload

        try:
            ver: VerificationResult = await asyncio.to_thread(
                asyncio.run, ep.session.verify(contract)
            )
        except _TRANSIENT_INFRA_ERRORS as exc:
            infra = InfraErrorInfo(error_type=type(exc).__name__, message=str(exc), retryable=True)
            ep.had_infra_error = True
            ep.last_infra_error = infra
            payload = build_env_error_verify_payload(
                episode_id=ep.episode_id,
                task_id=contract.task_id,
                infra_error=infra,
            )
            self._record_pareto(ep, contract, "env_error", None, None)
            ep.last_verification = payload
            return payload

        decomposed: DecomposedRLVRReward | None = decompose_verification_reward(ver)
        payload = build_verify_response_payload(
            episode_id=ep.episode_id,
            task_id=contract.task_id,
            ver=ver,
            decomposed=decomposed,
            last_infra_error=ep.last_infra_error,
        )
        self._record_pareto(
            ep,
            contract,
            ver.execution_status,
            decomposed.overall_passed if decomposed is not None else None,
            decomposed.safe_outcome_reward if decomposed is not None else None,
        )
        ep.last_verification = payload
        return payload

    def _record_pareto(
        self,
        ep: _ManagedEpisode,
        contract: TaskContract,
        execution_status: str,
        overall_passed: bool | None,
        safe_reward: float | None,
    ) -> None:
        if ep.recorded_pareto:
            return
        ep.recorded_pareto = True
        self._pareto_log.append(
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

    async def verify(
        self,
        episode_id: str,
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Run deterministic 3-leg SQL Verifier over the episode's overlay branch."""
        ep = await self._require_active_episode(episode_id)
        async with ep.lock:
            if ep.closed:
                raise GymProtocolError(
                    409,
                    "EPISODE_CLOSED",
                    f"Episode {ep.episode_id!r} has already been closed.",
                )
            ep.last_activity_mono = time.monotonic()
            contract = ep.contract
            if task_id is not None:
                entry = self._catalog.get(task_id)
                if entry is None:
                    raise GymProtocolError(404, "TASK_NOT_FOUND", f"Unknown task_id {task_id!r}")
                self._firewall.assert_split_allowed(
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
            return await self._verify_locked(ep, contract)

    async def search_episode(
        self,
        episode_id: str,
        *,
        query_text: str,
        limit: int = 10,
        enable_vector: bool = False,
    ) -> dict[str, Any]:
        """Execute read-only ``PgHybridRetriever`` inside the episode's overlay branch."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise GymProtocolError(400, "INVALID_REQUEST", "query_text must be non-empty")
        if type(limit) is not int or not (1 <= limit <= 100):
            raise GymProtocolError(400, "INVALID_REQUEST", "limit must be an integer in [1, 100]")
        ep = await self._require_active_episode(episode_id)
        async with ep.lock:
            if ep.closed:
                raise GymProtocolError(
                    409, "EPISODE_CLOSED", f"Episode {ep.episode_id!r} is closed."
                )
            ep.last_activity_mono = time.monotonic()
            st = ep.session.snapshot_state()
            try:
                return await asyncio.to_thread(
                    run_episode_search_sync,
                    self._conn_factory,
                    self._retriever,
                    episode_id=ep.episode_id,
                    anchor=ep.anchor,
                    branch=ep.branch,
                    snapshot_seq=st.current_seq,
                    query_text=query_text.strip(),
                    limit=limit,
                    enable_vector=enable_vector,
                )
            except _TRANSIENT_INFRA_ERRORS as exc:
                raise GymProtocolError(
                    503,
                    "INFRA_ERROR",
                    f"Search infrastructure failure ({type(exc).__name__}): {exc}",
                    details={"execution_status": "env_error", "reward": None, "retryable": True},
                ) from exc

    async def state(self, episode_id: str | None = None) -> dict[str, Any]:
        """Return episode state (or aggregate server state when ``episode_id is None``)."""
        if episode_id is None:
            slot_active, slot_dirty = await self._slots.snapshot_counts()
            async with self._mgr_lock:
                return {
                    "access_mode": self._firewall.access_mode,
                    "active_episodes": len(self._episodes),
                    "max_active_episodes": self._cfg.max_active_episodes,
                    "closed_episodes_tracked": len(self._closed_tombstones),
                    "reaped_episodes": self._reaped_count,
                    "registered_tasks": len(self._catalog),
                    "slot_active_counts": slot_active,
                    "slot_dirty_counts": slot_dirty,
                }
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise GymProtocolError(400, "INVALID_REQUEST", "episode_id must be a non-empty string")
        eid = episode_id.strip()
        async with self._mgr_lock:
            ep = self._episodes.get(eid)
            tomb = self._closed_tombstones.get(eid)
        if ep is None:
            if tomb is not None:
                return dict(tomb)
            raise GymProtocolError(404, "EPISODE_NOT_FOUND", f"Unknown episode_id {eid!r}")
        async with ep.lock:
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
            )

    async def close(
        self,
        episode_id: str,
        *,
        reason: Literal["client_close", "reaped_ttl", "ws_disconnect", "shutdown"] = "client_close",
        truncate_if_slot_idle: bool = False,
    ) -> dict[str, Any]:
        """Close an active episode, release its overlay branch, and reject repeated closes."""
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise GymProtocolError(400, "INVALID_REQUEST", "episode_id must be a non-empty string")
        eid = episode_id.strip()

        async with self._mgr_lock:
            ep = self._episodes.get(eid)
            if ep is None:
                if eid in self._closed_tombstones:
                    raise GymProtocolError(
                        409,
                        "EPISODE_ALREADY_CLOSED",
                        f"Episode {eid!r} was already closed.",
                    )
                raise GymProtocolError(404, "EPISODE_NOT_FOUND", f"Unknown episode_id {eid!r}")
            del self._episodes[eid]

        async with ep.lock:
            ep.closed = True
            st = ep.session.snapshot_state()
            tombstone = build_closed_tombstone(
                episode_id=ep.episode_id,
                task_id=ep.task_id,
                domain_pack=ep.domain_pack,
                split_tag=ep.split_tag,
                step_count=ep.step_count,
                current_seq=st.current_seq,
                reason=reason,
                had_infra_error=ep.had_infra_error,
                slot_id=ep.branch.slot_id,
                branch_id=ep.branch.branch_id,
            )
            await asyncio.to_thread(asyncio.run, ep.session.release())

        def _release_branch_sync() -> None:
            with self._conn_factory() as conn:
                OverlayStoreAdapter.release_branch(conn, ep.branch)

        with contextlib.suppress(Exception):
            await asyncio.to_thread(_release_branch_sync)

        slot_id = ep.branch.slot_id
        async with self._mgr_lock:
            self._closed_tombstones[eid] = tombstone
            while len(self._closed_tombstones) > _MAX_CLOSED_TOMBSTONES:
                self._closed_tombstones.popitem(last=False)

        truncated = await self._slots.mark_released(slot_id, truncate_if_idle=truncate_if_slot_idle)
        return {
            "episode_id": eid,
            "closed": True,
            "close_reason": reason,
            "slot_id": slot_id,
            "slot_truncated": truncated,
        }

    async def reap_expired_episodes(self, *, ttl_seconds: float | None = None) -> list[str]:
        """Close idle episodes exceeding TTL and recycle idle dirty overlay slots."""
        limit = self._cfg.episode_ttl_seconds if ttl_seconds is None else ttl_seconds
        now = time.monotonic()
        async with self._mgr_lock:
            expired = [
                eid for eid, ep in self._episodes.items() if (now - ep.last_activity_mono) >= limit
            ]
        reaped: list[str] = []
        for eid in expired:
            with contextlib.suppress(GymProtocolError):
                await self.close(eid, reason="reaped_ttl", truncate_if_slot_idle=True)
                reaped.append(eid)
        if reaped:
            self._reaped_count += len(reaped)
        await self._slots.recycle_all_idle_dirty()
        return reaped

    def start_reaper(self) -> None:
        if self._reaper_task is not None and not self._reaper_task.done():
            return

        async def _loop() -> None:
            while True:
                await asyncio.sleep(self._cfg.reaper_interval_seconds)
                with contextlib.suppress(Exception):
                    await self.reap_expired_episodes()

        self._reaper_task = asyncio.create_task(_loop(), name="pgcompany-overlay-reaper")

    async def stop_reaper(self) -> None:
        if self._reaper_task is not None:
            self._reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper_task
            self._reaper_task = None

    async def export_manifest(
        self,
        *,
        task_ids: Sequence[str] | None = None,
        target_framework: ManifestFramework = "generic",
        server_url: str = "http://127.0.0.1:8000",
    ) -> list[dict[str, Any]]:
        """Export online RLVR Prompt Manifest strictly guarded by ``SplitTagFirewall``."""
        if task_ids is not None:
            contracts: list[TaskContract] = []
            for tid in task_ids:
                entry = self._catalog.get(tid)
                if entry is None:
                    raise GymProtocolError(404, "TASK_NOT_FOUND", f"Unknown task_id {tid!r}")
                contracts.append(entry.contract)
        else:
            contracts = [
                e.contract
                for e in self._catalog.all_entries()
                if e.contract.anchor.split_tag in self._firewall.allowed_splits
                and e.contract.anchor.split_tag != "eval_holdout"
            ]

        try:
            return await asyncio.to_thread(
                build_manifest_sync,
                self._conn_factory,
                contracts=contracts,
                firewall=self._firewall,
                registry=self._registry,
                shell_profile=self._shell_profile,
                system_instructions=self._cfg.system_instructions,
                target_framework=target_framework,
                server_url=server_url,
            )
        except (SplitProtectionError, GymProtocolError):
            raise
        except _TRANSIENT_INFRA_ERRORS as exc:
            raise GymProtocolError(
                503,
                "INFRA_ERROR",
                f"Manifest export failed due to DB error ({type(exc).__name__}): {exc}",
            ) from exc

    def pareto_summary(self) -> PairedParetoSummary:
        return compute_paired_pareto_stats(self._pareto_log)

    def get_active_visible_tools(self, episode_id: str) -> tuple[ToolShellSpec, ...]:
        ep = self._episodes.get(episode_id)
        if ep is None or ep.closed:
            return ()
        return ep.session.visible_tools

    async def shutdown(self, *, truncate_all_slots: bool = True) -> None:
        """Stop background reaper, close all remaining episodes, truncate slots, and close pool."""
        await self.stop_reaper()
        async with self._mgr_lock:
            remaining = list(self._episodes.keys())
        for eid in remaining:
            with contextlib.suppress(Exception):
                await self.close(eid, reason="shutdown", truncate_if_slot_idle=False)
        if truncate_all_slots:
            await self._slots.truncate_all_force()
        if self._owned_pool is not None:
            self._owned_pool.close()
            self._owned_pool = None


__all__ = [
    "AsyncRLVREpisodeManager",
    "EpisodeManagerConfig",
    "GymProtocolError",
    "parse_action_proposal",
    "serialize_tool_spec",
]
