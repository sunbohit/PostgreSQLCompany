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
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

from pgcompany.agents.env_session import ConnFactory
from pgcompany.contracts.llm import LLMError
from pgcompany.contracts.tools import ToolShellProfile, ToolShellSpec
from pgcompany.contracts.trajectory import InfraErrorInfo
from pgcompany.contracts.verification import TaskContract, VerificationResult
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import _gym_serializers as _gs
from pgcompany.env_adapters import _slot_pool as _sp
from pgcompany.env_adapters._export_validators import QualityFacets, TrajectoryArtifact
from pgcompany.env_adapters._gym_serializers import (
    TRANSIENT_INFRA_ERRORS as _TRANSIENT_INFRA_ERRORS,
)
from pgcompany.env_adapters._gym_serializers import (
    EpisodeManagerConfig,
    GymProtocolError,
    parse_action_proposal,
    serialize_tool_spec,
)
from pgcompany.env_adapters._slot_pool import ManagedEpisode as _ManagedEpisode
from pgcompany.env_adapters._slot_pool import OverlaySlotPool
from pgcompany.env_adapters.shell_randomizer import RandomizedShellBundle
from pgcompany.env_adapters.split_firewall import (
    BoundedParetoTracker,
    DecomposedRLVRReward,
    ManifestFramework,
    PairedParetoSummary,
    SplitProtectionError,
    SplitTagFirewall,
    TaskCatalog,
    decompose_verification_reward,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever

_MAX_CLOSED_TOMBSTONES = 10_000
_STEP_INFRA_EXCEPTIONS: tuple[type[BaseException], ...] = (*_TRANSIENT_INFRA_ERRORS, LLMError)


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
        shell_bundle: RandomizedShellBundle | None = None,
        verifier: SQLTaskVerifier | None = None,
        retriever: PgHybridRetriever | None = None,
    ) -> None:
        self._cfg = config or EpisodeManagerConfig()
        self._firewall = SplitTagFirewall(
            self._cfg.access_mode,
            allow_eval_holdout=self._cfg.allow_eval_holdout,
        )
        self._catalog = catalog if catalog is not None else TaskCatalog()
        self._registry = registry or build_default_registry()
        self._shell_bundle = shell_bundle
        self._shell_profile = shell_bundle.profile if shell_bundle is not None else shell_profile
        self._verifier = verifier or SQLTaskVerifier()
        self._retriever = retriever or PgHybridRetriever(allow_cache_write=False)
        self._owned_pool, self._conn_factory = _sp.build_pool_conn_factory(
            dsn, conn_factory, self._cfg
        )

        self._mgr_lock = asyncio.Lock()
        self._episodes: dict[str, _ManagedEpisode] = {}
        self._inflight_resets: int = 0
        self._closed_tombstones: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._slots = OverlaySlotPool(
            self._conn_factory, truncate_threshold=self._cfg.slot_truncate_threshold
        )
        self._pareto_tracker = BoundedParetoTracker(max_groups=self._cfg.max_pareto_groups)
        self._reaped_count: int = 0
        self._reaper_task: asyncio.Task[None] | None = None
        self._extra_reap_hook: Callable[[], Awaitable[None]] | None = None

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

    async def reset(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Start one isolated RLVR episode inside a pooled ``UNLOGGED`` overlay branch."""
        return await self._reset_one(payload, pre_reserved=False)

    async def _reset_one(
        self,
        payload: Mapping[str, Any],
        *,
        pre_reserved: bool,
    ) -> dict[str, Any]:
        reserved = pre_reserved
        committed = False
        slot_id: int | None = None
        try:
            allow_reactive = self._cfg.reactive_responder_factory is not None
            anchor, contract, _hint_pack, task_id, auto_verify = _gs.resolve_reset_spec(
                payload,
                catalog=self._catalog,
                firewall=self._firewall,
                allow_inline_contracts=self._cfg.allow_inline_contracts,
                allow_reactive_sim=allow_reactive,
            )
            catalog_entry = self._catalog.get(task_id) if task_id is not None else None
            eff_refresh, preloaded_turns = _gs.parse_reset_runtime_options(
                payload,
                default_refresh_on_write=self._cfg.refresh_observation_on_write,
                allow_client_preloaded_context=(
                    self._cfg.allow_client_preloaded_context or self._cfg.allow_inline_contracts
                ),
                catalog_preloaded_context_turns=(
                    catalog_entry.preloaded_context_turns if catalog_entry is not None else ()
                ),
            )
            raw_max_steps = payload.get("max_steps", self._cfg.max_steps_per_episode)
            if type(raw_max_steps) is not int or raw_max_steps < 1:
                raise GymProtocolError(400, "INVALID_REQUEST", "max_steps must be an integer >= 1")
            max_steps = min(raw_max_steps, self._cfg.max_steps_per_episode)

            if not reserved:
                async with self._mgr_lock:
                    if len(self._episodes) + self._inflight_resets >= self._cfg.max_active_episodes:
                        raise GymProtocolError(
                            429,
                            "CAPACITY_EXCEEDED",
                            f"Active episode limit reached ({self._cfg.max_active_episodes})",
                        )
                    self._inflight_resets += 1
                    reserved = True

            slot_id = await self._slots.acquire()
            episode_id = f"ep-{uuid.uuid4().hex[:16]}"
            ep, obs = await asyncio.to_thread(
                _sp.open_episode_branch_sync,
                self._conn_factory,
                firewall=self._firewall,
                registry=self._registry,
                shell_profile=self._shell_profile,
                shell_bundle=self._shell_bundle,
                verifier=self._verifier,
                cfg=self._cfg,
                anchor=anchor,
                contract=contract,
                task_id=task_id,
                auto_verify_on_done=auto_verify,
                episode_id=episode_id,
                slot_id=slot_id,
                max_steps=max_steps,
                refresh_observation_on_write=eff_refresh,
                preloaded_context_turns=preloaded_turns,
            )
            async with self._mgr_lock:
                self._episodes[episode_id] = ep
                self._inflight_resets = max(0, self._inflight_resets - 1)
                committed = True
        except (SplitProtectionError, GymProtocolError):
            if slot_id is not None:
                await self._slots.rollback_acquire(slot_id)
            raise
        except Exception as exc:
            if slot_id is not None:
                await self._slots.rollback_acquire(slot_id)
            mapped = _gs.translate_reset_exception(exc, stage="reset")
            if mapped is not None:
                raise mapped from exc
            raise
        finally:
            if reserved and not committed:
                async with self._mgr_lock:
                    self._inflight_resets = max(0, self._inflight_resets - 1)

        return _gs.build_reset_response_payload(
            episode_id=episode_id,
            obs=obs,
            task_id=task_id,
            contract=contract,
            domain_pack=ep.domain_pack,
            anchor=anchor,
            branch=ep.branch,
            prefix_sha256=ep.session.prefix_sha256,
            system_prompt=ep.session.system_prompt_text,
            visible_tools=ep.session.visible_tools,
            refresh_observation_on_write=eff_refresh,
            preloaded_context_turns=preloaded_turns,
        )

    async def batch_reset(self, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Atomically validate ALL split_tags & reserve capacity BEFORE opening ANY episode."""
        if not items:
            raise GymProtocolError(400, "INVALID_REQUEST", "items must be a non-empty list")

        parsed_specs = _gs.validate_batch_reset_items(
            items,
            catalog=self._catalog,
            firewall=self._firewall,
            allow_inline_contracts=self._cfg.allow_inline_contracts,
            allow_reactive_sim=self._cfg.reactive_responder_factory is not None,
        )

        # Stage 2: Atomic DB split_tag check across ALL companies in ONE short read-only txn
        try:
            await asyncio.to_thread(
                _sp.verify_batch_db_splits_sync, self._conn_factory, self._firewall, parsed_specs
            )
        except (SplitProtectionError, GymProtocolError):
            raise
        except Exception as exc:
            mapped = _gs.translate_reset_exception(exc, stage="batch split check")
            if mapped is not None:
                raise mapped from exc
            raise

        async with self._mgr_lock:
            used = len(self._episodes) + self._inflight_resets
            if used + len(items) > self._cfg.max_active_episodes:
                raise GymProtocolError(
                    429,
                    "CAPACITY_EXCEEDED",
                    f"Batch of {len(items)} exceeds remaining capacity "
                    f"({max(0, self._cfg.max_active_episodes - used)})",
                )
            self._inflight_resets += len(items)

        # Stage 3: Concurrent branch creation & session resets (rollback opened eps on error)
        outcomes = await asyncio.gather(
            *(self._reset_one(item, pre_reserved=True) for item in items),
            return_exceptions=True,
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
        _gs.validate_client_command_id(
            proposal.command_id,
            episode_id=ep.episode_id,
            allow_client_command_id=self._cfg.allow_client_command_id,
        )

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
                # Run natively on the main event loop so loop-bound LLMProvider / AIMDGate
                # responders work seamlessly; LocalEnvSession offloads blocking psycopg I/O.
                outcome = await ep.session.step(proposal)
            except _STEP_INFRA_EXCEPTIONS as exc:
                infra = InfraErrorInfo(
                    error_type=type(exc).__name__,
                    message=str(exc),
                    retryable=(exc.retryable if isinstance(exc, LLMError) else True),
                )
                ep.session.record_infra_error(infra, tool_name=proposal.tool_name)
                ep.had_infra_error = True
                ep.last_infra_error = infra
                return _gs.build_step_infra_error_payload(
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
            return _gs.build_step_response_payload(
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

    def _record_and_build_verify_error(
        self, ep: _ManagedEpisode, contract: TaskContract, infra: InfraErrorInfo | None
    ) -> dict[str, Any]:
        payload = _gs.build_env_error_verify_payload(
            episode_id=ep.episode_id, task_id=contract.task_id, infra_error=infra
        )
        _sp.record_pareto_observation(
            self._pareto_tracker,
            ep,
            contract,
            execution_status="env_error",
            overall_passed=None,
            safe_reward=None,
        )
        ep.last_verification = payload
        return payload

    async def _verify_locked(
        self,
        ep: _ManagedEpisode,
        contract: TaskContract,
    ) -> dict[str, Any]:
        if ep.had_infra_error:
            return self._record_and_build_verify_error(ep, contract, ep.last_infra_error)
        try:
            ver: VerificationResult = await asyncio.to_thread(
                asyncio.run, ep.session.verify(contract)
            )
        except _TRANSIENT_INFRA_ERRORS as exc:
            infra = InfraErrorInfo(error_type=type(exc).__name__, message=str(exc), retryable=True)
            ep.had_infra_error = True
            ep.last_infra_error = infra
            return self._record_and_build_verify_error(ep, contract, infra)

        decomposed: DecomposedRLVRReward | None = decompose_verification_reward(ver)
        ep.last_verification_obj = ver
        payload = _gs.build_verify_response_payload(
            episode_id=ep.episode_id,
            task_id=contract.task_id,
            ver=ver,
            decomposed=decomposed,
            last_infra_error=ep.last_infra_error,
            expose_check_messages=self._cfg.expose_check_messages,
        )
        _sp.record_pareto_observation(
            self._pareto_tracker,
            ep,
            contract,
            execution_status=ver.execution_status,
            overall_passed=decomposed.overall_passed if decomposed is not None else None,
            safe_reward=decomposed.safe_outcome_reward if decomposed is not None else None,
        )
        ep.last_verification = payload
        return payload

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
            contract = _sp.resolve_verify_contract(
                ep, task_id=task_id, catalog=self._catalog, firewall=self._firewall
            )
            return await self._verify_locked(ep, contract)

    async def _run_readonly_in_episode(
        self,
        episode_id: str,
        label: str,
        fn: Callable[[_ManagedEpisode, int], dict[str, Any]],
    ) -> dict[str, Any]:
        ep = await self._require_active_episode(episode_id)
        async with ep.lock:
            if ep.closed:
                raise GymProtocolError(
                    409, "EPISODE_CLOSED", f"Episode {ep.episode_id!r} is closed."
                )
            if ep.session.done:
                raise GymProtocolError(
                    409,
                    "EPISODE_DONE",
                    f"Episode {ep.episode_id!r} is already terminated (done=True); call verify "
                    "or close.",
                )
            if ep.side_channel_reads >= ep.max_steps:
                raise GymProtocolError(
                    429,
                    "READ_BUDGET_EXCEEDED",
                    f"Episode {ep.episode_id!r} reached side-channel read budget "
                    f"({ep.max_steps} call(s)); submit final_response or verify.",
                )
            ep.last_activity_mono = time.monotonic()
            cur_seq = ep.session.snapshot_state().current_seq
            try:
                res = await asyncio.to_thread(fn, ep, cur_seq)
                ep.side_channel_reads += 1
                return res
            except GymProtocolError:
                ep.side_channel_reads += 1
                raise
            except _TRANSIENT_INFRA_ERRORS as exc:
                raise GymProtocolError(
                    503,
                    "INFRA_ERROR",
                    f"{label} infrastructure failure ({type(exc).__name__}): {exc}",
                    details={"execution_status": "env_error", "reward": None, "retryable": True},
                ) from exc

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
        q = query_text.strip()
        return await self._run_readonly_in_episode(
            episode_id,
            "Search",
            lambda ep, seq: _sp.run_episode_search_sync(
                self._conn_factory,
                self._retriever,
                episode_id=ep.episode_id,
                anchor=ep.anchor,
                branch=ep.branch,
                snapshot_seq=seq,
                query_text=q,
                limit=limit,
                enable_vector=enable_vector,
            ),
        )

    async def read_record_page_episode(
        self,
        episode_id: str,
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Execute audited ACL-enforced ``read_record_page`` inside the episode's branch."""
        args_copy = dict(raw_args)
        return await self._run_readonly_in_episode(
            episode_id,
            "Read page",
            lambda ep, seq: _sp.run_episode_read_page_sync(
                self._conn_factory,
                episode_id=ep.episode_id,
                anchor=ep.anchor,
                branch=ep.branch,
                snapshot_seq=seq,
                raw_args=args_copy,
                session=ep.session,
            ),
        )

    async def explore_episode(
        self,
        episode_id: str,
        *,
        tool_name: Literal["list_records", "list_obligations", "lookup_directory"],
        raw_args: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Execute audited ``list_records`` / ``list_obligations`` / ``lookup_directory``."""
        if not self._cfg.enable_retrieval_tools:
            raise GymProtocolError(
                403,
                "RETRIEVAL_DISABLED",
                "Structured exploration endpoints require "
                "EpisodeManagerConfig(enable_retrieval_tools=True)",
            )
        args_copy = dict(raw_args)
        return await self._run_readonly_in_episode(
            episode_id,
            tool_name,
            lambda ep, seq: _sp.run_episode_exploration_sync(
                self._conn_factory,
                tool_name=tool_name,
                episode_id=ep.episode_id,
                anchor=ep.anchor,
                branch=ep.branch,
                snapshot_seq=seq,
                raw_args=args_copy,
                session=ep.session,
            ),
        )

    async def list_public_tasks(self) -> tuple[dict[str, Any], ...]:
        """List public task descriptors cross-checked live against DB ``split_tag``."""
        try:
            return await asyncio.to_thread(
                _sp.list_public_tasks_verified_sync,
                self._conn_factory,
                self._catalog,
                self._firewall,
            )
        except _TRANSIENT_INFRA_ERRORS as exc:
            raise GymProtocolError(
                503,
                "INFRA_ERROR",
                f"Task listing DB check failed ({type(exc).__name__}): {exc}",
                details={"retryable": True},
            ) from exc

    async def state(self, episode_id: str | None = None) -> dict[str, Any]:
        """Return episode state (or aggregate server state when ``episode_id is None``)."""
        if episode_id is None:
            s_act, s_dir, s_pend = await self._slots.snapshot_counts()
            async with self._mgr_lock:
                return _gs.build_server_aggregate_state(
                    access_mode=self._firewall.access_mode,
                    active_episodes=len(self._episodes),
                    inflight_resets=self._inflight_resets,
                    max_active_episodes=self._cfg.max_active_episodes,
                    closed_episodes_tracked=len(self._closed_tombstones),
                    reaped_episodes=self._reaped_count,
                    registered_tasks=len(self._catalog),
                    slot_active_counts=s_act,
                    slot_dirty_counts=s_dir,
                    slot_pending_release_counts=s_pend,
                )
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
            return _sp.build_state_from_episode(ep)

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
                        409, "EPISODE_ALREADY_CLOSED", f"Episode {eid!r} was already closed."
                    )
                raise GymProtocolError(404, "EPISODE_NOT_FOUND", f"Unknown episode_id {eid!r}")
            del self._episodes[eid]
            self._closed_tombstones[eid] = _sp.build_tombstone_from_episode(
                ep, current_seq=ep.anchor.snapshot_seq, reason=reason
            )
            while len(self._closed_tombstones) > _MAX_CLOSED_TOMBSTONES:
                self._closed_tombstones.popitem(last=False)

        async with ep.lock:
            ep.closed = True
            st = ep.session.snapshot_state()
            final_tombstone = _sp.build_tombstone_from_episode(
                ep, current_seq=st.current_seq, reason=reason
            )
            await asyncio.to_thread(asyncio.run, ep.session.release())

        async with self._mgr_lock:
            if eid in self._closed_tombstones:
                self._closed_tombstones[eid] = final_tombstone

        truncated = await self._slots.release_branch_and_recycle(
            ep.branch, truncate_if_idle=truncate_if_slot_idle
        )
        return {
            "episode_id": eid,
            "closed": True,
            "close_reason": reason,
            "slot_id": ep.branch.slot_id,
            "slot_truncated": truncated,
        }

    async def reap_expired_episodes(self, *, ttl_seconds: float | None = None) -> list[str]:
        """Close idle episodes exceeding TTL, retry pending releases, and recycle idle slots."""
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
        if self._extra_reap_hook is not None:
            with contextlib.suppress(Exception):
                await self._extra_reap_hook()
        return reaped

    def start_reaper(
        self,
        *,
        extra_reap_hook: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if extra_reap_hook is not None:
            self._extra_reap_hook = extra_reap_hook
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
        contracts = _gs.resolve_manifest_contracts(self._catalog, self._firewall, task_ids)
        try:
            return await asyncio.to_thread(
                _sp.build_manifest_sync,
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
            raise GymProtocolError(503, "INFRA_ERROR", f"Manifest DB error: {exc}") from exc

    def pareto_summary(self) -> PairedParetoSummary:
        return self._pareto_tracker.summary()

    def get_active_visible_tools(self, episode_id: str) -> tuple[ToolShellSpec, ...]:
        ep = self._episodes.get(episode_id)
        if ep is None or ep.closed:
            return ()
        return ep.session.visible_tools

    async def export_episode_artifact(
        self, episode_id: str, *, facets: QualityFacets | None = None
    ) -> TrajectoryArtifact:
        """Build a ``TrajectoryArtifact`` directly from a verified active episode (TC-P2->P3)."""
        ep = await self._require_active_episode(episode_id)
        async with ep.lock:
            if ep.last_verification_obj is None:
                raise GymProtocolError(
                    409, "EPISODE_NOT_VERIFIED", f"Call verify() before exporting {episode_id!r}"
                )
            return _sp.build_episode_artifact(
                session=ep.session,
                episode_id=ep.episode_id,
                task_id=ep.task_id,
                contract=ep.contract,
                verification=ep.last_verification_obj,
                shell_profile=self._shell_profile,
                facets=facets,
            )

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
