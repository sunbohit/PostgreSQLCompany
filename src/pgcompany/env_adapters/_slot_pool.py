"""Pooled ``UNLOGGED`` Overlay slot balancer & O(1) idle-slot recycler (TC-P2)."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
from typing import Any

import psycopg

from pgcompany.agents.env_session import ConnFactory, LocalEnvSession
from pgcompany.contracts.branch import OVERLAY_SLOT_COUNT, BranchScope
from pgcompany.contracts.observation import ObservationEnvelope
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import ToolShellProfile
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.env_adapters._gym_serializers import (
    EpisodeManagerConfig,
    build_search_response_payload,
)
from pgcompany.env_adapters.split_firewall import (
    ManifestFramework,
    SplitTagFirewall,
    export_rlvr_prompt_manifest,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.store.overlay_adapter import OverlayStoreAdapter


def open_episode_branch_sync(
    conn_factory: ConnFactory,
    *,
    firewall: SplitTagFirewall,
    registry: DomainPackRegistry,
    shell_profile: ToolShellProfile | None,
    verifier: SQLTaskVerifier,
    cfg: EpisodeManagerConfig,
    anchor: TaskAnchor,
    contract: TaskContract | None,
    episode_id: str,
    slot_id: int,
    max_steps: int,
) -> tuple[BranchScope, LocalEnvSession, ObservationEnvelope, str]:
    """Verify DB split_tag, allocate pooled overlay branch, and reset ``LocalEnvSession``."""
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
    session = LocalEnvSession(
        conn_factory,
        registry=registry,
        shell_profile=shell_profile,
        memory_revocation_mode=cfg.memory_revocation_mode,
        system_instructions=cfg.system_instructions,
        verifier=verifier,
        max_steps=max_steps,
        record_shown_receipts=cfg.record_shown_receipts,
        refresh_observation_on_write=cfg.refresh_observation_on_write,
        session_id=episode_id,
    )
    try:
        obs = asyncio.run(session.reset(anchor, branch=branch, step_mode="frozen_company"))
    except Exception:
        with contextlib.suppress(Exception), conn_factory() as c_clean:
            OverlayStoreAdapter.release_branch(c_clean, branch)
        raise
    return branch, session, obs, session.snapshot_state().domain_pack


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


class OverlaySlotPool:
    """Balances active episodes across the 8 pre-created ``UNLOGGED`` overlay slots.

    Relies on migration ``0011_overlay_truncate_lock`` for deadlock-free, TOCTOU-free
    ``pgcompany_truncate_overlay_slot(slot_id, force=False)`` recycling without blocking
    concurrent rollouts on other slots.
    """

    def __init__(self, conn_factory: ConnFactory, *, truncate_threshold: int = 16) -> None:
        self._conn_factory = conn_factory
        self._threshold = max(1, truncate_threshold)
        self._lock = asyncio.Lock()
        self._active: list[int] = [0] * OVERLAY_SLOT_COUNT
        self._dirty: list[int] = [0] * OVERLAY_SLOT_COUNT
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

    async def mark_released(
        self,
        slot_id: int,
        *,
        truncate_if_idle: bool = False,
    ) -> bool:
        """Record one branch release and O(1) ``TRUNCATE`` the slot when idle & dirty."""
        should_truncate = False
        async with self._lock:
            self._active[slot_id] = max(0, self._active[slot_id] - 1)
            self._dirty[slot_id] += 1
            if self._active[slot_id] == 0 and (
                truncate_if_idle or self._dirty[slot_id] >= self._threshold
            ):
                should_truncate = True
        if should_truncate:
            return await self.try_truncate_idle_slot(slot_id)
        return False

    async def try_truncate_idle_slot(self, slot_id: int) -> bool:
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
                if self._active[slot_id] == 0:
                    self._dirty[slot_id] = 0
        return ok

    async def recycle_all_idle_dirty(self) -> int:
        async with self._lock:
            idle_dirty = [
                s for s in range(OVERLAY_SLOT_COUNT) if self._active[s] == 0 and self._dirty[s] > 0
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

    async def snapshot_counts(self) -> tuple[list[int], list[int]]:
        async with self._lock:
            return list(self._active), list(self._dirty)


__all__ = [
    "OverlaySlotPool",
    "build_manifest_sync",
    "open_episode_branch_sync",
    "run_episode_search_sync",
]
