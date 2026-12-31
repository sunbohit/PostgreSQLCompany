"""Per-``(provider_id, deployment)`` AIMD concurrency gate & single-probe cooldown pacing (TC-27).

Strictly obeys ``R9-LLM-PURE-TRANSPORT`` (stdlib + ``pgcompany.contracts.*`` +
``pgcompany.llm._telemetry`` only). Uses ``asyncio.Condition`` + dynamic ``(in_flight, limit)``
instead of ``asyncio.Semaphore`` so concurrency can shrink multiplicatively on HTTP 429 and
recover additively after consecutive 200 successes, while strictly permitting at most ONE
recovery probe request after a 429 cooldown expires (zero thundering-herd ``notify_all()``).
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pgcompany.contracts.llm import LLMRateLimitError, LLMTimeoutError
from pgcompany.llm._telemetry import (
    ClockFn,
    CooldownTracker,
    system_jitter_uniform,
)

SleepFn = Callable[[float], Awaitable[None]]
SyncSleepFn = Callable[[float], None]
StaggerFn = Callable[[float, float], float]


def default_cooldown_stagger(active_cd: float, max_extra: float) -> float:
    """Small SystemRandom stagger in ``[0, min(0.05, 0.2*cd, max_extra)]`` to desync wakeups."""
    if max_extra <= 0.0 or active_cd <= 0.0:
        return 0.0
    cap = min(0.05, active_cd * 0.2, max_extra)
    return system_jitter_uniform(0.0, cap)


@dataclass(frozen=True)
class AIMDStateSnapshot:
    """Observable read-only snapshot of one ``(provider_id, deployment)`` AIMD gate."""

    provider_id: str
    deployment: str
    limit: int
    max_limit: int
    min_limit: int
    in_flight: int
    probe_required: bool
    probe_in_flight: bool
    consecutive_successes: int
    total_429_reductions: int
    total_probes_sent: int
    total_additive_increases: int


@dataclass(frozen=True)
class AIMDLease:
    """Active concurrency lease returned by ``AIMDConcurrencyController.acquire()``."""

    provider_id: str
    deployment: str
    is_probe: bool
    cooldown_waited_seconds: float = 0.0


@dataclass
class _DeploymentAIMDState:
    max_limit: int
    min_limit: int
    limit: int
    recovery_successes: int
    in_flight: int = 0
    probe_required: bool = False
    probe_in_flight: bool = False
    consecutive_successes: int = 0
    fast_fail_waiters: int = 0
    total_429_reductions: int = 0
    total_probes_sent: int = 0
    total_additive_increases: int = 0
    loop: asyncio.AbstractEventLoop | None = None
    cond: asyncio.Condition | None = None

    def get_condition(self) -> asyncio.Condition:
        running = asyncio.get_running_loop()
        if self.cond is None or self.loop is not running:
            self.loop = running
            self.cond = asyncio.Condition()
        return self.cond


class AIMDConcurrencyController:
    """Adaptive AIMD + single-probe recovery controller per ``(provider, deployment)``."""

    def __init__(
        self,
        *,
        max_limit: int = 16,
        initial_limit: int | None = None,
        min_limit: int = 1,
        recovery_successes: int = 3,
        stagger_fn: StaggerFn = default_cooldown_stagger,
    ) -> None:
        if type(max_limit) is not int or max_limit < 1:
            raise ValueError(f"AIMD max_limit must be an int >= 1, got {max_limit!r}")
        if type(min_limit) is not int or min_limit < 1 or min_limit > max_limit:
            raise ValueError(
                f"AIMD min_limit must be an int in [1, {max_limit}], got {min_limit!r}"
            )
        eff_init = max_limit if initial_limit is None else initial_limit
        if type(eff_init) is not int or not (min_limit <= eff_init <= max_limit):
            raise ValueError(
                f"AIMD initial_limit must be an int in [{min_limit}, {max_limit}], got {eff_init!r}"
            )
        if type(recovery_successes) is not int or recovery_successes < 1:
            raise ValueError(
                f"AIMD recovery_successes must be an int >= 1, got {recovery_successes!r}"
            )
        self._max_limit = max_limit
        self._initial_limit = eff_init
        self._min_limit = min_limit
        self._recovery_successes = recovery_successes
        self._stagger_fn = stagger_fn
        self._meta_lock = threading.Lock()
        self._states: dict[tuple[str, str], _DeploymentAIMDState] = {}

    def _get_state(self, provider_id: str, deployment: str) -> _DeploymentAIMDState:
        key = (provider_id, deployment)
        with self._meta_lock:
            st = self._states.get(key)
            if st is None:
                st = _DeploymentAIMDState(
                    max_limit=self._max_limit,
                    min_limit=self._min_limit,
                    limit=self._initial_limit,
                    recovery_successes=self._recovery_successes,
                )
                self._states[key] = st
            return st

    def snapshot(self, provider_id: str, deployment: str) -> AIMDStateSnapshot:
        st = self._get_state(provider_id, deployment)
        return AIMDStateSnapshot(
            provider_id=provider_id,
            deployment=deployment,
            limit=st.limit,
            max_limit=st.max_limit,
            min_limit=st.min_limit,
            in_flight=st.in_flight,
            probe_required=st.probe_required,
            probe_in_flight=st.probe_in_flight,
            consecutive_successes=st.consecutive_successes,
            total_429_reductions=st.total_429_reductions,
            total_probes_sent=st.total_probes_sent,
            total_additive_increases=st.total_additive_increases,
        )

    def _raise_cooldown_error(
        self,
        *,
        provider_id: str,
        profile_id: str,
        deployment: str,
        active_cd: float,
        reason: str = "cooling down",
    ) -> LLMRateLimitError:
        return LLMRateLimitError(
            f"[{provider_id}/{profile_id}] Deployment {deployment!r} {reason} for "
            f"{active_cd:.2f}s after prior HTTP 429",
            provider_id=provider_id,
            profile_id=profile_id,
            retry_after_seconds=active_cd,
        )

    async def _relay_wakeup(self, st: _DeploymentAIMDState, cond: asyncio.Condition) -> None:
        """Pass wakeup baton to the next waiter if an alerted caller aborted before acquiring."""
        async with cond:
            if st.probe_required:
                if st.in_flight == 0 and not st.probe_in_flight:
                    cond.notify(1)
            elif st.in_flight < st.limit:
                cond.notify(1)

    async def acquire(
        self,
        *,
        provider_id: str,
        profile_id: str,
        deployment: str,
        deadline: float,
        wait_for_cooldown: bool,
        max_cooldown_wait_s: float,
        already_waited_s: float,
        cooldowns: CooldownTracker,
        clock: ClockFn = time.monotonic,
        sleeper: SleepFn = asyncio.sleep,
    ) -> AIMDLease:
        """Wait out cooldown (when allowed) and acquire an AIMD / single-probe execution slot."""
        st = self._get_state(provider_id, deployment)
        waited = already_waited_s
        woke_from_cond = False

        try:
            while True:
                active_cd = cooldowns.remaining(provider_id, deployment)
                if active_cd > 0.0:
                    if not wait_for_cooldown:
                        raise self._raise_cooldown_error(
                            provider_id=provider_id,
                            profile_id=profile_id,
                            deployment=deployment,
                            active_cd=active_cd,
                        )
                    remaining = deadline - clock()
                    cd_budget = max_cooldown_wait_s - waited
                    if active_cd > cd_budget or active_cd >= remaining:
                        raise self._raise_cooldown_error(
                            provider_id=provider_id,
                            profile_id=profile_id,
                            deployment=deployment,
                            active_cd=active_cd,
                        )
                    max_extra = max(0.0, min(remaining - active_cd - 1e-4, cd_budget - active_cd))
                    stagger = max(0.0, min(max_extra, self._stagger_fn(active_cd, max_extra)))
                    sleep_s = active_cd + stagger
                    await sleeper(sleep_s)
                    waited += sleep_s
                    continue

                cond = st.get_condition()
                async with cond:
                    # Re-check cooldown inside the lock in case another worker just recorded a 429
                    inner_cd = cooldowns.remaining(provider_id, deployment)
                    if inner_cd > 0.0:
                        continue

                    if st.probe_required:
                        if not st.probe_in_flight and st.in_flight == 0:
                            st.probe_in_flight = True
                            st.in_flight += 1
                            st.total_probes_sent += 1
                            return AIMDLease(
                                provider_id=provider_id,
                                deployment=deployment,
                                is_probe=True,
                                cooldown_waited_seconds=waited,
                            )
                        if not wait_for_cooldown:
                            raise self._raise_cooldown_error(
                                provider_id=provider_id,
                                profile_id=profile_id,
                                deployment=deployment,
                                active_cd=max(inner_cd, 0.01),
                                reason="cooling down (single recovery probe in flight)",
                            )
                    elif st.in_flight < st.limit:
                        st.in_flight += 1
                        return AIMDLease(
                            provider_id=provider_id,
                            deployment=deployment,
                            is_probe=False,
                            cooldown_waited_seconds=waited,
                        )

                    rem = deadline - clock()
                    if rem <= 0.0:
                        raise LLMTimeoutError(
                            f"[{provider_id}/{profile_id}] Total request timeout exhausted while "
                            "waiting for AIMD concurrency slot",
                            provider_id=provider_id,
                            profile_id=profile_id,
                        )
                    if not wait_for_cooldown:
                        st.fast_fail_waiters += 1
                    try:
                        await asyncio.wait_for(cond.wait(), timeout=rem)
                        woke_from_cond = True
                    except TimeoutError as exc:
                        woke_from_cond = True
                        raise LLMTimeoutError(
                            f"[{provider_id}/{profile_id}] Wall-clock timeout waiting for "
                            "AIMD slot",
                            provider_id=provider_id,
                            profile_id=profile_id,
                        ) from exc
                    except BaseException:
                        woke_from_cond = True
                        raise
                    finally:
                        if not wait_for_cooldown:
                            st.fast_fail_waiters = max(0, st.fast_fail_waiters - 1)
        except BaseException:
            if woke_from_cond:
                await self._relay_wakeup(st, st.get_condition())
            raise

    async def release(
        self,
        lease: AIMDLease,
        *,
        succeeded: bool,
        rate_limited: bool,
    ) -> None:
        """Release an AIMD lease, update concurrency limits, and wake bounded waiters."""
        st = self._get_state(lease.provider_id, lease.deployment)
        cond = st.get_condition()
        async with cond:
            st.in_flight = max(0, st.in_flight - 1)
            if lease.is_probe:
                st.probe_in_flight = False

            if rate_limited:
                self._apply_rate_limit_locked(st)
                if st.fast_fail_waiters > 0:
                    cond.notify_all()
                else:
                    cond.notify(1)
            elif succeeded:
                if lease.is_probe:
                    st.probe_required = False
                self._apply_success_locked(st)
                if st.probe_required:
                    if st.in_flight == 0 and not st.probe_in_flight:
                        cond.notify(1)
                else:
                    avail = max(1, st.limit - st.in_flight)
                    cond.notify(avail)
            else:
                cond.notify(1)

    def _apply_rate_limit_locked(self, st: _DeploymentAIMDState) -> None:
        new_limit = max(st.min_limit, st.limit // 2)
        if new_limit < st.limit or not st.probe_required:
            st.total_429_reductions += 1
        st.limit = new_limit
        st.consecutive_successes = 0
        st.probe_required = True

    def _apply_success_locked(self, st: _DeploymentAIMDState) -> None:
        st.consecutive_successes += 1
        if st.consecutive_successes >= st.recovery_successes:
            st.consecutive_successes = 0
            if st.limit < st.max_limit:
                st.limit += 1
                st.total_additive_increases += 1

    def wait_for_cooldown_sync(
        self,
        *,
        provider_id: str,
        profile_id: str,
        deployment: str,
        deadline: float,
        wait_for_cooldown: bool,
        max_cooldown_wait_s: float,
        already_waited_s: float,
        cooldowns: CooldownTracker,
        clock: ClockFn = time.monotonic,
        sync_sleeper: SyncSleepFn = time.sleep,
    ) -> float:
        """Sync cooldown-wait mirror for ``execute_profile_sync`` / ``run_auxiliary_sync``."""
        waited = already_waited_s
        while True:
            active_cd = cooldowns.remaining(provider_id, deployment)
            if active_cd <= 0.0:
                return waited
            if not wait_for_cooldown:
                raise self._raise_cooldown_error(
                    provider_id=provider_id,
                    profile_id=profile_id,
                    deployment=deployment,
                    active_cd=active_cd,
                )
            remaining = deadline - clock()
            cd_budget = max_cooldown_wait_s - waited
            if active_cd > cd_budget or active_cd >= remaining:
                raise self._raise_cooldown_error(
                    provider_id=provider_id,
                    profile_id=profile_id,
                    deployment=deployment,
                    active_cd=active_cd,
                )
            max_extra = max(0.0, min(remaining - active_cd - 1e-4, cd_budget - active_cd))
            stagger = max(0.0, min(max_extra, self._stagger_fn(active_cd, max_extra)))
            sleep_s = active_cd + stagger
            sync_sleeper(sleep_s)
            waited += sleep_s

    def record_sync_outcome(
        self,
        provider_id: str,
        deployment: str,
        *,
        succeeded: bool,
        rate_limited: bool,
    ) -> None:
        """Update AIMD limit state from synchronous auxiliary/profile calls."""
        st = self._get_state(provider_id, deployment)
        with self._meta_lock:
            if rate_limited:
                self._apply_rate_limit_locked(st)
            elif succeeded:
                st.probe_required = False
                self._apply_success_locked(st)


__all__ = [
    "AIMDConcurrencyController",
    "AIMDLease",
    "AIMDStateSnapshot",
    "SleepFn",
    "StaggerFn",
    "SyncSleepFn",
    "default_cooldown_stagger",
]
