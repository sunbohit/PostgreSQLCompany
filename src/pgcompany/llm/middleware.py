"""Composable in-process LLM middleware chain (TC-11 / Plan 07; M6 TC-28 gateway seam).

Middleware layers (outermost -> innermost):
  1. ``CompanyBudgetGuardMiddleware`` — fail-closed ``stub_zero_cost`` block + OQ-03 caps.
  2. ``PinAndFallbackMiddleware`` — enforces ``pinned=True`` lock; expands multi-hop acyclic
     fallback DAG under one shared wall-clock deadline and switches immediately on 429.
  3. ``RetryCooldownMiddleware`` — shared ``(provider_id, deployment)`` 429 cooldown tracker,
     jittered backoff & total deadline shared across Chat, Embedding, and Rerank.
  4. ``UsageAndAuditMiddleware`` — 1:1 aligned with ``llm_usage_buckets`` (``ok_200``,
     ``err_429``, ``err_5xx``, ``err_timeout`` + real error latency) & zero-body DEBUG logging.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Protocol
from uuid import UUID

from pgcompany.contracts.config import LLMConfig, LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import (
    LLMAuditHook,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)
from pgcompany.llm._aimd import (
    AIMDConcurrencyController,
    AIMDLease,
    AIMDStateSnapshot,
    SleepFn,
    StaggerFn,
    SyncSleepFn,
    default_cooldown_stagger,
)
from pgcompany.llm._aux_middleware import (
    execute_profile_sync_impl,
    run_auxiliary_async_impl,
    run_auxiliary_sync_impl,
)
from pgcompany.llm._telemetry import (
    LATENCY_BUCKET_BOUNDS_MS,
    ClockFn,
    CompanyBudgetLedger,
    CooldownTracker,
    JitterFn,
    UsageBucketSnapshot,
    UsageHistogramCollector,
    classify_error_bucket,
    default_jitter,
    emit_error_telemetry,
    emit_success_telemetry,
    latency_bucket_index,
    system_jitter_uniform,
)


class ProfileExecutor(Protocol):
    """Pluggable async profile executor seam (replaced by M7 TC-33 GatewayTransport)."""

    async def execute_profile(self, profile_id: str, request: LLMRequest) -> LLMResponse: ...


class SyncProfileExecutor(Protocol):
    """Pluggable synchronous profile executor seam for ``execute_profile_sync`` (TC-27)."""

    def execute_profile_sync(self, profile_id: str, request: LLMRequest) -> LLMResponse: ...


class UsageAndAuditMiddleware:
    """Records usage histograms (with real error latency), audit hook & zero-body DEBUG logs."""

    def __init__(
        self,
        inner: ProfileExecutor,
        *,
        llm_cfg: LLMConfig,
        collector: UsageHistogramCollector,
        audit_hook: LLMAuditHook | None = None,
        clock: ClockFn = time.monotonic,
        sync_inner: SyncProfileExecutor | None = None,
    ) -> None:
        self._inner = inner
        self._sync_inner = sync_inner
        self._cfg = llm_cfg
        self._collector = collector
        self._audit_hook = audit_hook
        self._clock = clock

    async def execute_profile(self, profile_id: str, request: LLMRequest) -> LLMResponse:
        profile = self._cfg.profiles[profile_id]
        provider = self._cfg.providers[profile.provider]
        start = self._clock()
        try:
            resp = await self._inner.execute_profile(profile_id, request)
        except LLMError as exc:
            elapsed_ms = max(0.0, (self._clock() - start) * 1000.0)
            emit_error_telemetry(
                collector=self._collector,
                audit_hook=self._audit_hook,
                company_id=request.company_id,
                caller_family=request.caller_family,
                provider_id=profile.provider,
                profile_id=profile_id,
                dialect=provider.dialect,
                deployment=profile.effective_deployment,
                latency_ms=elapsed_ms,
                error=exc,
            )
            raise

        emit_success_telemetry(
            collector=self._collector,
            audit_hook=self._audit_hook,
            company_id=request.company_id,
            caller_family=request.caller_family,
            provider_id=resp.provider_id,
            profile_id=resp.profile_id,
            dialect=resp.dialect,
            requested_model=resp.requested_model,
            served_model=resp.served_model,
            latency_ms=resp.latency_ms,
            usage=resp.usage,
            stop_reason=resp.stop_reason,
            request_id=resp.request_id,
            raw_response_text=resp.text,
            tool_calls=resp.tool_calls,
        )
        return resp

    def execute_profile_sync(self, profile_id: str, request: LLMRequest) -> LLMResponse:
        if self._sync_inner is None:
            raise NotImplementedError(
                "SyncProfileExecutor is not configured on UsageAndAuditMiddleware"
            )
        profile = self._cfg.profiles[profile_id]
        provider = self._cfg.providers[profile.provider]
        start = self._clock()
        try:
            resp = self._sync_inner.execute_profile_sync(profile_id, request)
        except LLMError as exc:
            elapsed_ms = max(0.0, (self._clock() - start) * 1000.0)
            emit_error_telemetry(
                collector=self._collector,
                audit_hook=self._audit_hook,
                company_id=request.company_id,
                caller_family=request.caller_family,
                provider_id=profile.provider,
                profile_id=profile_id,
                dialect=provider.dialect,
                deployment=profile.effective_deployment,
                latency_ms=elapsed_ms,
                error=exc,
            )
            raise

        emit_success_telemetry(
            collector=self._collector,
            audit_hook=self._audit_hook,
            company_id=request.company_id,
            caller_family=request.caller_family,
            provider_id=resp.provider_id,
            profile_id=resp.profile_id,
            dialect=resp.dialect,
            requested_model=resp.requested_model,
            served_model=resp.served_model,
            latency_ms=resp.latency_ms,
            usage=resp.usage,
            stop_reason=resp.stop_reason,
            request_id=resp.request_id,
            raw_response_text=resp.text,
            tool_calls=resp.tool_calls,
        )
        return resp


class RetryCooldownMiddleware:
    """Shared ``(provider_id, deployment)`` AIMD + 429 cooldown + single-probe retry (TC-27)."""

    def __init__(
        self,
        inner: ProfileExecutor,
        *,
        llm_cfg: LLMConfig,
        cooldowns: CooldownTracker,
        collector: UsageHistogramCollector,
        audit_hook: LLMAuditHook | None = None,
        clock: ClockFn = time.monotonic,
        sleeper: SleepFn = asyncio.sleep,
        sync_sleeper: SyncSleepFn = time.sleep,
        jitter_fn: JitterFn = default_jitter,
        base_backoff_seconds: float = 0.5,
        aimd: AIMDConcurrencyController | None = None,
        max_cooldown_wait_s: float | None = None,
        sync_inner: SyncProfileExecutor | None = None,
    ) -> None:
        if max_cooldown_wait_s is not None and max_cooldown_wait_s < 0.0:
            raise ValueError(f"max_cooldown_wait_s must be >= 0.0, got {max_cooldown_wait_s!r}")
        self._inner = inner
        self._sync_inner: SyncProfileExecutor | None = sync_inner or (
            inner if isinstance(inner, UsageAndAuditMiddleware) else None
        )
        self._cfg = llm_cfg
        self.cooldowns = cooldowns
        self.aimd: AIMDConcurrencyController = aimd or AIMDConcurrencyController()
        self._max_cooldown_wait_s = max_cooldown_wait_s
        self._collector = collector
        self._audit_hook = audit_hook
        self._clock = clock
        self._sleeper = sleeper
        self._sync_sleeper = sync_sleeper
        self._jitter_fn = jitter_fn
        self._base_backoff = base_backoff_seconds

    def cooldown_remaining(self, profile_id: str) -> float:
        """Return remaining 429 cooldown seconds for ``profile_id``'s ``(provider, deployment)``."""
        prof = self._cfg.profiles[profile_id]
        return self.cooldowns.remaining(prof.provider, prof.effective_deployment)

    def _provider_for(self, profile_id: str) -> tuple[LLMProfileConfig, LLMProviderConfig]:
        prof = self._cfg.profiles[profile_id]
        return prof, self._cfg.providers[prof.provider]

    def _resolve_max_cooldown_wait(
        self,
        prov: LLMProviderConfig,
        *,
        request_override: float | None = None,
        call_override: float | None = None,
    ) -> float:
        if request_override is not None:
            return float(request_override)
        if call_override is not None:
            return float(call_override)
        if self._max_cooldown_wait_s is not None:
            return float(self._max_cooldown_wait_s)
        return float(prov.max_cooldown_wait_seconds)

    def _emit_local_error(
        self,
        *,
        prof: LLMProfileConfig,
        prov: LLMProviderConfig,
        profile_id: str,
        company_id: UUID | None,
        caller_family: str,
        error: LLMError,
        latency_ms: float = 0.0,
    ) -> None:
        emit_error_telemetry(
            collector=self._collector,
            audit_hook=self._audit_hook,
            company_id=company_id,
            caller_family=caller_family,
            provider_id=prof.provider,
            profile_id=profile_id,
            dialect=prov.dialect,
            deployment=prof.effective_deployment,
            latency_ms=latency_ms,
            error=error,
        )

    def _record_429_and_check_retry(
        self,
        exc: LLMRateLimitError,
        *,
        rl_attempt: int,
        max_rl_retries: int,
        deadline: float,
        max_cd_wait_s: float,
        waited_s: float,
        prof: LLMProfileConfig,
        wait_for_cooldown: bool,
        prefer_fallback_on_429: bool,
    ) -> bool:
        """Record 429 cooldown and return whether caller should loop and wait via AIMD gate."""
        cd = (
            exc.retry_after_seconds
            if exc.retry_after_seconds is not None
            else self._jitter_fn(self._base_backoff * (2**rl_attempt))
        )
        self.cooldowns.record(prof.provider, prof.effective_deployment, cd)
        if prefer_fallback_on_429 or not wait_for_cooldown:
            return False
        if max_rl_retries <= 0 or rl_attempt >= max_rl_retries:
            return False
        rem = deadline - self._clock()
        cd_budget = max_cd_wait_s - waited_s
        return cd > 0.0 and cd <= cd_budget and cd < rem

    def _compute_non_429_retry_wait(
        self,
        exc: LLMError,
        *,
        attempt: int,
        max_retries: int,
        deadline: float,
    ) -> float | None:
        if not exc.retryable or attempt >= max_retries:
            return None
        wait_s = self._jitter_fn(self._base_backoff * (2**attempt))
        if wait_s <= 0.0 or wait_s >= (deadline - self._clock()):
            return None
        return wait_s

    async def execute_profile(
        self,
        profile_id: str,
        request: LLMRequest,
        *,
        deadline: float | None = None,
        prefer_fallback_on_429: bool = False,
        wait_for_cooldown: bool | None = None,
        max_cooldown_wait_s: float | None = None,
    ) -> LLMResponse:
        prof, prov = self._provider_for(profile_id)
        deployment = prof.effective_deployment
        eff_deadline = (
            deadline if deadline is not None else self._clock() + prov.total_request_timeout_seconds
        )
        eff_wait = (not prefer_fallback_on_429) if wait_for_cooldown is None else wait_for_cooldown
        eff_max_cd = self._resolve_max_cooldown_wait(
            prov,
            request_override=request.max_cooldown_wait_s,
            call_override=max_cooldown_wait_s,
        )
        max_rl_retries = max(prov.max_retries, 4) if prov.max_retries > 0 else 0
        other_attempt = 0
        rl_attempt = 0
        waited_cd_s = 0.0

        while True:
            try:
                lease = await self.aimd.acquire(
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    deployment=deployment,
                    deadline=eff_deadline,
                    wait_for_cooldown=eff_wait,
                    max_cooldown_wait_s=eff_max_cd,
                    already_waited_s=waited_cd_s,
                    cooldowns=self.cooldowns,
                    clock=self._clock,
                    sleeper=self._sleeper,
                )
            except LLMError as gate_err:
                self._emit_local_error(
                    prof=prof,
                    prov=prov,
                    profile_id=profile_id,
                    company_id=request.company_id,
                    caller_family=request.caller_family,
                    error=gate_err,
                )
                raise

            waited_cd_s = lease.cooldown_waited_seconds
            remaining = eff_deadline - self._clock()
            if remaining <= 0.0:
                await self.aimd.release(lease, succeeded=False, rate_limited=False)
                t_err = LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Total request timeout exhausted",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
                self._emit_local_error(
                    prof=prof,
                    prov=prov,
                    profile_id=profile_id,
                    company_id=request.company_id,
                    caller_family=request.caller_family,
                    error=t_err,
                )
                raise t_err

            start_a = self._clock()
            succeeded = False
            rate_limited = False
            try:
                resp = await asyncio.wait_for(
                    self._inner.execute_profile(profile_id, request),
                    timeout=remaining,
                )
                succeeded = True
                return resp
            except TimeoutError as exc:
                elapsed_ms = max(0.0, (self._clock() - start_a) * 1000.0)
                t_err = LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Wall-clock timeout exceeded",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
                self._emit_local_error(
                    prof=prof,
                    prov=prov,
                    profile_id=profile_id,
                    company_id=request.company_id,
                    caller_family=request.caller_family,
                    error=t_err,
                    latency_ms=elapsed_ms,
                )
                wait_s = self._compute_non_429_retry_wait(
                    t_err,
                    attempt=other_attempt,
                    max_retries=prov.max_retries,
                    deadline=eff_deadline,
                )
                if wait_s is None:
                    raise t_err from exc
                other_attempt += 1
            except LLMRateLimitError as exc:
                rate_limited = True
                should_retry = self._record_429_and_check_retry(
                    exc,
                    rl_attempt=rl_attempt,
                    max_rl_retries=max_rl_retries,
                    deadline=eff_deadline,
                    max_cd_wait_s=eff_max_cd,
                    waited_s=waited_cd_s,
                    prof=prof,
                    wait_for_cooldown=eff_wait,
                    prefer_fallback_on_429=prefer_fallback_on_429,
                )
                if not should_retry:
                    raise
                rl_attempt += 1
                wait_s = 0.0
            except LLMError as exc:
                wait_s = self._compute_non_429_retry_wait(
                    exc,
                    attempt=other_attempt,
                    max_retries=prov.max_retries,
                    deadline=eff_deadline,
                )
                if wait_s is None:
                    raise
                other_attempt += 1
            finally:
                await self.aimd.release(lease, succeeded=succeeded, rate_limited=rate_limited)

            if wait_s > 0.0:
                await self._sleeper(wait_s)

    def execute_profile_sync(
        self,
        profile_id: str,
        request: LLMRequest,
        *,
        deadline: float | None = None,
        prefer_fallback_on_429: bool = False,
        wait_for_cooldown: bool | None = None,
        max_cooldown_wait_s: float | None = None,
    ) -> LLMResponse:
        """Synchronous completion entrypoint sharing 429 cooldown wait, AIMD state & retries."""
        return execute_profile_sync_impl(
            self,
            profile_id,
            request,
            deadline=deadline,
            prefer_fallback_on_429=prefer_fallback_on_429,
            wait_for_cooldown=wait_for_cooldown,
            max_cooldown_wait_s=max_cooldown_wait_s,
        )

    async def run_auxiliary_async[T](
        self,
        *,
        profile_id: str,
        company_id: UUID | None,
        caller_family: str,
        budget_ledger: CompanyBudgetLedger,
        call_fn: Callable[[], Awaitable[tuple[T, LLMUsage, str, float, str | None]]],
        wait_for_cooldown: bool = True,
        max_cooldown_wait_s: float | None = None,
    ) -> T:
        """Execute async Embedding/Rerank through shared budget, AIMD, cooldown & telemetry."""
        return await run_auxiliary_async_impl(
            self,
            profile_id=profile_id,
            company_id=company_id,
            caller_family=caller_family,
            budget_ledger=budget_ledger,
            call_fn=call_fn,
            wait_for_cooldown=wait_for_cooldown,
            max_cooldown_wait_s=max_cooldown_wait_s,
        )

    def run_auxiliary_sync[T](
        self,
        *,
        profile_id: str,
        company_id: UUID | None,
        caller_family: str,
        budget_ledger: CompanyBudgetLedger,
        call_fn: Callable[[], tuple[T, LLMUsage, str, float, str | None]],
        wait_for_cooldown: bool = True,
        max_cooldown_wait_s: float | None = None,
    ) -> T:
        """Execute sync Embedding/Rerank through shared budget, cooldown wait, AIMD & telemetry."""
        return run_auxiliary_sync_impl(
            self,
            profile_id=profile_id,
            company_id=company_id,
            caller_family=caller_family,
            budget_ledger=budget_ledger,
            call_fn=call_fn,
            wait_for_cooldown=wait_for_cooldown,
            max_cooldown_wait_s=max_cooldown_wait_s,
        )


class PinAndFallbackMiddleware:
    """Resolves profile, locks ``pinned=True``, expands multi-hop DAG under one deadline."""

    def __init__(
        self,
        inner: RetryCooldownMiddleware,
        *,
        llm_cfg: LLMConfig,
        role_map: dict[str, str],
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._inner = inner
        self._cfg = llm_cfg
        self._roles = role_map
        self._clock = clock

    def resolve_profile_id(self, request: LLMRequest) -> str:
        if request.profile_id is not None:
            if request.profile_id not in self._cfg.profiles:
                raise ValueError(f"Unknown LLM profile_id={request.profile_id!r}")
            return request.profile_id
        role = request.role or "actor_default"
        target = self._roles.get(role)
        if target is None:
            raise ValueError(f"Unknown LLM role={role!r} (configured roles: {sorted(self._roles)})")
        return target

    def expand_fallback_chain(self, primary_id: str) -> tuple[str, ...]:
        """Expand acyclic multi-hop fallback DAG in deterministic pre-order (deduped)."""
        ordered: list[str] = []
        seen: set[str] = set()

        def _visit(pid: str) -> None:
            if pid in seen:
                return
            seen.add(pid)
            ordered.append(pid)
            for nxt in self._cfg.profiles[pid].fallbacks:
                _visit(nxt)

        _visit(primary_id)
        return tuple(ordered)

    async def complete(self, request: LLMRequest) -> LLMResponse:
        primary_id = self.resolve_profile_id(request)
        primary = self._cfg.profiles[primary_id]
        primary_prov = self._cfg.providers[primary.provider]
        effective_pinned = bool(request.pinned) or primary.pinned
        shared_deadline = self._clock() + primary_prov.total_request_timeout_seconds

        if effective_pinned or not primary.fallbacks:
            return await self._inner.execute_profile(
                primary_id,
                request,
                deadline=shared_deadline,
                prefer_fallback_on_429=False,
                wait_for_cooldown=True,
            )

        candidates = self.expand_fallback_chain(primary_id)
        last_retryable: LLMError | None = None
        for idx, pid in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            try:
                return await self._inner.execute_profile(
                    pid,
                    request,
                    deadline=shared_deadline,
                    prefer_fallback_on_429=has_next,
                    wait_for_cooldown=not has_next,
                )
            except LLMError as exc:
                if not exc.retryable:
                    raise
                last_retryable = exc
        if last_retryable is not None:
            raise last_retryable
        raise LLMTimeoutError(
            f"All fallback candidates failed for profile {primary_id!r}",
            profile_id=primary_id,
        )


class CompanyBudgetGuardMiddleware:
    """Outermost ``LLMProvider`` wrapper enforcing fail-closed stub_zero_cost & OQ-03 caps."""

    def __init__(
        self,
        router: PinAndFallbackMiddleware,
        *,
        ledger: CompanyBudgetLedger,
        close_fn: Callable[[], Awaitable[None]],
    ) -> None:
        self._router = router
        self._ledger = ledger
        self._close_fn = close_fn

    async def complete(self, request: LLMRequest) -> LLMResponse:
        target_pid = self._router.resolve_profile_id(request)
        self._ledger.check_pre_call(request.company_id, profile_id=target_pid)
        resp = await self._router.complete(request)
        self._ledger.record_usage(
            request.company_id,
            resp.usage,
            provider_id=resp.provider_id,
            profile_id=resp.profile_id,
        )
        return resp

    async def aclose(self) -> None:
        await self._close_fn()


__all__ = [
    "LATENCY_BUCKET_BOUNDS_MS",
    "AIMDConcurrencyController",
    "AIMDLease",
    "AIMDStateSnapshot",
    "ClockFn",
    "CompanyBudgetGuardMiddleware",
    "CompanyBudgetLedger",
    "CooldownTracker",
    "JitterFn",
    "PinAndFallbackMiddleware",
    "ProfileExecutor",
    "RetryCooldownMiddleware",
    "SleepFn",
    "StaggerFn",
    "SyncProfileExecutor",
    "SyncSleepFn",
    "UsageAndAuditMiddleware",
    "UsageBucketSnapshot",
    "UsageHistogramCollector",
    "classify_error_bucket",
    "default_cooldown_stagger",
    "default_jitter",
    "latency_bucket_index",
    "system_jitter_uniform",
]
