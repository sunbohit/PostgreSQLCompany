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
)

SleepFn = Callable[[float], Awaitable[None]]
SyncSleepFn = Callable[[float], None]


class ProfileExecutor(Protocol):
    """Pluggable profile executor seam (replaced by M6 TC-28 GatewayTransport)."""

    async def execute_profile(self, profile_id: str, request: LLMRequest) -> LLMResponse: ...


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
    ) -> None:
        self._inner = inner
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


class RetryCooldownMiddleware:
    """Shared ``(provider_id, deployment)`` 429 cooldown + jittered retry + global deadline."""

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
    ) -> None:
        self._inner = inner
        self._cfg = llm_cfg
        self.cooldowns = cooldowns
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

    def _check_cooldown_or_raise(
        self,
        *,
        prof: LLMProfileConfig,
        prov: LLMProviderConfig,
        profile_id: str,
        company_id: UUID | None,
        caller_family: str,
    ) -> None:
        deployment = prof.effective_deployment
        active_cd = self.cooldowns.remaining(prof.provider, deployment)
        if active_cd <= 0.0:
            return
        cd_err = LLMRateLimitError(
            f"[{prof.provider}/{profile_id}] Deployment {deployment!r} cooling down for "
            f"{active_cd:.2f}s after prior HTTP 429",
            provider_id=prof.provider,
            profile_id=profile_id,
            retry_after_seconds=active_cd,
        )
        emit_error_telemetry(
            collector=self._collector,
            audit_hook=self._audit_hook,
            company_id=company_id,
            caller_family=caller_family,
            provider_id=prof.provider,
            profile_id=profile_id,
            dialect=prov.dialect,
            deployment=deployment,
            latency_ms=0.0,
            error=cd_err,
        )
        raise cd_err

    def _compute_retry_wait(
        self,
        exc: LLMError,
        *,
        attempt: int,
        max_attempts: int,
        deadline: float,
        prof: LLMProfileConfig,
        prefer_fallback_on_429: bool,
    ) -> float | None:
        """Return sleep seconds before next retry, or ``None`` if caller should raise now."""
        if not exc.retryable:
            return None
        if isinstance(exc, LLMRateLimitError):
            cd = (
                exc.retry_after_seconds
                if exc.retry_after_seconds is not None
                else self._jitter_fn(self._base_backoff * (2**attempt))
            )
            self.cooldowns.record(prof.provider, prof.effective_deployment, cd)
            if prefer_fallback_on_429:
                return None
            rem_after = deadline - self._clock()
            if attempt + 1 >= max_attempts or cd <= 0.0 or cd >= rem_after:
                return None
            return cd
        if attempt + 1 >= max_attempts:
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
    ) -> LLMResponse:
        prof, prov = self._provider_for(profile_id)
        deployment = prof.effective_deployment
        eff_deadline = (
            deadline if deadline is not None else self._clock() + prov.total_request_timeout_seconds
        )
        self._check_cooldown_or_raise(
            prof=prof,
            prov=prov,
            profile_id=profile_id,
            company_id=request.company_id,
            caller_family=request.caller_family,
        )

        max_attempts = prov.max_retries + 1
        last_err: LLMError | None = None
        for attempt in range(max_attempts):
            remaining = eff_deadline - self._clock()
            if remaining <= 0.0:
                t_err = LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Total request timeout exhausted",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
                emit_error_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=request.company_id,
                    caller_family=request.caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    deployment=deployment,
                    latency_ms=0.0,
                    error=t_err,
                )
                raise t_err
            start_a = self._clock()
            try:
                return await asyncio.wait_for(
                    self._inner.execute_profile(profile_id, request),
                    timeout=remaining,
                )
            except TimeoutError as exc:
                elapsed_ms = max(0.0, (self._clock() - start_a) * 1000.0)
                last_err = LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Wall-clock timeout exceeded",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
                emit_error_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=request.company_id,
                    caller_family=request.caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    deployment=deployment,
                    latency_ms=elapsed_ms,
                    error=last_err,
                )
                wait_s = self._compute_retry_wait(
                    last_err,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    deadline=eff_deadline,
                    prof=prof,
                    prefer_fallback_on_429=False,
                )
                if wait_s is None:
                    raise last_err from exc
                await self._sleeper(wait_s)
            except LLMError as exc:
                last_err = exc
                wait_s = self._compute_retry_wait(
                    exc,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    deadline=eff_deadline,
                    prof=prof,
                    prefer_fallback_on_429=prefer_fallback_on_429,
                )
                if wait_s is None:
                    raise
                await self._sleeper(wait_s)

        if last_err is not None:
            raise last_err
        raise LLMTimeoutError(
            f"[{prof.provider}/{profile_id}] Retry loop exhausted without response",
            provider_id=prof.provider,
            profile_id=profile_id,
        )

    async def run_auxiliary_async[T](
        self,
        *,
        profile_id: str,
        company_id: UUID | None,
        caller_family: str,
        budget_ledger: CompanyBudgetLedger,
        call_fn: Callable[[], Awaitable[tuple[T, LLMUsage, str, float, str | None]]],
    ) -> T:
        """Execute async Embedding/Rerank through shared budget, cooldown, retry & telemetry."""
        prof, prov = self._provider_for(profile_id)
        deployment = prof.effective_deployment
        budget_ledger.check_pre_call(company_id, provider_id=prof.provider, profile_id=profile_id)
        deadline = self._clock() + prov.total_request_timeout_seconds
        self._check_cooldown_or_raise(
            prof=prof,
            prov=prov,
            profile_id=profile_id,
            company_id=company_id,
            caller_family=caller_family,
        )

        max_attempts = prov.max_retries + 1
        last_err: LLMError | None = None
        for attempt in range(max_attempts):
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                t_err = LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Total timeout exhausted",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
                emit_error_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    deployment=deployment,
                    latency_ms=0.0,
                    error=t_err,
                )
                raise t_err
            start_a = self._clock()
            try:
                value, usage, served, lat_ms, req_id = await asyncio.wait_for(
                    call_fn(), timeout=remaining
                )
            except TimeoutError as exc:
                elapsed_ms = max(0.0, (self._clock() - start_a) * 1000.0)
                last_err = LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Wall-clock timeout exceeded",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
                emit_error_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    deployment=deployment,
                    latency_ms=elapsed_ms,
                    error=last_err,
                )
                wait_s = self._compute_retry_wait(
                    last_err,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    deadline=deadline,
                    prof=prof,
                    prefer_fallback_on_429=False,
                )
                if wait_s is None:
                    raise last_err from exc
                await self._sleeper(wait_s)
            except LLMError as exc:
                elapsed_ms = max(0.0, (self._clock() - start_a) * 1000.0)
                emit_error_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    deployment=deployment,
                    latency_ms=elapsed_ms,
                    error=exc,
                )
                last_err = exc
                wait_s = self._compute_retry_wait(
                    exc,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    deadline=deadline,
                    prof=prof,
                    prefer_fallback_on_429=False,
                )
                if wait_s is None:
                    raise
                await self._sleeper(wait_s)
            else:
                emit_success_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    requested_model=deployment,
                    served_model=served,
                    latency_ms=lat_ms,
                    usage=usage,
                    stop_reason="ok",
                    request_id=req_id,
                )
                budget_ledger.record_usage(
                    company_id, usage, provider_id=prof.provider, profile_id=profile_id
                )
                return value

        if last_err is not None:
            raise last_err
        raise LLMTimeoutError(
            f"[{prof.provider}/{profile_id}] Auxiliary retry loop exhausted",
            provider_id=prof.provider,
            profile_id=profile_id,
        )

    def run_auxiliary_sync[T](
        self,
        *,
        profile_id: str,
        company_id: UUID | None,
        caller_family: str,
        budget_ledger: CompanyBudgetLedger,
        call_fn: Callable[[], tuple[T, LLMUsage, str, float, str | None]],
    ) -> T:
        """Execute sync Embedding/Rerank through shared budget, cooldown, retry & telemetry."""
        prof, prov = self._provider_for(profile_id)
        deployment = prof.effective_deployment
        budget_ledger.check_pre_call(company_id, provider_id=prof.provider, profile_id=profile_id)
        deadline = self._clock() + prov.total_request_timeout_seconds
        self._check_cooldown_or_raise(
            prof=prof,
            prov=prov,
            profile_id=profile_id,
            company_id=company_id,
            caller_family=caller_family,
        )

        max_attempts = prov.max_retries + 1
        last_err: LLMError | None = None
        for attempt in range(max_attempts):
            if self._clock() >= deadline:
                t_err = LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Total timeout exhausted",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
                emit_error_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    deployment=deployment,
                    latency_ms=0.0,
                    error=t_err,
                )
                raise t_err
            start_a = self._clock()
            try:
                value, usage, served, lat_ms, req_id = call_fn()
            except LLMError as exc:
                elapsed_ms = max(0.0, (self._clock() - start_a) * 1000.0)
                emit_error_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    deployment=deployment,
                    latency_ms=elapsed_ms,
                    error=exc,
                )
                last_err = exc
                wait_s = self._compute_retry_wait(
                    exc,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    deadline=deadline,
                    prof=prof,
                    prefer_fallback_on_429=False,
                )
                if wait_s is None:
                    raise
                self._sync_sleeper(wait_s)
            else:
                emit_success_telemetry(
                    collector=self._collector,
                    audit_hook=self._audit_hook,
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=prof.provider,
                    profile_id=profile_id,
                    dialect=prov.dialect,
                    requested_model=deployment,
                    served_model=served,
                    latency_ms=lat_ms,
                    usage=usage,
                    stop_reason="ok",
                    request_id=req_id,
                )
                budget_ledger.record_usage(
                    company_id, usage, provider_id=prof.provider, profile_id=profile_id
                )
                return value

        if last_err is not None:
            raise last_err
        raise LLMTimeoutError(
            f"[{prof.provider}/{profile_id}] Sync auxiliary retry loop exhausted",
            provider_id=prof.provider,
            profile_id=profile_id,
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
                primary_id, request, deadline=shared_deadline, prefer_fallback_on_429=False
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
    "ClockFn",
    "CompanyBudgetGuardMiddleware",
    "CompanyBudgetLedger",
    "CooldownTracker",
    "JitterFn",
    "PinAndFallbackMiddleware",
    "ProfileExecutor",
    "RetryCooldownMiddleware",
    "SleepFn",
    "SyncSleepFn",
    "UsageAndAuditMiddleware",
    "UsageBucketSnapshot",
    "UsageHistogramCollector",
    "classify_error_bucket",
    "default_jitter",
    "latency_bucket_index",
]
