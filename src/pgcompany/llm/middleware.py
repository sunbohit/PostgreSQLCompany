"""Composable in-process LLM middleware chain (TC-11 / Plan 07; M6 TC-28 gateway seam).

Middleware layers (outermost -> innermost):
  1. ``CompanyBudgetGuardMiddleware`` — per-``company_id`` USD & token hard circuit breaker.
  2. ``PinAndFallbackMiddleware`` — enforces ``pinned=True`` strict lock; optional explicit
     fallback traversal on retryable failures / active cooldowns.
  3. ``RetryCooldownMiddleware`` — obeys ``429 Retry-After`` cooldowns, bounded exponential
     backoff on transient 5xx/timeouts, and ``total_request_timeout_seconds`` wall-clock cap.
  4. ``UsageAndAuditMiddleware`` — 12-bucket logarithmic latency histogram aligned with
     ``llm_usage_buckets``, authorized ``LLMAuditHook`` seam for TC-13, and strictly
     zero-body / zero-secret diagnostic logging.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from pgcompany.contracts.config import BudgetConfig, LLMConfig, LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import (
    LLMAuditHook,
    LLMAuditRecord,
    LLMBudgetExceededError,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)

logger = logging.getLogger("pgcompany.llm")

ClockFn = Callable[[], float]
SleepFn = Callable[[float], Awaitable[None]]

# 12-bucket logarithmic latency bounds (ms) matching llm_usage_buckets.latency_hist
LATENCY_BUCKET_BOUNDS_MS: tuple[float, ...] = (
    50.0,
    100.0,
    200.0,
    400.0,
    800.0,
    1_600.0,
    3_200.0,
    6_400.0,
    12_800.0,
    25_600.0,
    51_200.0,
)


def latency_bucket_index(latency_ms: float) -> int:
    """Map latency in milliseconds into one of 12 logarithmic histogram buckets ``[0..11]``."""
    for idx, bound in enumerate(LATENCY_BUCKET_BOUNDS_MS):
        if latency_ms <= bound:
            return idx
    return len(LATENCY_BUCKET_BOUNDS_MS)


@dataclass
class _CompanySpend:
    usd: float = 0.0
    tokens: int = 0
    calls: int = 0


class CompanyBudgetLedger:
    """Concurrency-safe per-company USD & token spend ledger enforcing ``OQ-03`` hard caps."""

    def __init__(
        self,
        *,
        max_usd_per_company: float | None = None,
        max_tokens_per_company: int | None = None,
    ) -> None:
        self._max_usd = max_usd_per_company
        self._max_tokens = max_tokens_per_company
        self._lock = threading.Lock()
        self._spent: dict[UUID | None, _CompanySpend] = {}

    @classmethod
    def from_budget_config(cls, cfg: BudgetConfig | None) -> CompanyBudgetLedger:
        if cfg is None or cfg.mode == "stub_zero_cost":
            return cls(max_usd_per_company=None, max_tokens_per_company=None)
        return cls(
            max_usd_per_company=cfg.max_usd_per_company,
            max_tokens_per_company=cfg.max_tokens_per_company,
        )

    def get_spend(self, company_id: UUID | None) -> tuple[float, int, int]:
        """Return ``(usd, tokens, calls)`` spent for ``company_id``."""
        with self._lock:
            s = self._spent.get(company_id)
            if s is None:
                return 0.0, 0, 0
            return s.usd, s.tokens, s.calls

    def check_pre_call(self, company_id: UUID | None, *, profile_id: str | None = None) -> None:
        with self._lock:
            s = self._spent.get(company_id)
            if s is None:
                return
            if self._max_usd is not None and s.usd >= self._max_usd:
                raise LLMBudgetExceededError(
                    f"Company {company_id} USD budget exhausted "
                    f"({s.usd:.6f} >= {self._max_usd:.6f} USD)",
                    company_id=company_id,
                    spent_usd=s.usd,
                    spent_tokens=s.tokens,
                    profile_id=profile_id,
                )
            if self._max_tokens is not None and s.tokens >= self._max_tokens:
                raise LLMBudgetExceededError(
                    f"Company {company_id} token budget exhausted "
                    f"({s.tokens} >= {self._max_tokens} tokens)",
                    company_id=company_id,
                    spent_usd=s.usd,
                    spent_tokens=s.tokens,
                    profile_id=profile_id,
                )

    def record_usage(
        self,
        company_id: UUID | None,
        usage: LLMUsage,
        *,
        provider_id: str | None = None,
        profile_id: str | None = None,
    ) -> None:
        with self._lock:
            s = self._spent.setdefault(company_id, _CompanySpend())
            s.usd = round(s.usd + usage.estimated_cost_usd, 8)
            s.tokens += usage.total_tokens
            s.calls += 1
            if self._max_usd is not None and s.usd > self._max_usd:
                raise LLMBudgetExceededError(
                    f"Company {company_id} exceeded max_usd_per_company "
                    f"({s.usd:.6f} > {self._max_usd:.6f} USD)",
                    company_id=company_id,
                    spent_usd=s.usd,
                    spent_tokens=s.tokens,
                    provider_id=provider_id,
                    profile_id=profile_id,
                )
            if self._max_tokens is not None and s.tokens > self._max_tokens:
                raise LLMBudgetExceededError(
                    f"Company {company_id} exceeded max_tokens_per_company "
                    f"({s.tokens} > {self._max_tokens} tokens)",
                    company_id=company_id,
                    spent_usd=s.usd,
                    spent_tokens=s.tokens,
                    provider_id=provider_id,
                    profile_id=profile_id,
                )


@dataclass
class UsageBucketSnapshot:
    calls: int = 0
    errors: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_hist: tuple[int, ...] = (0,) * 12


class UsageHistogramCollector:
    """In-process usage & 12-bucket latency aggregator matching ``llm_usage_buckets`` keys."""

    def __init__(self, *, source_id: str = "local") -> None:
        self._source_id = source_id
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, UUID | None, str, str], list[int | float]] = {}
        self._hists: dict[tuple[str, UUID | None, str, str], list[int]] = {}

    def record_success(self, request: LLMRequest, response: LLMResponse) -> None:
        key = (self._source_id, request.company_id, response.served_model, request.caller_family)
        b_idx = latency_bucket_index(response.latency_ms)
        u = response.usage
        with self._lock:
            row = self._buckets.setdefault(key, [0, 0, 0, 0, 0, 0, 0, 0.0])
            row[0] = int(row[0]) + 1
            row[2] = int(row[2]) + u.input_tokens
            row[3] = int(row[3]) + u.cached_tokens
            row[4] = int(row[4]) + u.cache_write_tokens
            row[5] = int(row[5]) + u.output_tokens
            row[6] = int(row[6]) + u.reasoning_tokens
            row[7] = round(float(row[7]) + u.estimated_cost_usd, 8)
            hist = self._hists.setdefault(key, [0] * 12)
            hist[b_idx] += 1

    def record_error(self, request: LLMRequest, *, served_model: str) -> None:
        key = (self._source_id, request.company_id, served_model, request.caller_family)
        with self._lock:
            row = self._buckets.setdefault(key, [0, 0, 0, 0, 0, 0, 0, 0.0])
            row[1] = int(row[1]) + 1
            self._hists.setdefault(key, [0] * 12)

    def snapshot(self) -> dict[tuple[str, UUID | None, str, str], UsageBucketSnapshot]:
        with self._lock:
            return {
                k: UsageBucketSnapshot(
                    calls=int(v[0]),
                    errors=int(v[1]),
                    input_tokens=int(v[2]),
                    cached_tokens=int(v[3]),
                    cache_write_tokens=int(v[4]),
                    output_tokens=int(v[5]),
                    reasoning_tokens=int(v[6]),
                    estimated_cost_usd=float(v[7]),
                    latency_hist=tuple(self._hists[k]),
                )
                for k, v in self._buckets.items()
            }


class ProfileExecutor(Protocol):
    """Internal seam executing one completion request against a concrete ``profile_id``."""

    async def execute_profile(self, profile_id: str, request: LLMRequest) -> LLMResponse: ...


class UsageAndAuditMiddleware:
    """Records usage histograms, invokes optional ``LLMAuditHook``, and logs metadata ONLY."""

    def __init__(
        self,
        inner: ProfileExecutor,
        *,
        llm_cfg: LLMConfig,
        collector: UsageHistogramCollector,
        audit_hook: LLMAuditHook | None = None,
    ) -> None:
        self._inner = inner
        self._cfg = llm_cfg
        self._collector = collector
        self._audit_hook = audit_hook

    async def execute_profile(self, profile_id: str, request: LLMRequest) -> LLMResponse:
        profile = self._cfg.profiles[profile_id]
        provider = self._cfg.providers[profile.provider]
        try:
            resp = await self._inner.execute_profile(profile_id, request)
        except LLMError as exc:
            self._collector.record_error(request, served_model=profile.effective_deployment)
            logger.debug(
                "llm_call_error profile=%s provider=%s dialect=%s err=%s status=%s retryable=%s",
                profile_id,
                profile.provider,
                provider.dialect,
                type(exc).__name__,
                exc.status_code,
                exc.retryable,
            )
            if self._audit_hook is not None:
                self._audit_hook(
                    LLMAuditRecord(
                        company_id=request.company_id,
                        caller_family=request.caller_family,
                        provider_id=profile.provider,
                        profile_id=profile_id,
                        dialect=provider.dialect,
                        requested_model=profile.effective_deployment,
                        served_model=profile.effective_deployment,
                        latency_ms=0.0,
                        usage=LLMUsage(),
                        stop_reason="error",
                        request_id=None,
                        raw_response_text="",
                        tool_calls=(),
                        error_type=type(exc).__name__,
                    )
                )
            raise

        self._collector.record_success(request, resp)
        # Strictly ZERO prompt/response bodies and ZERO headers or secrets even at DEBUG!
        logger.debug(
            "llm_call_ok profile=%s provider=%s dialect=%s served_model=%s "
            "latency_ms=%.1f in_tok=%d cached_tok=%d out_tok=%d cost_usd=%.6f stop=%s",
            resp.profile_id,
            resp.provider_id,
            resp.dialect,
            resp.served_model,
            resp.latency_ms,
            resp.usage.input_tokens,
            resp.usage.cached_tokens,
            resp.usage.output_tokens,
            resp.usage.estimated_cost_usd,
            resp.stop_reason,
        )
        if self._audit_hook is not None:
            self._audit_hook(
                LLMAuditRecord(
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
                    error_type=None,
                )
            )
        return resp


class RetryCooldownMiddleware:
    """Enforces 429 ``Retry-After`` cooldowns, bounded 5xx backoff & total wall-clock timeout."""

    def __init__(
        self,
        inner: ProfileExecutor,
        *,
        llm_cfg: LLMConfig,
        clock: ClockFn = time.monotonic,
        sleeper: SleepFn = asyncio.sleep,
        base_backoff_seconds: float = 0.5,
    ) -> None:
        self._inner = inner
        self._cfg = llm_cfg
        self._clock = clock
        self._sleeper = sleeper
        self._base_backoff = base_backoff_seconds
        self._cooldown_until: dict[str, float] = {}

    def cooldown_remaining(self, profile_id: str) -> float:
        """Return remaining 429 cooldown seconds for ``profile_id`` (``0.0`` if ready)."""
        until = self._cooldown_until.get(profile_id, 0.0)
        return max(0.0, until - self._clock())

    def _provider_for(self, profile_id: str) -> tuple[LLMProfileConfig, LLMProviderConfig]:
        prof = self._cfg.profiles[profile_id]
        return prof, self._cfg.providers[prof.provider]

    async def execute_profile(self, profile_id: str, request: LLMRequest) -> LLMResponse:
        prof, prov = self._provider_for(profile_id)
        deadline = self._clock() + prov.total_request_timeout_seconds

        # Respect active 429 cooldown without blind retry storms!
        active_cd = self.cooldown_remaining(profile_id)
        if active_cd > 0.0:
            raise LLMRateLimitError(
                f"[{prof.provider}/{profile_id}] Profile cooling down for {active_cd:.2f}s "
                "after prior HTTP 429",
                provider_id=prof.provider,
                profile_id=profile_id,
                retry_after_seconds=active_cd,
            )

        max_attempts = prov.max_retries + 1
        last_err: LLMError | None = None
        for attempt in range(max_attempts):
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                raise LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Total request timeout "
                    f"({prov.total_request_timeout_seconds:.1f}s) exhausted",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
            try:
                return await asyncio.wait_for(
                    self._inner.execute_profile(profile_id, request),
                    timeout=remaining,
                )
            except TimeoutError as exc:
                last_err = LLMTimeoutError(
                    f"[{prof.provider}/{profile_id}] Wall-clock timeout exceeded",
                    provider_id=prof.provider,
                    profile_id=profile_id,
                )
                if attempt + 1 >= max_attempts:
                    raise last_err from exc
                wait_s = min(self._base_backoff * (2**attempt), max(0.0, deadline - self._clock()))
                if wait_s <= 0.0:
                    raise last_err from exc
                await self._sleeper(wait_s)
            except LLMError as exc:
                if not exc.retryable:
                    raise
                last_err = exc
                if isinstance(exc, LLMRateLimitError):
                    cd = (
                        exc.retry_after_seconds
                        if exc.retry_after_seconds is not None
                        else self._base_backoff * (2**attempt)
                    )
                    self._cooldown_until[profile_id] = max(
                        self._cooldown_until.get(profile_id, 0.0),
                        self._clock() + cd,
                    )
                    # If Retry-After exceeds remaining deadline or retries, fail immediately
                    # (preserving cooldown for PinAndFallbackMiddleware / caller).
                    rem_after = deadline - self._clock()
                    if attempt + 1 >= max_attempts or cd <= 0.0 or cd >= rem_after:
                        raise
                    await self._sleeper(cd)
                else:
                    if attempt + 1 >= max_attempts:
                        raise
                    wait_s = self._base_backoff * (2**attempt)
                    if wait_s >= (deadline - self._clock()):
                        raise
                    await self._sleeper(wait_s)

        if last_err is not None:
            raise last_err
        raise LLMTimeoutError(
            f"[{prof.provider}/{profile_id}] Retry loop exhausted without response",
            provider_id=prof.provider,
            profile_id=profile_id,
        )


class PinAndFallbackMiddleware:
    """Resolves target profile, locks ``pinned=True``, and traverses fallbacks when allowed."""

    def __init__(
        self,
        inner: ProfileExecutor,
        *,
        llm_cfg: LLMConfig,
        role_map: dict[str, str],
    ) -> None:
        self._inner = inner
        self._cfg = llm_cfg
        self._roles = role_map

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

    async def complete(self, request: LLMRequest) -> LLMResponse:
        primary_id = self.resolve_profile_id(request)
        primary = self._cfg.profiles[primary_id]
        effective_pinned = bool(request.pinned) or primary.pinned

        if effective_pinned or not primary.fallbacks:
            return await self._inner.execute_profile(primary_id, request)

        candidates = (primary_id, *primary.fallbacks)
        last_retryable: LLMError | None = None
        for pid in candidates:
            try:
                return await self._inner.execute_profile(pid, request)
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
    """Outermost ``LLMProvider`` wrapper enforcing per-company USD & token hard limits."""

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
