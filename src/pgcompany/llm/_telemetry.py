"""Budget ledger, shared (provider, deployment) cooldown tracker & usage histograms (TC-11).

Strictly aligned with ``0001_core_schema.py`` ``llm_usage_buckets`` columns
(``ok_200``, ``err_429``, ``err_5xx``, ``err_timeout``, ``latency_hist_12``).

Concurrency & ``company_id=None`` semantics for ``CompanyBudgetLedger``:
- Spend is checked pre-call and recorded post-call (no in-flight reservation), so N concurrent
  calls inside a TC-14 decision barrier may slightly overshoot before tripping the breaker.
- Calls with ``company_id=None`` (e.g. standalone probes) share a single unscoped bucket.
- When a single call crosses ``max_usd_per_company`` or ``max_tokens_per_company``,
  ``record_usage()`` raises ``LLMBudgetExceededError`` conservatively (OQ-03) so downstream
  simulation steps halt immediately.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from pgcompany.contracts.config import BudgetConfig
from pgcompany.contracts.llm import (
    LLMAuditHook,
    LLMAuditRecord,
    LLMBudgetExceededError,
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMToolCall,
    LLMTransientServerError,
    LLMUsage,
)

logger = logging.getLogger("pgcompany.llm")

ClockFn = Callable[[], float]
JitterFn = Callable[[float], float]

# Independent OS-backed RNG strictly isolated from Python's global ``random`` state and
# enterprise ``NamedRNGRegistry`` streams (network retries MUST NEVER perturb business RNG!).
_SYSTEM_RNG = random.SystemRandom()

# 12-bucket logarithmic latency bounds (ms) matching llm_usage_buckets.latency_hist_12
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


def default_jitter(delay_seconds: float) -> float:
    """Equal jitter ``[0.5 * d, 1.0 * d]`` via independent ``SystemRandom``."""
    if delay_seconds <= 0.0:
        return 0.0
    return delay_seconds * (0.5 + 0.5 * _SYSTEM_RNG.random())


def system_jitter_uniform(low: float, high: float) -> float:
    """Uniform jitter in ``[low, high]`` via independent ``SystemRandom``."""
    if high <= low:
        return max(0.0, low)
    return _SYSTEM_RNG.uniform(low, high)


def latency_bucket_index(latency_ms: float) -> int:
    """Map latency in milliseconds into one of 12 logarithmic histogram buckets ``[0..11]``."""
    for idx, bound in enumerate(LATENCY_BUCKET_BOUNDS_MS):
        if latency_ms <= bound:
            return idx
    return len(LATENCY_BUCKET_BOUNDS_MS)


def classify_error_bucket(exc: LLMError) -> str:
    """Classify an ``LLMError`` into ``llm_usage_buckets`` error columns."""
    if isinstance(exc, LLMRateLimitError):
        return "err_429"
    if isinstance(exc, LLMTimeoutError):
        return "err_timeout"
    if isinstance(exc, LLMTransientServerError) or (
        exc.status_code is not None and exc.status_code >= 500
    ):
        return "err_5xx"
    return "err_other"


class CooldownTracker:
    """Thread-safe 429 cooldown tracker keyed by ``(provider_id, effective_deployment)``."""

    def __init__(self, *, clock: ClockFn = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._until: dict[tuple[str, str], float] = {}

    def remaining(self, provider_id: str, deployment: str) -> float:
        key = (provider_id, deployment)
        with self._lock:
            until = self._until.get(key, 0.0)
        return max(0.0, until - self._clock())

    def record(self, provider_id: str, deployment: str, seconds: float) -> None:
        if seconds <= 0.0:
            return
        key = (provider_id, deployment)
        target = self._clock() + seconds
        with self._lock:
            prev = self._until.get(key, 0.0)
            if target > prev:
                self._until[key] = target


@dataclass
class _CompanySpend:
    usd: float = 0.0
    tokens: int = 0
    raw_tokens: int = 0
    calls: int = 0


class CompanyBudgetLedger:
    """Concurrency-safe per-company USD & token spend ledger enforcing ``OQ-03`` hard caps.

    By default discounts cached input tokens by ``cached_token_weight`` (default ``0.1``) so
    high KV-Cache hit rates (85%–93%) do not prematurely trip ``max_tokens_per_company`` while
    USD spend is still tiny; set ``strict_raw_tokens=True`` to bill raw ``total_tokens``.
    """

    def __init__(
        self,
        *,
        max_usd_per_company: float | None = None,
        max_tokens_per_company: int | None = None,
        live_allowed: bool = True,
        cached_token_weight: float = 0.1,
        strict_raw_tokens: bool = False,
    ) -> None:
        if not (0.0 <= cached_token_weight <= 1.0):
            raise ValueError(
                f"cached_token_weight must be in [0.0, 1.0], got {cached_token_weight!r}"
            )
        self._max_usd = max_usd_per_company
        self._max_tokens = max_tokens_per_company
        self._live_allowed = live_allowed
        self._cached_token_weight = float(cached_token_weight)
        self._strict_raw_tokens = bool(strict_raw_tokens)
        self._lock = threading.Lock()
        self._spent: dict[UUID | None, _CompanySpend] = {}

    @property
    def live_allowed(self) -> bool:
        return self._live_allowed

    @property
    def cached_token_weight(self) -> float:
        return self._cached_token_weight

    @property
    def strict_raw_tokens(self) -> bool:
        return self._strict_raw_tokens

    @classmethod
    def from_budget_config(cls, cfg: BudgetConfig | None) -> CompanyBudgetLedger:
        if cfg is None:
            return cls(max_usd_per_company=None, max_tokens_per_company=None, live_allowed=True)
        if cfg.mode == "stub_zero_cost":
            # Fail-closed: stub_zero_cost MUST block all live model calls (never unlimited!).
            return cls(
                max_usd_per_company=0.0,
                max_tokens_per_company=0,
                live_allowed=False,
                cached_token_weight=cfg.cached_token_weight,
                strict_raw_tokens=cfg.strict_raw_tokens,
            )
        return cls(
            max_usd_per_company=cfg.max_usd_per_company,
            max_tokens_per_company=cfg.max_tokens_per_company,
            live_allowed=True,
            cached_token_weight=cfg.cached_token_weight,
            strict_raw_tokens=cfg.strict_raw_tokens,
        )

    def get_spend(self, company_id: UUID | None) -> tuple[float, int, int]:
        """Return ``(usd, effective_billed_tokens, calls)`` spent for ``company_id``."""
        with self._lock:
            s = self._spent.get(company_id)
            if s is None:
                return 0.0, 0, 0
            return s.usd, s.tokens, s.calls

    def get_raw_tokens(self, company_id: UUID | None) -> int:
        """Return raw un-discounted ``total_tokens`` observed for ``company_id``."""
        with self._lock:
            s = self._spent.get(company_id)
            return 0 if s is None else s.raw_tokens

    def check_pre_call(
        self,
        company_id: UUID | None,
        *,
        provider_id: str | None = None,
        profile_id: str | None = None,
    ) -> None:
        if not self._live_allowed:
            raise LLMBudgetExceededError(
                "Live model call blocked because budget.mode='stub_zero_cost' "
                "(set budget.mode='live_llm' with explicit positive caps to enable live traffic)",
                company_id=company_id,
                provider_id=provider_id,
                profile_id=profile_id,
            )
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
                    provider_id=provider_id,
                    profile_id=profile_id,
                )
            if self._max_tokens is not None and s.tokens >= self._max_tokens:
                raise LLMBudgetExceededError(
                    f"Company {company_id} token budget exhausted "
                    f"({s.tokens} >= {self._max_tokens} tokens)",
                    company_id=company_id,
                    spent_usd=s.usd,
                    spent_tokens=s.tokens,
                    provider_id=provider_id,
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
        billed_tokens = usage.effective_billed_tokens(
            cached_token_weight=self._cached_token_weight,
            strict_raw_tokens=self._strict_raw_tokens,
        )
        with self._lock:
            s = self._spent.setdefault(company_id, _CompanySpend())
            s.usd = round(s.usd + usage.estimated_cost_usd, 8)
            s.tokens += billed_tokens
            s.raw_tokens += usage.total_tokens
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


@dataclass(frozen=True)
class UsageBucketSnapshot:
    """1:1 aligned with PostgreSQL ``llm_usage_buckets`` columns."""

    ok_200: int = 0
    err_429: int = 0
    err_5xx: int = 0
    err_timeout: int = 0
    err_other: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_hist: tuple[int, ...] = (0,) * 12

    @property
    def calls(self) -> int:
        return self.ok_200

    @property
    def errors(self) -> int:
        return self.err_429 + self.err_5xx + self.err_timeout + self.err_other


class UsageHistogramCollector:
    """In-process usage & 12-bucket latency aggregator matching ``llm_usage_buckets``."""

    def __init__(self, *, source_id: str = "local") -> None:
        self._source_id = source_id
        self._lock = threading.Lock()
        self._buckets: dict[tuple[str, UUID | None, str, str], list[int | float]] = {}
        self._hists: dict[tuple[str, UUID | None, str, str], list[int]] = {}

    def record_ok(
        self,
        *,
        company_id: UUID | None,
        served_model: str,
        caller_family: str,
        latency_ms: float,
        usage: LLMUsage,
    ) -> None:
        key = (self._source_id, company_id, served_model, caller_family)
        b_idx = latency_bucket_index(latency_ms)
        with self._lock:
            row = self._buckets.setdefault(key, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0])
            row[0] = int(row[0]) + 1
            row[5] = int(row[5]) + usage.input_tokens
            row[6] = int(row[6]) + usage.cached_tokens
            row[7] = int(row[7]) + usage.cache_write_tokens
            row[8] = int(row[8]) + usage.output_tokens
            row[9] = int(row[9]) + usage.reasoning_tokens
            row[10] = round(float(row[10]) + usage.estimated_cost_usd, 8)
            hist = self._hists.setdefault(key, [0] * 12)
            hist[b_idx] += 1

    def record_success(self, request: LLMRequest, response: LLMResponse) -> None:
        self.record_ok(
            company_id=request.company_id,
            served_model=response.served_model,
            caller_family=request.caller_family,
            latency_ms=response.latency_ms,
            usage=response.usage,
        )

    def record_error(
        self,
        *,
        company_id: UUID | None,
        served_model: str,
        caller_family: str,
        error: LLMError,
        latency_ms: float = 0.0,
    ) -> None:
        key = (self._source_id, company_id, served_model, caller_family)
        bucket = classify_error_bucket(error)
        slot = {"err_429": 1, "err_5xx": 2, "err_timeout": 3, "err_other": 4}[bucket]
        b_idx = latency_bucket_index(max(0.0, latency_ms))
        with self._lock:
            row = self._buckets.setdefault(key, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0])
            row[slot] = int(row[slot]) + 1
            hist = self._hists.setdefault(key, [0] * 12)
            hist[b_idx] += 1

    def snapshot(self) -> dict[tuple[str, UUID | None, str, str], UsageBucketSnapshot]:
        with self._lock:
            return {
                k: UsageBucketSnapshot(
                    ok_200=int(v[0]),
                    err_429=int(v[1]),
                    err_5xx=int(v[2]),
                    err_timeout=int(v[3]),
                    err_other=int(v[4]),
                    input_tokens=int(v[5]),
                    cached_tokens=int(v[6]),
                    cache_write_tokens=int(v[7]),
                    output_tokens=int(v[8]),
                    reasoning_tokens=int(v[9]),
                    estimated_cost_usd=float(v[10]),
                    latency_hist=tuple(self._hists[k]),
                )
                for k, v in self._buckets.items()
            }


def emit_error_telemetry(
    *,
    collector: UsageHistogramCollector,
    audit_hook: LLMAuditHook | None,
    company_id: UUID | None,
    caller_family: str,
    provider_id: str,
    profile_id: str,
    dialect: str,
    deployment: str,
    latency_ms: float,
    error: LLMError,
) -> None:
    """Record classified error counts, real latency, zero-body DEBUG log, and audit hook."""
    collector.record_error(
        company_id=company_id,
        served_model=deployment,
        caller_family=caller_family,
        error=error,
        latency_ms=latency_ms,
    )
    logger.debug(
        "llm_call_error profile=%s provider=%s dialect=%s err=%s status=%s "
        "latency_ms=%.1f retryable=%s",
        profile_id,
        provider_id,
        dialect,
        type(error).__name__,
        error.status_code,
        latency_ms,
        error.retryable,
    )
    if audit_hook is not None:
        try:
            audit_hook(
                LLMAuditRecord(
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=provider_id,
                    profile_id=profile_id,
                    dialect=dialect,
                    requested_model=deployment,
                    served_model=deployment,
                    latency_ms=latency_ms,
                    usage=LLMUsage(),
                    stop_reason="error",
                    request_id=None,
                    raw_response_text="",
                    tool_calls=(),
                    error_type=type(error).__name__,
                )
            )
        except Exception as hook_exc:
            # Never allow audit/spool I/O faults to mask or crash core LLM telemetry.
            logger.warning(
                "llm_audit_hook_failed profile=%s provider=%s err=%s",
                profile_id,
                provider_id,
                type(hook_exc).__name__,
            )


def emit_success_telemetry(
    *,
    collector: UsageHistogramCollector,
    audit_hook: LLMAuditHook | None,
    company_id: UUID | None,
    caller_family: str,
    provider_id: str,
    profile_id: str,
    dialect: str,
    requested_model: str,
    served_model: str,
    latency_ms: float,
    usage: LLMUsage,
    stop_reason: str,
    request_id: str | None,
    raw_response_text: str = "",
    tool_calls: tuple[LLMToolCall, ...] = (),
) -> None:
    """Record success metrics, zero-body/zero-secret DEBUG log, and optional audit hook."""
    collector.record_ok(
        company_id=company_id,
        served_model=served_model,
        caller_family=caller_family,
        latency_ms=latency_ms,
        usage=usage,
    )
    logger.debug(
        "llm_call_ok profile=%s provider=%s dialect=%s served_model=%s "
        "latency_ms=%.1f in_tok=%d cached_tok=%d out_tok=%d cost_usd=%.6f stop=%s",
        profile_id,
        provider_id,
        dialect,
        served_model,
        latency_ms,
        usage.input_tokens,
        usage.cached_tokens,
        usage.output_tokens,
        usage.estimated_cost_usd,
        stop_reason,
    )
    if audit_hook is not None:
        try:
            audit_hook(
                LLMAuditRecord(
                    company_id=company_id,
                    caller_family=caller_family,
                    provider_id=provider_id,
                    profile_id=profile_id,
                    dialect=dialect,
                    requested_model=requested_model,
                    served_model=served_model,
                    latency_ms=latency_ms,
                    usage=usage,
                    stop_reason=stop_reason,
                    request_id=request_id,
                    raw_response_text=raw_response_text,
                    tool_calls=tool_calls,
                    error_type=None,
                )
            )
        except Exception as hook_exc:
            # Never discard an already-paid LLMResponse because of local audit-disk failure!
            logger.warning(
                "llm_audit_hook_failed profile=%s provider=%s err=%s",
                profile_id,
                provider_id,
                type(hook_exc).__name__,
            )
