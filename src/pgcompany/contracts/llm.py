"""Pure multi-provider LLM data contracts, unified exceptions & Protocols (TC-11 / Plan 07).

Belongs to ``pgcompany[core]`` and strictly obeys ``R1-CONTRACTS-PURE`` (ZERO ``httpx``,
ZERO vendor SDK imports, ZERO disk/network side effects).

Re-exports ``EmbeddingProvider``, ``RerankProvider``, ``RerankScore``, and
``EMBEDDING_DIMENSIONS`` from ``pgcompany.contracts.retrieval`` so Completion, Embedding, and
Rerank share a single source of truth.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pgcompany.contracts.retrieval import (
    EMBEDDING_DIMENSIONS,
    EmbeddingProvider,
    RerankProvider,
    RerankScore,
)
from pgcompany.contracts.tools import ToolShellSpec

LLMMessageRole = Literal["system", "user", "assistant", "tool"]
ReasoningEffort = Literal["none", "low", "medium", "high"]

_VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})
_VALID_REASONING_EFFORTS: frozenset[str] = frozenset({"none", "low", "medium", "high"})


class LLMError(RuntimeError):
    """Base error for all multi-provider LLM transport, protocol, and budget failures."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
        provider_id: str | None = None,
        profile_id: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        self.retryable = retryable
        self.status_code = status_code
        self.provider_id = provider_id
        self.profile_id = profile_id
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)


class LLMRateLimitError(LLMError):
    """HTTP 429 rate-limit response carrying optional parsed ``Retry-After`` seconds."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 429,
        provider_id: str | None = None,
        profile_id: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=status_code,
            provider_id=provider_id,
            profile_id=profile_id,
            retry_after_seconds=retry_after_seconds,
        )


class LLMTransientServerError(LLMError):
    """HTTP 5xx or transient network/connection reset error eligible for bounded backoff."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider_id: str | None = None,
        profile_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=status_code,
            provider_id=provider_id,
            profile_id=profile_id,
        )


class LLMTimeoutError(LLMError):
    """Connect/read timeout or total wall-clock budget exhaustion (maps to OQ-02 policy)."""

    def __init__(
        self,
        message: str,
        *,
        provider_id: str | None = None,
        profile_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=None,
            provider_id=provider_id,
            profile_id=profile_id,
        )


class LLMAuthError(LLMError):
    """HTTP 401/403 or missing credential environment variable (fail-fast, never retried)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider_id: str | None = None,
        profile_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=False,
            status_code=status_code,
            provider_id=provider_id,
            profile_id=profile_id,
        )


class LLMProtocolCapabilityError(LLMError):
    """HTTP 400/422 protocol or capability mismatch (e.g. temperature on reasoning model)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 400,
        provider_id: str | None = None,
        profile_id: str | None = None,
    ) -> None:
        super().__init__(
            message,
            retryable=False,
            status_code=status_code,
            provider_id=provider_id,
            profile_id=profile_id,
        )


class LLMBudgetExceededError(LLMError):
    """Hard per-company USD or token circuit breaker tripped (OQ-03; fail-fast)."""

    def __init__(
        self,
        message: str,
        *,
        company_id: UUID | None = None,
        spent_usd: float = 0.0,
        spent_tokens: int = 0,
        provider_id: str | None = None,
        profile_id: str | None = None,
    ) -> None:
        self.company_id = company_id
        self.spent_usd = spent_usd
        self.spent_tokens = spent_tokens
        super().__init__(
            message,
            retryable=False,
            status_code=None,
            provider_id=provider_id,
            profile_id=profile_id,
        )


@dataclass(frozen=True)
class LLMToolCall:
    """Single vendor tool call with lossless raw JSON preservation for parse-error auditing."""

    call_id: str
    name: str
    arguments: dict[str, Any] | None
    raw_arguments_json: str
    parse_error: str | None = None

    def __post_init__(self) -> None:
        if not self.call_id.strip():
            raise ValueError("LLMToolCall.call_id must be non-empty")
        if not self.name.strip():
            raise ValueError("LLMToolCall.name must be non-empty")
        if self.arguments is not None and not isinstance(self.arguments, dict):
            raise ValueError("LLMToolCall.arguments must be a dict or None")
        if self.arguments is None and not self.parse_error:
            raise ValueError("LLMToolCall with arguments=None must provide parse_error")


@dataclass(frozen=True)
class LLMMessage:
    """Single provider-agnostic conversation message with explicit ``tool_call_id`` pairing."""

    role: LLMMessageRole
    content: str = ""
    tool_calls: tuple[LLMToolCall, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"Unsupported LLMMessage.role={self.role!r}")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("Only assistant messages may carry tool_calls")
        if self.role == "tool":
            if not self.tool_call_id or not self.tool_call_id.strip():
                raise ValueError("LLMMessage(role='tool') requires a non-empty tool_call_id")
        elif self.tool_call_id is not None:
            raise ValueError(f"LLMMessage(role={self.role!r}) must not set tool_call_id")


@dataclass(frozen=True)
class LLMUsage:
    """Normalized billing & prompt-cache telemetry across all dialects.

    Universal invariants enforced by every dialect driver:
    - ``input_tokens`` is TOTAL prompt tokens (uncached + cached + cache_write).
    - ``output_tokens`` is TOTAL completion tokens (visible + reasoning).
    """

    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def __post_init__(self) -> None:
        for fname in (
            "input_tokens",
            "cached_tokens",
            "cache_write_tokens",
            "output_tokens",
            "reasoning_tokens",
        ):
            val = getattr(self, fname)
            if type(val) is not int or val < 0:
                raise ValueError(f"LLMUsage.{fname} must be a non-negative int, got {val!r}")
        if not math.isfinite(self.estimated_cost_usd) or self.estimated_cost_usd < 0.0:
            raise ValueError(
                "LLMUsage.estimated_cost_usd must be finite >= 0.0, "
                f"got {self.estimated_cost_usd!r}"
            )

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_tokens - self.cache_write_tokens)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def effective_billed_tokens(
        self,
        *,
        cached_token_weight: float = 0.1,
        strict_raw_tokens: bool = False,
    ) -> int:
        """Compute billed-equivalent token count discounting KV-cache hits (TC-27)."""
        if strict_raw_tokens or self.cached_tokens == 0:
            return self.total_tokens
        if (
            not math.isfinite(cached_token_weight)
            or cached_token_weight < 0.0
            or cached_token_weight > 1.0
        ):
            raise ValueError(
                f"cached_token_weight must be in [0.0, 1.0], got {cached_token_weight!r}"
            )
        non_cached_input = max(0, self.input_tokens - self.cached_tokens)
        weighted_cached = math.ceil(self.cached_tokens * cached_token_weight)
        return non_cached_input + weighted_cached + self.output_tokens


@dataclass(frozen=True)
class LLMRequest:
    """Vendor-agnostic completion request aligned with Prefix-Cache and ``llm_usage_buckets``."""

    messages: tuple[LLMMessage, ...]
    system_prefix: str = ""
    tools: tuple[ToolShellSpec, ...] = ()
    role: str | None = None
    profile_id: str | None = None
    company_id: UUID | None = None
    caller_family: str = "agent_turn"
    prefix_cache_key: str | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    reasoning_effort: ReasoningEffort | None = None
    pinned: bool | None = None
    max_cooldown_wait_s: float | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("LLMRequest.messages must be non-empty")
        if not self.caller_family.strip():
            raise ValueError("LLMRequest.caller_family must be non-empty")
        if self.max_output_tokens is not None and (
            type(self.max_output_tokens) is not int or self.max_output_tokens < 1
        ):
            raise ValueError(
                f"LLMRequest.max_output_tokens must be int >= 1, got {self.max_output_tokens!r}"
            )
        if self.temperature is not None and (
            not math.isfinite(self.temperature) or not (0.0 <= self.temperature <= 2.0)
        ):
            raise ValueError(
                f"LLMRequest.temperature must be in [0.0, 2.0], got {self.temperature!r}"
            )
        if (
            self.reasoning_effort is not None
            and self.reasoning_effort not in _VALID_REASONING_EFFORTS
        ):
            raise ValueError(f"Unsupported reasoning_effort={self.reasoning_effort!r}")
        if self.max_cooldown_wait_s is not None and (
            isinstance(self.max_cooldown_wait_s, bool)
            or not isinstance(self.max_cooldown_wait_s, (int, float))
            or not math.isfinite(float(self.max_cooldown_wait_s))
            or float(self.max_cooldown_wait_s) < 0.0
        ):
            raise ValueError(
                "LLMRequest.max_cooldown_wait_s must be finite >= 0.0, "
                f"got {self.max_cooldown_wait_s!r}"
            )


@dataclass(frozen=True)
class LLMResponse:
    """Faithful completion result recording actual ``served_model``, usage, and RLVR hooks."""

    text: str
    tool_calls: tuple[LLMToolCall, ...]
    stop_reason: str
    requested_model: str
    served_model: str
    provider_id: str
    profile_id: str
    dialect: str
    latency_ms: float
    usage: LLMUsage
    request_id: str | None = None
    token_ids: tuple[int, ...] | None = None
    logprobs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.requested_model.strip():
            raise ValueError("LLMResponse.requested_model must be non-empty")
        if not self.served_model.strip():
            raise ValueError("LLMResponse.served_model must be non-empty")
        if not math.isfinite(self.latency_ms) or self.latency_ms < 0.0:
            raise ValueError(f"LLMResponse.latency_ms must be finite >= 0.0, got {self.latency_ms}")
        if (
            self.token_ids is not None
            and self.logprobs is not None
            and len(self.token_ids) != len(self.logprobs)
        ):
            raise ValueError("LLMResponse.token_ids and logprobs must have equal length")


@dataclass(frozen=True)
class LLMAuditRecord:
    """Authorized audit seam for TC-13 ``log_segments`` (NEVER logged to diagnostic stdout)."""

    company_id: UUID | None
    caller_family: str
    provider_id: str
    profile_id: str
    dialect: str
    requested_model: str
    served_model: str
    latency_ms: float
    usage: LLMUsage
    stop_reason: str
    request_id: str | None
    raw_response_text: str
    tool_calls: tuple[LLMToolCall, ...]
    error_type: str | None = None


LLMAuditHook = Callable[[LLMAuditRecord], None]


@runtime_checkable
class LLMProvider(Protocol):
    """Unified async completion interface implemented by ``pgcompany.llm`` and test stubs."""

    async def complete(self, request: LLMRequest) -> LLMResponse: ...

    async def aclose(self) -> None: ...


__all__ = [
    "EMBEDDING_DIMENSIONS",
    "EmbeddingProvider",
    "LLMAuditHook",
    "LLMAuditRecord",
    "LLMAuthError",
    "LLMBudgetExceededError",
    "LLMError",
    "LLMMessage",
    "LLMMessageRole",
    "LLMProtocolCapabilityError",
    "LLMProvider",
    "LLMRateLimitError",
    "LLMRequest",
    "LLMResponse",
    "LLMTimeoutError",
    "LLMToolCall",
    "LLMTransientServerError",
    "LLMUsage",
    "ReasoningEffort",
    "RerankProvider",
    "RerankScore",
]
