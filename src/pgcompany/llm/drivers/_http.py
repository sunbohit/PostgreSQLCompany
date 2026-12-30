"""Shared HTTP transport helpers, Retry-After parser, error classifier & pricing (TC-11)."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from pgcompany.contracts.config import LLMPricingConfig, LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import (
    LLMAuthError,
    LLMError,
    LLMProtocolCapabilityError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMTransientServerError,
    LLMUsage,
)

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h)")
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}"), r"\1<REDACTED>"),
    (
        re.compile(r"(?i)((?:api[-_]?key|x-api-key|authorization)\s*[:=]\s*)\S+"),
        r"\1<REDACTED>",
    ),
    (re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{12,}\b"), "<REDACTED>"),
)


def _redact_error_snippet(text: str) -> str:
    """Scrub echoed Bearer tokens / API keys before putting upstream text into ``LLMError``."""
    redacted = text
    for pattern, repl in _SECRET_PATTERNS:
        redacted = pattern.sub(repl, redacted)
    return redacted


def resolve_endpoint_url(
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    *,
    default_paths: Mapping[str, str],
) -> str:
    """Resolve full endpoint URL from ``base_url``, ``url_style``, and ``path_template``."""
    template = provider_cfg.path_template or default_paths.get(provider_cfg.url_style)
    if not template:
        raise LLMProtocolCapabilityError(
            f"Provider dialect {provider_cfg.dialect!r} does not define a default path for "
            f"url_style={provider_cfg.url_style!r}; set path_template explicitly",
            status_code=None,
            profile_id=profile_cfg.model,
        )
    path = template.format(
        deployment=profile_cfg.effective_deployment,
        model=profile_cfg.model,
    )
    if not path.startswith("/"):
        path = "/" + path
    return f"{provider_cfg.base_url.rstrip('/')}{path}"


def _parse_duration_seconds(raw: str) -> float | None:
    text = raw.strip().lower()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    matches = _DURATION_PART_RE.findall(text)
    if not matches:
        return None
    total = 0.0
    for num_str, unit in matches:
        num = float(num_str)
        if unit == "ms":
            total += num / 1000.0
        elif unit == "s":
            total += num
        elif unit == "m":
            total += num * 60.0
        elif unit == "h":
            total += num * 3600.0
    return max(0.0, total)


def parse_retry_after(headers: Mapping[str, str]) -> float | None:
    """Extract bounded cooldown seconds from ``Retry-After`` or ``x-ratelimit-reset-*`` headers."""
    lowered = {k.lower(): v for k, v in headers.items()}

    if "retry-after-ms" in lowered:
        try:
            ms = float(lowered["retry-after-ms"].strip())
            return min(300.0, max(0.0, ms / 1000.0))
        except ValueError:
            pass

    if "retry-after" in lowered:
        val = lowered["retry-after"].strip()
        secs = _parse_duration_seconds(val)
        if secs is not None:
            return min(300.0, secs)
        try:
            dt = parsedate_to_datetime(val)
            delta = dt.timestamp() - time.time()
            return min(300.0, max(0.0, delta))
        except (TypeError, ValueError):
            pass

    for key in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
        if key in lowered:
            secs = _parse_duration_seconds(lowered[key])
            if secs is not None:
                return min(300.0, secs)

    return None


def _extract_safe_error_message(resp: httpx.Response) -> str:
    """Extract a concise, secret-free diagnostic snippet from an upstream HTTP error body."""
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or err.get("code") or ""
                if isinstance(msg, str) and msg.strip():
                    return _redact_error_snippet(msg.strip())[:300]
            if isinstance(err, str) and err.strip():
                return _redact_error_snippet(err.strip())[:300]
            top_msg = data.get("message") or data.get("detail")
            if isinstance(top_msg, str) and top_msg.strip():
                return _redact_error_snippet(top_msg.strip())[:300]
    except ValueError:
        # Upstream returned plain text / HTML instead of JSON; fall back to bounded text snippet.
        snippet = _redact_error_snippet(resp.text.strip().replace("\n", " "))[:240]
        return snippet or f"HTTP {resp.status_code}"
    snippet = _redact_error_snippet(resp.text.strip().replace("\n", " "))[:240]
    return snippet or f"HTTP {resp.status_code}"


def classify_http_error(
    resp: httpx.Response,
    *,
    provider_id: str,
    profile_id: str,
) -> LLMError:
    """Map vendor HTTP status codes onto the unified 6-class ``LLMError`` hierarchy."""
    status = resp.status_code
    detail = _extract_safe_error_message(resp)
    prefix = f"[{provider_id}/{profile_id}] HTTP {status}: {detail}"

    if status in (401, 403):
        return LLMAuthError(
            prefix, status_code=status, provider_id=provider_id, profile_id=profile_id
        )
    if status == 429:
        retry_after = parse_retry_after(resp.headers)
        return LLMRateLimitError(
            prefix,
            status_code=status,
            provider_id=provider_id,
            profile_id=profile_id,
            retry_after_seconds=retry_after,
        )
    if status in (400, 404, 422):
        hint = ""
        low = detail.lower()
        if "temperature" in low:
            hint = " (hint: set capabilities.supports_temperature=false on this profile)"
        elif "max_tokens" in low or "max_completion_tokens" in low or "max_output_tokens" in low:
            hint = " (hint: configure capabilities.max_tokens_field for this model)"
        elif "tool" in low or "function" in low:
            hint = " (hint: check dialect/capabilities.supports_tools for this endpoint)"
        return LLMProtocolCapabilityError(
            f"{prefix}{hint}",
            status_code=status,
            provider_id=provider_id,
            profile_id=profile_id,
        )
    if status in (408, 409) or status >= 500:
        return LLMTransientServerError(
            prefix, status_code=status, provider_id=provider_id, profile_id=profile_id
        )
    return LLMProtocolCapabilityError(
        prefix, status_code=status, provider_id=provider_id, profile_id=profile_id
    )


def parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str, str | None]:
    """Parse tool-call JSON arguments without crashing, always preserving raw JSON text."""
    if isinstance(raw_args, dict):
        raw_json = json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
        return dict(raw_args), raw_json, None
    raw_str = "" if raw_args is None else str(raw_args)
    if not raw_str.strip():
        return {}, "{}", None
    try:
        parsed = json.loads(raw_str)
    except json.JSONDecodeError as exc:
        return None, raw_str, f"Invalid JSON tool arguments: {exc.msg} (pos {exc.pos})"
    if not isinstance(parsed, dict):
        return (
            None,
            raw_str,
            f"Tool arguments must decode to a JSON object, got {type(parsed).__name__}",
        )
    return parsed, raw_str, None


def compute_cost_usd(usage: LLMUsage, pricing: LLMPricingConfig) -> float:
    """Compute exact estimated USD cost using normalized total/cached/cache_write/output tokens."""
    cost = (
        usage.uncached_input_tokens * pricing.input
        + usage.cached_tokens * pricing.effective_cached_input
        + usage.cache_write_tokens * pricing.effective_cache_write
        + usage.output_tokens * pricing.output
    ) / 1_000_000.0
    return round(max(0.0, cost), 8)


def build_usage(
    *,
    input_tokens: int,
    cached_tokens: int,
    cache_write_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    pricing: LLMPricingConfig,
) -> LLMUsage:
    """Build a normalized ``LLMUsage`` populated with computed ``estimated_cost_usd``."""
    base = LLMUsage(
        input_tokens=max(0, input_tokens),
        cached_tokens=max(0, cached_tokens),
        cache_write_tokens=max(0, cache_write_tokens),
        output_tokens=max(0, output_tokens),
        reasoning_tokens=max(0, reasoning_tokens),
        estimated_cost_usd=0.0,
    )
    return LLMUsage(
        input_tokens=base.input_tokens,
        cached_tokens=base.cached_tokens,
        cache_write_tokens=base.cache_write_tokens,
        output_tokens=base.output_tokens,
        reasoning_tokens=base.reasoning_tokens,
        estimated_cost_usd=compute_cost_usd(base, pricing),
    )


def _decode_json_response(
    resp: httpx.Response,
    *,
    latency_ms: float,
    provider_id: str,
    profile_id: str,
) -> tuple[dict[str, Any], httpx.Headers, float]:
    if resp.status_code >= 400:
        raise classify_http_error(resp, provider_id=provider_id, profile_id=profile_id)
    try:
        body = resp.json()
    except ValueError as exc:
        raise LLMTransientServerError(
            f"[{provider_id}/{profile_id}] Upstream returned non-JSON body",
            status_code=resp.status_code,
            provider_id=provider_id,
            profile_id=profile_id,
        ) from exc
    if not isinstance(body, dict):
        raise LLMTransientServerError(
            f"[{provider_id}/{profile_id}] Expected JSON object body, got {type(body).__name__}",
            status_code=resp.status_code,
            provider_id=provider_id,
            profile_id=profile_id,
        )
    return body, resp.headers, latency_ms


async def post_json(
    client: httpx.AsyncClient,
    *,
    url: str,
    headers: Mapping[str, str],
    query_params: Mapping[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    provider_id: str,
    profile_id: str,
) -> tuple[dict[str, Any], httpx.Headers, float]:
    """Execute one JSON POST via ``httpx.AsyncClient`` with unified error & latency handling."""
    start = time.monotonic()
    try:
        resp = await client.post(
            url,
            headers=dict(headers),
            params=dict(query_params) if query_params else None,
            json=payload,
            timeout=timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise LLMTimeoutError(
            f"[{provider_id}/{profile_id}] Request timed out after {timeout_seconds:.1f}s",
            provider_id=provider_id,
            profile_id=profile_id,
        ) from exc
    except httpx.TransportError as exc:
        raise LLMTransientServerError(
            f"[{provider_id}/{profile_id}] Transport failure: {type(exc).__name__}",
            provider_id=provider_id,
            profile_id=profile_id,
        ) from exc

    latency_ms = (time.monotonic() - start) * 1000.0
    return _decode_json_response(
        resp, latency_ms=latency_ms, provider_id=provider_id, profile_id=profile_id
    )


def post_json_sync(
    client: httpx.Client,
    *,
    url: str,
    headers: Mapping[str, str],
    query_params: Mapping[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    provider_id: str,
    profile_id: str,
) -> tuple[dict[str, Any], httpx.Headers, float]:
    """Execute one JSON POST via sync ``httpx.Client`` (safe inside running asyncio loops)."""
    start = time.monotonic()
    try:
        resp = client.post(
            url,
            headers=dict(headers),
            params=dict(query_params) if query_params else None,
            json=payload,
            timeout=timeout_seconds,
        )
    except httpx.TimeoutException as exc:
        raise LLMTimeoutError(
            f"[{provider_id}/{profile_id}] Request timed out after {timeout_seconds:.1f}s",
            provider_id=provider_id,
            profile_id=profile_id,
        ) from exc
    except httpx.TransportError as exc:
        raise LLMTransientServerError(
            f"[{provider_id}/{profile_id}] Transport failure: {type(exc).__name__}",
            provider_id=provider_id,
            profile_id=profile_id,
        ) from exc

    latency_ms = (time.monotonic() - start) * 1000.0
    return _decode_json_response(
        resp, latency_ms=latency_ms, provider_id=provider_id, profile_id=profile_id
    )
