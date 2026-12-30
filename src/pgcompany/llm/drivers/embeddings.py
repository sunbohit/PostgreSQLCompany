"""OpenAI-compatible micro-batch Embeddings wire driver (``openai_embeddings``).

Strictly enforces ``HALFVEC(384)`` dimensionality (``EMBEDDING_DIMENSIONS = 384``) and L2
normalization on every response, while making the request ``dimensions`` parameter opt-out
via ``capabilities.send_dimensions`` for TEI/Ollama/vLLM native 384-d endpoints.
Returns normalized ``LLMUsage`` + ``served_model`` so Embedding shares budget & telemetry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from pgcompany.contracts.config import LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import LLMTransientServerError, LLMUsage
from pgcompany.contracts.retrieval import EMBEDDING_DIMENSIONS, validate_embedding_vector
from pgcompany.llm.auth import AuthProvider
from pgcompany.llm.drivers._http import (
    build_usage,
    post_json,
    post_json_sync,
    resolve_endpoint_url,
)

_DEFAULT_PATHS: dict[str, str] = {
    "standard": "/embeddings",
    "azure_v1": "/openai/v1/embeddings",
    "azure_deployment": "/openai/deployments/{deployment}/embeddings",
}


@dataclass(frozen=True)
class EmbeddingsCallResult:
    vectors: tuple[tuple[float, ...], ...]
    usage: LLMUsage
    served_model: str
    latency_ms: float
    request_id: str | None = None


def _l2_normalize(vec: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return tuple(v / norm for v in vec)


def encode_embeddings_payload(
    texts: Sequence[str],
    profile_cfg: LLMProfileConfig,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": profile_cfg.effective_deployment,
        "input": list(texts),
    }
    if profile_cfg.capabilities.send_dimensions:
        payload["dimensions"] = EMBEDDING_DIMENSIONS
    return payload


def decode_embeddings_body(
    body: dict[str, Any],
    *,
    expected_count: int,
    headers: httpx.Headers,
    latency_ms: float,
    provider_id: str,
    profile_id: str,
    profile_cfg: LLMProfileConfig,
) -> EmbeddingsCallResult:
    raw_data = body.get("data")
    if not isinstance(raw_data, list) or len(raw_data) != expected_count:
        raise LLMTransientServerError(
            f"[{provider_id}/{profile_id}] Embeddings response count mismatch: "
            f"expected {expected_count}, "
            f"got {len(raw_data) if isinstance(raw_data, list) else None}",
            provider_id=provider_id,
            profile_id=profile_id,
        )
    ordered = sorted(
        raw_data,
        key=lambda item: int(item.get("index", 0)) if isinstance(item, dict) else 0,
    )
    vectors: list[tuple[float, ...]] = []
    for item in ordered:
        if not isinstance(item, dict) or not isinstance(item.get("embedding"), list):
            raise LLMTransientServerError(
                f"[{provider_id}/{profile_id}] Malformed embedding item in response",
                provider_id=provider_id,
                profile_id=profile_id,
            )
        checked = validate_embedding_vector(item["embedding"], expected_dim=EMBEDDING_DIMENSIONS)
        vectors.append(_l2_normalize(checked))

    raw_usage_val = body.get("usage")
    raw_usage: dict[str, Any] = raw_usage_val if isinstance(raw_usage_val, dict) else {}
    in_tok = int(raw_usage.get("prompt_tokens") or raw_usage.get("total_tokens") or 0)
    usage = build_usage(
        input_tokens=in_tok,
        cached_tokens=0,
        cache_write_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        pricing=profile_cfg.effective_pricing,
    )
    served_model = str(body.get("model") or profile_cfg.effective_deployment)
    request_id = headers.get("x-request-id")
    return EmbeddingsCallResult(
        vectors=tuple(vectors),
        usage=usage,
        served_model=served_model,
        latency_ms=latency_ms,
        request_id=request_id,
    )


async def call_openai_embeddings(
    client: httpx.AsyncClient,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    texts: Sequence[str],
) -> EmbeddingsCallResult:
    """Async call to an OpenAI / Azure / vLLM / TEI ``/embeddings`` endpoint."""
    if not texts:
        return EmbeddingsCallResult((), LLMUsage(), profile_cfg.effective_deployment, 0.0)
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = encode_embeddings_payload(texts, profile_cfg)
    headers = {"Content-Type": "application/json", **provider_cfg.extra_headers}
    headers.update(await auth.get_headers())
    body, resp_headers, latency_ms = await post_json(
        client,
        url=url,
        headers=headers,
        query_params=provider_cfg.extra_query_params,
        payload=payload,
        timeout_seconds=provider_cfg.timeout_seconds,
        provider_id=provider_id,
        profile_id=profile_id,
    )
    return decode_embeddings_body(
        body,
        expected_count=len(texts),
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )


def call_openai_embeddings_sync(
    client: httpx.Client,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    texts: Sequence[str],
) -> EmbeddingsCallResult:
    """Sync call using a dedicated ``httpx.Client`` (safe inside running asyncio loops)."""
    if not texts:
        return EmbeddingsCallResult((), LLMUsage(), profile_cfg.effective_deployment, 0.0)
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = encode_embeddings_payload(texts, profile_cfg)
    headers = {"Content-Type": "application/json", **provider_cfg.extra_headers}
    headers.update(auth.get_headers_sync())
    body, resp_headers, latency_ms = post_json_sync(
        client,
        url=url,
        headers=headers,
        query_params=provider_cfg.extra_query_params,
        payload=payload,
        timeout_seconds=provider_cfg.timeout_seconds,
        provider_id=provider_id,
        profile_id=profile_id,
    )
    return decode_embeddings_body(
        body,
        expected_count=len(texts),
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )
