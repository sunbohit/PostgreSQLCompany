"""HTTP Cross-Encoder Rerank wire driver (``http_rerank`` — Cohere / TEI / vLLM / Jina)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from pgcompany.contracts.config import LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import LLMTransientServerError, LLMUsage
from pgcompany.contracts.retrieval import RerankScore
from pgcompany.llm.auth import AuthProvider
from pgcompany.llm.drivers._http import (
    build_usage,
    post_json,
    post_json_sync,
    resolve_endpoint_url,
)

_DEFAULT_PATHS: dict[str, str] = {
    "standard": "/rerank",
}


@dataclass(frozen=True)
class RerankCallResult:
    scores: tuple[RerankScore, ...]
    usage: LLMUsage
    served_model: str
    latency_ms: float
    request_id: str | None = None


def decode_rerank_body(
    body: dict[str, Any],
    *,
    doc_count: int,
    top_k: int,
    headers: httpx.Headers,
    latency_ms: float,
    provider_id: str,
    profile_id: str,
    profile_cfg: LLMProfileConfig,
) -> RerankCallResult:
    raw_results = body.get("results")
    if not isinstance(raw_results, list):
        raise LLMTransientServerError(
            f"[{provider_id}/{profile_id}] Rerank response missing 'results' list",
            provider_id=provider_id,
            profile_id=profile_id,
        )
    scored: list[RerankScore] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        idx = int(item["index"])
        raw_score = item.get("relevance_score", item.get("score", 0.0))
        score = float(raw_score if raw_score is not None else 0.0)
        if 0 <= idx < doc_count:
            scored.append(RerankScore(index=idx, score=score))
    scored.sort(key=lambda r: (-r.score, r.index))

    raw_usage_val = body.get("usage")
    raw_usage: dict[str, Any] = raw_usage_val if isinstance(raw_usage_val, dict) else {}
    meta_val = body.get("meta")
    meta_dict: dict[str, Any] = meta_val if isinstance(meta_val, dict) else {}
    tokens_val = meta_dict.get("tokens")
    meta_tokens: dict[str, Any] = tokens_val if isinstance(tokens_val, dict) else {}
    in_tok = int(
        raw_usage.get("total_tokens")
        or raw_usage.get("prompt_tokens")
        or meta_tokens.get("input_tokens")
        or 0
    )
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
    return RerankCallResult(
        scores=tuple(scored[:top_k]),
        usage=usage,
        served_model=served_model,
        latency_ms=latency_ms,
        request_id=request_id,
    )


async def call_http_rerank(
    client: httpx.AsyncClient,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    query: str,
    documents: Sequence[str],
    top_k: int,
) -> RerankCallResult:
    """Async call to a standard ``/rerank`` endpoint returning ``(score DESC, index ASC)``."""
    if not documents or top_k <= 0:
        return RerankCallResult((), LLMUsage(), profile_cfg.effective_deployment, 0.0)
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = {
        "model": profile_cfg.effective_deployment,
        "query": query,
        "documents": list(documents),
        "top_n": min(top_k, len(documents)),
    }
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
    return decode_rerank_body(
        body,
        doc_count=len(documents),
        top_k=top_k,
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )


def call_http_rerank_sync(
    client: httpx.Client,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    query: str,
    documents: Sequence[str],
    top_k: int,
) -> RerankCallResult:
    """Sync call using a dedicated ``httpx.Client`` (safe inside running asyncio loops)."""
    if not documents or top_k <= 0:
        return RerankCallResult((), LLMUsage(), profile_cfg.effective_deployment, 0.0)
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = {
        "model": profile_cfg.effective_deployment,
        "query": query,
        "documents": list(documents),
        "top_n": min(top_k, len(documents)),
    }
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
    return decode_rerank_body(
        body,
        doc_count=len(documents),
        top_k=top_k,
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )
