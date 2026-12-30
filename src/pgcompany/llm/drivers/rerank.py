"""HTTP Cross-Encoder Rerank wire driver (``http_rerank`` — Cohere / TEI / vLLM / Jina)."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

import httpx

from pgcompany.contracts.config import LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import LLMTransientServerError
from pgcompany.contracts.retrieval import RerankScore
from pgcompany.llm.auth import AuthProvider
from pgcompany.llm.drivers._http import post_json, resolve_endpoint_url

_DEFAULT_PATHS: dict[str, str] = {
    "standard": "/rerank",
}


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
    company_id: UUID | None = None,
) -> tuple[RerankScore, ...]:
    """Call a standard ``/rerank`` endpoint and return ``(score DESC, index ASC)`` scores."""
    del company_id
    if not documents or top_k <= 0:
        return ()
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = {
        "model": profile_cfg.effective_deployment,
        "query": query,
        "documents": list(documents),
        "top_n": min(top_k, len(documents)),
    }
    headers = {"Content-Type": "application/json", **provider_cfg.extra_headers}
    headers.update(await auth.get_headers())
    body, _resp_headers, _latency_ms = await post_json(
        client,
        url=url,
        headers=headers,
        query_params=provider_cfg.extra_query_params,
        payload=payload,
        timeout_seconds=provider_cfg.timeout_seconds,
        provider_id=provider_id,
        profile_id=profile_id,
    )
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
        if 0 <= idx < len(documents):
            scored.append(RerankScore(index=idx, score=score))
    scored.sort(key=lambda r: (-r.score, r.index))
    return tuple(scored[:top_k])
