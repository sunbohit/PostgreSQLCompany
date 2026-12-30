"""OpenAI-compatible micro-batch Embeddings wire driver (``openai_embeddings``).

Strictly enforces ``HALFVEC(384)`` dimensionality (``EMBEDDING_DIMENSIONS = 384``) and L2
normalization so every cloud or TEI/vLLM backend plugs cleanly into TC-19 ``PgHybridRetriever``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from uuid import UUID

import httpx

from pgcompany.contracts.config import LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import LLMTransientServerError
from pgcompany.contracts.retrieval import EMBEDDING_DIMENSIONS, validate_embedding_vector
from pgcompany.llm.auth import AuthProvider
from pgcompany.llm.drivers._http import post_json, resolve_endpoint_url

_DEFAULT_PATHS: dict[str, str] = {
    "standard": "/embeddings",
    "azure_v1": "/openai/v1/embeddings",
    "azure_deployment": "/openai/deployments/{deployment}/embeddings",
}


def _l2_normalize(vec: tuple[float, ...]) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return tuple(v / norm for v in vec)


async def call_openai_embeddings(
    client: httpx.AsyncClient,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    texts: Sequence[str],
    company_id: UUID | None = None,
) -> tuple[tuple[float, ...], ...]:
    """Call an OpenAI / Azure / vLLM / TEI ``/embeddings`` endpoint and validate 384 dims."""
    del company_id
    if not texts:
        return ()
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = {
        "model": profile_cfg.effective_deployment,
        "input": list(texts),
        "dimensions": EMBEDDING_DIMENSIONS,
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
    raw_data = body.get("data")
    if not isinstance(raw_data, list) or len(raw_data) != len(texts):
        raise LLMTransientServerError(
            f"[{provider_id}/{profile_id}] Embeddings response count mismatch: "
            f"expected {len(texts)}, got {len(raw_data) if isinstance(raw_data, list) else None}",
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
    return tuple(vectors)
