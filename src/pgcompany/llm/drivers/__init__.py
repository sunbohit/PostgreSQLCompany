"""Extensible dialect registry mapping ``LLMDialect`` names to thin ``httpx`` drivers."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx

from pgcompany.contracts.config import LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import LLMProtocolCapabilityError, LLMRequest, LLMResponse
from pgcompany.llm.auth import AuthProvider
from pgcompany.llm.drivers.anthropic import (
    call_anthropic_messages,
    call_anthropic_messages_sync,
)
from pgcompany.llm.drivers.embeddings import (
    EmbeddingsCallResult,
    call_openai_embeddings,
    call_openai_embeddings_sync,
)
from pgcompany.llm.drivers.openai_chat import call_openai_chat, call_openai_chat_sync
from pgcompany.llm.drivers.openai_responses import (
    call_openai_responses,
    call_openai_responses_sync,
)
from pgcompany.llm.drivers.rerank import (
    RerankCallResult,
    call_http_rerank,
    call_http_rerank_sync,
)

ChatDriverFn = Callable[..., Awaitable[LLMResponse]]
SyncChatDriverFn = Callable[..., LLMResponse]

_CHAT_DRIVERS: dict[str, ChatDriverFn] = {
    "openai_responses": call_openai_responses,
    "openai_chat": call_openai_chat,
    "anthropic_messages": call_anthropic_messages,
}

_SYNC_CHAT_DRIVERS: dict[str, SyncChatDriverFn] = {
    "openai_responses": call_openai_responses_sync,
    "openai_chat": call_openai_chat_sync,
    "anthropic_messages": call_anthropic_messages_sync,
}


def register_chat_driver(
    dialect: str,
    driver: ChatDriverFn,
    *,
    sync_driver: SyncChatDriverFn | None = None,
) -> None:
    """Register an additional completion wire dialect (e.g. ``gemini_generate`` or custom)."""
    if not dialect.strip():
        raise ValueError("dialect must be non-empty")
    _CHAT_DRIVERS[dialect] = driver
    if sync_driver is not None:
        _SYNC_CHAT_DRIVERS[dialect] = sync_driver


def get_chat_driver(dialect: str) -> ChatDriverFn:
    """Resolve the registered async completion driver for ``dialect``."""
    driver = _CHAT_DRIVERS.get(dialect)
    if driver is None:
        raise LLMProtocolCapabilityError(
            f"No completion driver registered for dialect {dialect!r} "
            f"(available: {sorted(_CHAT_DRIVERS)})",
            status_code=None,
        )
    return driver


def get_sync_chat_driver(dialect: str) -> SyncChatDriverFn:
    """Resolve the registered sync completion driver for ``dialect``."""
    driver = _SYNC_CHAT_DRIVERS.get(dialect)
    if driver is None:
        raise LLMProtocolCapabilityError(
            f"No sync completion driver registered for dialect {dialect!r} "
            f"(available: {sorted(_SYNC_CHAT_DRIVERS)})",
            status_code=None,
        )
    return driver


async def dispatch_chat_call(
    client: httpx.AsyncClient,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    request: LLMRequest,
) -> LLMResponse:
    """Dispatch one completion request to its dialect driver."""
    driver = get_chat_driver(provider_cfg.dialect)
    return await driver(
        client,
        provider_id=provider_id,
        profile_id=profile_id,
        provider_cfg=provider_cfg,
        profile_cfg=profile_cfg,
        auth=auth,
        request=request,
    )


def dispatch_chat_call_sync(
    client: httpx.Client,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    request: LLMRequest,
) -> LLMResponse:
    """Dispatch one sync completion request to its dialect driver."""
    driver = get_sync_chat_driver(provider_cfg.dialect)
    return driver(
        client,
        provider_id=provider_id,
        profile_id=profile_id,
        provider_cfg=provider_cfg,
        profile_cfg=profile_cfg,
        auth=auth,
        request=request,
    )


__all__ = [
    "ChatDriverFn",
    "EmbeddingsCallResult",
    "RerankCallResult",
    "SyncChatDriverFn",
    "call_anthropic_messages",
    "call_anthropic_messages_sync",
    "call_http_rerank",
    "call_http_rerank_sync",
    "call_openai_chat",
    "call_openai_chat_sync",
    "call_openai_embeddings",
    "call_openai_embeddings_sync",
    "call_openai_responses",
    "call_openai_responses_sync",
    "dispatch_chat_call",
    "dispatch_chat_call_sync",
    "get_chat_driver",
    "get_sync_chat_driver",
    "register_chat_driver",
]
