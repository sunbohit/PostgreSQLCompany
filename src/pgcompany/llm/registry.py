"""Multi-provider LLM Registry: Providers -> Profiles -> Roles + CLI overrides (TC-11)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

import httpx

from pgcompany.contracts.config import (
    AppConfig,
    BudgetConfig,
    LLMConfig,
    LLMProfileConfig,
    LLMProviderConfig,
)
from pgcompany.contracts.llm import (
    EMBEDDING_DIMENSIONS,
    LLMAuditHook,
    LLMProtocolCapabilityError,
    LLMProvider,
    LLMRequest,
    LLMResponse,
)
from pgcompany.contracts.retrieval import RerankScore
from pgcompany.llm.auth import AuthProvider, build_auth_provider
from pgcompany.llm.drivers import (
    call_http_rerank,
    call_openai_embeddings,
    dispatch_chat_call,
)
from pgcompany.llm.middleware import (
    ClockFn,
    CompanyBudgetGuardMiddleware,
    CompanyBudgetLedger,
    PinAndFallbackMiddleware,
    RetryCooldownMiddleware,
    SleepFn,
    UsageAndAuditMiddleware,
    UsageHistogramCollector,
)


def parse_role_overrides(raw_overrides: Sequence[str]) -> dict[str, str]:
    """Parse ``--llm-role role=profile`` CLI items into a validated dict."""
    overrides: dict[str, str] = {}
    for item in raw_overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --llm-role value {item!r}: expected 'role=profile'")
        role, profile = item.split("=", 1)
        role = role.strip()
        profile = profile.strip()
        if not role or not profile:
            raise ValueError(f"Invalid --llm-role value {item!r}: empty role or profile")
        overrides[role] = profile
    return overrides


class _WireProfileExecutor:
    """Innermost ``ProfileExecutor`` dispatching directly to the configured dialect driver."""

    def __init__(
        self,
        *,
        llm_cfg: LLMConfig,
        clients: dict[str, httpx.AsyncClient],
        auths: dict[str, AuthProvider],
    ) -> None:
        self._cfg = llm_cfg
        self._clients = clients
        self._auths = auths

    async def execute_profile(self, profile_id: str, request: LLMRequest) -> LLMResponse:
        prof = self._cfg.profiles[profile_id]
        prov = self._cfg.providers[prof.provider]
        return await dispatch_chat_call(
            self._clients[prof.provider],
            provider_id=prof.provider,
            profile_id=profile_id,
            provider_cfg=prov,
            profile_cfg=prof,
            auth=self._auths[prof.provider],
            request=request,
        )


class AsyncHTTPEmbeddingProvider:
    """Async embedding client backed by ``openai_embeddings`` with strict 384-d check."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        provider_id: str,
        profile_id: str,
        provider_cfg: LLMProviderConfig,
        profile_cfg: LLMProfileConfig,
        auth: AuthProvider,
    ) -> None:
        self._client = client
        self._provider_id = provider_id
        self._profile_id = profile_id
        self._provider_cfg = provider_cfg
        self._profile_cfg = profile_cfg
        self._auth = auth

    @property
    def model_id(self) -> str:
        return self._profile_cfg.model

    @property
    def dimensions(self) -> int:
        return EMBEDDING_DIMENSIONS

    async def aembed_batch(
        self,
        texts: Sequence[str],
        *,
        company_id: UUID | None = None,
    ) -> tuple[tuple[float, ...], ...]:
        return await call_openai_embeddings(
            self._client,
            provider_id=self._provider_id,
            profile_id=self._profile_id,
            provider_cfg=self._provider_cfg,
            profile_cfg=self._profile_cfg,
            auth=self._auth,
            texts=texts,
            company_id=company_id,
        )

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        company_id: UUID | None = None,
    ) -> tuple[tuple[float, ...], ...]:
        """Sync ``EmbeddingProvider`` seam for ``EmbedWorker`` / ``PgHybridRetriever``."""
        return asyncio.run(self.aembed_batch(texts, company_id=company_id))


class AsyncHTTPRerankProvider:
    """Async rerank client backed by ``http_rerank`` matching ``RerankProvider``."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient,
        provider_id: str,
        profile_id: str,
        provider_cfg: LLMProviderConfig,
        profile_cfg: LLMProfileConfig,
        auth: AuthProvider,
    ) -> None:
        self._client = client
        self._provider_id = provider_id
        self._profile_id = profile_id
        self._provider_cfg = provider_cfg
        self._profile_cfg = profile_cfg
        self._auth = auth

    @property
    def model_id(self) -> str:
        return self._profile_cfg.model

    async def arerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        company_id: UUID | None = None,
    ) -> tuple[RerankScore, ...]:
        return await call_http_rerank(
            self._client,
            provider_id=self._provider_id,
            profile_id=self._profile_id,
            provider_cfg=self._provider_cfg,
            profile_cfg=self._profile_cfg,
            auth=self._auth,
            query=query,
            documents=documents,
            top_k=top_k,
            company_id=company_id,
        )

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        company_id: UUID | None = None,
    ) -> tuple[RerankScore, ...]:
        """Sync ``RerankProvider`` seam for ``PgHybridRetriever``."""
        return asyncio.run(self.arerank(query, documents, top_k=top_k, company_id=company_id))


class LLMRegistry:
    """Owns shared ``httpx.AsyncClient`` pools, auth providers, and the middleware chain."""

    def __init__(
        self,
        llm_cfg: LLMConfig,
        *,
        budget_cfg: BudgetConfig | None = None,
        role_overrides: Mapping[str, str] | None = None,
        environ: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        audit_hook: LLMAuditHook | None = None,
        clock: ClockFn | None = None,
        sleeper: SleepFn | None = None,
        source_id: str = "local",
    ) -> None:
        self._cfg = llm_cfg
        merged_roles = dict(llm_cfg.roles)
        if role_overrides:
            for rname, pid in role_overrides.items():
                if pid not in llm_cfg.profiles:
                    raise ValueError(
                        f"Role override {rname!r}={pid!r} references unknown profile {pid!r}"
                    )
                merged_roles[rname] = pid
        self._roles = merged_roles

        self._clients: dict[str, httpx.AsyncClient] = {}
        self._auths: dict[str, AuthProvider] = {}
        for prov_id, prov_cfg in llm_cfg.providers.items():
            client_kwargs: dict[str, Any] = {
                "timeout": httpx.Timeout(prov_cfg.timeout_seconds),
            }
            if transport is not None:
                client_kwargs["transport"] = transport
            self._clients[prov_id] = httpx.AsyncClient(**client_kwargs)
            self._auths[prov_id] = build_auth_provider(
                prov_cfg.auth, provider_id=prov_id, environ=environ
            )

        self.budget_ledger = CompanyBudgetLedger.from_budget_config(budget_cfg)
        self.usage_collector = UsageHistogramCollector(source_id=source_id)

        wire = _WireProfileExecutor(llm_cfg=llm_cfg, clients=self._clients, auths=self._auths)
        audited = UsageAndAuditMiddleware(
            wire, llm_cfg=llm_cfg, collector=self.usage_collector, audit_hook=audit_hook
        )
        retry_kwargs: dict[str, Any] = {"llm_cfg": llm_cfg}
        if clock is not None:
            retry_kwargs["clock"] = clock
        if sleeper is not None:
            retry_kwargs["sleeper"] = sleeper
        self.retry_middleware = RetryCooldownMiddleware(audited, **retry_kwargs)
        self._router = PinAndFallbackMiddleware(
            self.retry_middleware, llm_cfg=llm_cfg, role_map=self._roles
        )
        self._provider: LLMProvider = CompanyBudgetGuardMiddleware(
            self._router, ledger=self.budget_ledger, close_fn=self.aclose
        )

    @classmethod
    def from_app_config(
        cls,
        app_cfg: AppConfig,
        *,
        role_overrides: Mapping[str, str] | None = None,
        environ: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        audit_hook: LLMAuditHook | None = None,
        clock: ClockFn | None = None,
        sleeper: SleepFn | None = None,
    ) -> LLMRegistry:
        if app_cfg.llm is None:
            raise ValueError("AppConfig.llm is None; configure an 'llm:' section before building")
        return cls(
            app_cfg.llm,
            budget_cfg=app_cfg.budget,
            role_overrides=role_overrides,
            environ=environ,
            transport=transport,
            audit_hook=audit_hook,
            clock=clock,
            sleeper=sleeper,
        )

    @property
    def config(self) -> LLMConfig:
        return self._cfg

    @property
    def roles(self) -> dict[str, str]:
        return dict(self._roles)

    @property
    def provider(self) -> LLMProvider:
        """Return the fully wrapped ``LLMProvider`` ready for ``LLMDecisionAdapter``."""
        return self._provider

    def resolve_profile(self, role_or_profile: str) -> tuple[str, LLMProfileConfig]:
        pid = self._roles.get(role_or_profile, role_or_profile)
        if pid not in self._cfg.profiles:
            raise ValueError(f"Unknown LLM role or profile {role_or_profile!r}")
        return pid, self._cfg.profiles[pid]

    def get_embedding_provider(
        self, role_or_profile: str = "embedder"
    ) -> AsyncHTTPEmbeddingProvider:
        pid, prof = self.resolve_profile(role_or_profile)
        prov = self._cfg.providers[prof.provider]
        if prov.dialect != "openai_embeddings":
            raise LLMProtocolCapabilityError(
                f"Profile {pid!r} uses dialect {prov.dialect!r}, expected 'openai_embeddings'",
                status_code=None,
                provider_id=prof.provider,
                profile_id=pid,
            )
        return AsyncHTTPEmbeddingProvider(
            client=self._clients[prof.provider],
            provider_id=prof.provider,
            profile_id=pid,
            provider_cfg=prov,
            profile_cfg=prof,
            auth=self._auths[prof.provider],
        )

    def get_rerank_provider(self, role_or_profile: str = "reranker") -> AsyncHTTPRerankProvider:
        pid, prof = self.resolve_profile(role_or_profile)
        prov = self._cfg.providers[prof.provider]
        if prov.dialect != "http_rerank":
            raise LLMProtocolCapabilityError(
                f"Profile {pid!r} uses dialect {prov.dialect!r}, expected 'http_rerank'",
                status_code=None,
                provider_id=prof.provider,
                profile_id=pid,
            )
        return AsyncHTTPRerankProvider(
            client=self._clients[prof.provider],
            provider_id=prof.provider,
            profile_id=pid,
            provider_cfg=prov,
            profile_cfg=prof,
            auth=self._auths[prof.provider],
        )

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.aclose()

    async def __aenter__(self) -> LLMRegistry:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()
