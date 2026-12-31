"""Multi-provider LLM Registry: Providers -> Profiles -> Roles + CLI overrides (TC-11)."""

from __future__ import annotations

import threading
import time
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
    LLMBudgetExceededError,
    LLMProtocolCapabilityError,
    LLMProvider,
    LLMRequest,
    LLMResponse,
    LLMUsage,
)
from pgcompany.contracts.retrieval import RerankScore
from pgcompany.llm.auth import AuthProvider, build_auth_provider
from pgcompany.llm.drivers import (
    call_http_rerank,
    call_http_rerank_sync,
    call_openai_embeddings,
    call_openai_embeddings_sync,
    dispatch_chat_call,
    dispatch_chat_call_sync,
    get_chat_driver,
)
from pgcompany.llm.middleware import (
    AIMDConcurrencyController,
    ClockFn,
    CompanyBudgetGuardMiddleware,
    CompanyBudgetLedger,
    CooldownTracker,
    JitterFn,
    PinAndFallbackMiddleware,
    ProfileExecutor,
    RetryCooldownMiddleware,
    SleepFn,
    StaggerFn,
    SyncProfileExecutor,
    SyncSleepFn,
    UsageAndAuditMiddleware,
    UsageHistogramCollector,
    default_cooldown_stagger,
    default_jitter,
)

_NON_CHAT_DIALECTS: frozenset[str] = frozenset({"openai_embeddings", "http_rerank"})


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


class _SyncWireProfileExecutor:
    """Sync wire ``SyncProfileExecutor`` reusing ``LLMRegistry.get_sync_client``."""

    def __init__(
        self,
        *,
        registry: LLMRegistry,
        llm_cfg: LLMConfig,
        auths: dict[str, AuthProvider],
    ) -> None:
        self._registry = registry
        self._cfg = llm_cfg
        self._auths = auths

    def execute_profile_sync(self, profile_id: str, request: LLMRequest) -> LLMResponse:
        prof = self._cfg.profiles[profile_id]
        prov = self._cfg.providers[prof.provider]
        return dispatch_chat_call_sync(
            self._registry.get_sync_client(prof.provider),
            provider_id=prof.provider,
            profile_id=profile_id,
            provider_cfg=prov,
            profile_cfg=prof,
            auth=self._auths[prof.provider],
            request=request,
        )


class AsyncHTTPEmbeddingProvider:
    """Embedding client sharing budget, 429 cooldown, retry, and telemetry with Chat.

    - Async callers invoke ``aembed_batch()`` (shared ``httpx.AsyncClient``).
    - Sync callers (``EmbedWorker`` / ``PgHybridRetriever``) invoke ``embed_batch()`` using a
      lazily-created dedicated sync ``httpx.Client`` — NEVER calling ``asyncio.run()``, so it
      is 100% safe inside running asyncio event loops and repeated sync batches.
    """

    def __init__(
        self,
        *,
        registry: LLMRegistry,
        provider_id: str,
        profile_id: str,
        provider_cfg: LLMProviderConfig,
        profile_cfg: LLMProfileConfig,
        auth: AuthProvider,
    ) -> None:
        self._registry = registry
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
        if not texts:
            return ()

        async def _call() -> tuple[tuple[tuple[float, ...], ...], LLMUsage, str, float, str | None]:
            res = await call_openai_embeddings(
                self._registry.get_async_client(self._provider_id),
                provider_id=self._provider_id,
                profile_id=self._profile_id,
                provider_cfg=self._provider_cfg,
                profile_cfg=self._profile_cfg,
                auth=self._auth,
                texts=texts,
            )
            return res.vectors, res.usage, res.served_model, res.latency_ms, res.request_id

        return await self._registry.retry_middleware.run_auxiliary_async(
            profile_id=self._profile_id,
            company_id=company_id,
            caller_family="embedding",
            budget_ledger=self._registry.budget_ledger,
            call_fn=_call,
        )

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        company_id: UUID | None = None,
    ) -> tuple[tuple[float, ...], ...]:
        """Sync ``EmbeddingProvider`` seam backed by dedicated ``httpx.Client``."""
        if not texts:
            return ()

        def _call() -> tuple[tuple[tuple[float, ...], ...], LLMUsage, str, float, str | None]:
            res = call_openai_embeddings_sync(
                self._registry.get_sync_client(self._provider_id),
                provider_id=self._provider_id,
                profile_id=self._profile_id,
                provider_cfg=self._provider_cfg,
                profile_cfg=self._profile_cfg,
                auth=self._auth,
                texts=texts,
            )
            return res.vectors, res.usage, res.served_model, res.latency_ms, res.request_id

        return self._registry.retry_middleware.run_auxiliary_sync(
            profile_id=self._profile_id,
            company_id=company_id,
            caller_family="embedding",
            budget_ledger=self._registry.budget_ledger,
            call_fn=_call,
        )


class AsyncHTTPRerankProvider:
    """Rerank client sharing budget, 429 cooldown, retry, and telemetry with Chat."""

    def __init__(
        self,
        *,
        registry: LLMRegistry,
        provider_id: str,
        profile_id: str,
        provider_cfg: LLMProviderConfig,
        profile_cfg: LLMProfileConfig,
        auth: AuthProvider,
    ) -> None:
        self._registry = registry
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
        if not documents or top_k <= 0:
            return ()

        async def _call() -> tuple[tuple[RerankScore, ...], LLMUsage, str, float, str | None]:
            res = await call_http_rerank(
                self._registry.get_async_client(self._provider_id),
                provider_id=self._provider_id,
                profile_id=self._profile_id,
                provider_cfg=self._provider_cfg,
                profile_cfg=self._profile_cfg,
                auth=self._auth,
                query=query,
                documents=documents,
                top_k=top_k,
            )
            return res.scores, res.usage, res.served_model, res.latency_ms, res.request_id

        return await self._registry.retry_middleware.run_auxiliary_async(
            profile_id=self._profile_id,
            company_id=company_id,
            caller_family="rerank",
            budget_ledger=self._registry.budget_ledger,
            call_fn=_call,
        )

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        company_id: UUID | None = None,
    ) -> tuple[RerankScore, ...]:
        """Sync ``RerankProvider`` seam backed by dedicated ``httpx.Client``."""
        if not documents or top_k <= 0:
            return ()

        def _call() -> tuple[tuple[RerankScore, ...], LLMUsage, str, float, str | None]:
            res = call_http_rerank_sync(
                self._registry.get_sync_client(self._provider_id),
                provider_id=self._provider_id,
                profile_id=self._profile_id,
                provider_cfg=self._provider_cfg,
                profile_cfg=self._profile_cfg,
                auth=self._auth,
                query=query,
                documents=documents,
                top_k=top_k,
            )
            return res.scores, res.usage, res.served_model, res.latency_ms, res.request_id

        return self._registry.retry_middleware.run_auxiliary_sync(
            profile_id=self._profile_id,
            company_id=company_id,
            caller_family="rerank",
            budget_ledger=self._registry.budget_ledger,
            call_fn=_call,
        )


class LLMRegistry:
    """Owns shared HTTP clients, auth providers, cooldown tracker, and middleware chain."""

    def __init__(
        self,
        llm_cfg: LLMConfig,
        *,
        budget_cfg: BudgetConfig | None = None,
        role_overrides: Mapping[str, str] | None = None,
        environ: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sync_transport: httpx.BaseTransport | None = None,
        profile_executor: ProfileExecutor | None = None,
        sync_profile_executor: SyncProfileExecutor | None = None,
        audit_hook: LLMAuditHook | None = None,
        clock: ClockFn | None = None,
        sleeper: SleepFn | None = None,
        sync_sleeper: SyncSleepFn | None = None,
        jitter_fn: JitterFn = default_jitter,
        stagger_fn: StaggerFn = default_cooldown_stagger,
        aimd_max_concurrency: int = 16,
        aimd_recovery_successes: int = 3,
        max_cooldown_wait_s: float | None = None,
        source_id: str = "local",
    ) -> None:
        # Fail-closed at construction time: verify every completion dialect is registered!
        if profile_executor is None:
            for prov_id, prov_cfg in llm_cfg.providers.items():
                if prov_cfg.dialect not in _NON_CHAT_DIALECTS:
                    try:
                        get_chat_driver(prov_cfg.dialect)
                    except LLMProtocolCapabilityError as exc:
                        raise LLMProtocolCapabilityError(
                            f"Provider {prov_id!r} references unregistered dialect "
                            f"{prov_cfg.dialect!r}: {exc}",
                            status_code=None,
                            provider_id=prov_id,
                        ) from exc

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

        self._sync_transport: httpx.BaseTransport | None = (
            sync_transport
            if sync_transport is not None
            else (transport if isinstance(transport, httpx.BaseTransport) else None)
        )
        self._sync_lock = threading.Lock()
        self._sync_clients: dict[str, httpx.Client] = {}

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

        eff_clock = clock or time.monotonic
        self.budget_ledger = CompanyBudgetLedger.from_budget_config(budget_cfg)
        self.usage_collector = UsageHistogramCollector(source_id=source_id)
        self.cooldown_tracker = CooldownTracker(clock=eff_clock)
        self.aimd_controller = AIMDConcurrencyController(
            max_limit=aimd_max_concurrency,
            recovery_successes=aimd_recovery_successes,
            stagger_fn=stagger_fn,
        )

        wire: ProfileExecutor = (
            profile_executor
            if profile_executor is not None
            else _WireProfileExecutor(llm_cfg=llm_cfg, clients=self._clients, auths=self._auths)
        )
        sync_wire: SyncProfileExecutor | None = (
            sync_profile_executor
            if sync_profile_executor is not None
            else (
                _SyncWireProfileExecutor(registry=self, llm_cfg=llm_cfg, auths=self._auths)
                if profile_executor is None
                else None
            )
        )
        audited = UsageAndAuditMiddleware(
            wire,
            llm_cfg=llm_cfg,
            collector=self.usage_collector,
            audit_hook=audit_hook,
            clock=eff_clock,
            sync_inner=sync_wire,
        )
        retry_kwargs: dict[str, Any] = {
            "llm_cfg": llm_cfg,
            "cooldowns": self.cooldown_tracker,
            "collector": self.usage_collector,
            "audit_hook": audit_hook,
            "clock": eff_clock,
            "jitter_fn": jitter_fn,
            "aimd": self.aimd_controller,
            "max_cooldown_wait_s": max_cooldown_wait_s,
            "sync_inner": audited if sync_wire is not None else None,
        }
        if sleeper is not None:
            retry_kwargs["sleeper"] = sleeper
        if sync_sleeper is not None:
            retry_kwargs["sync_sleeper"] = sync_sleeper
        self.retry_middleware = RetryCooldownMiddleware(audited, **retry_kwargs)
        self._router = PinAndFallbackMiddleware(
            self.retry_middleware, llm_cfg=llm_cfg, role_map=self._roles, clock=eff_clock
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
        sync_transport: httpx.BaseTransport | None = None,
        profile_executor: ProfileExecutor | None = None,
        sync_profile_executor: SyncProfileExecutor | None = None,
        audit_hook: LLMAuditHook | None = None,
        clock: ClockFn | None = None,
        sleeper: SleepFn | None = None,
        sync_sleeper: SyncSleepFn | None = None,
        jitter_fn: JitterFn = default_jitter,
        stagger_fn: StaggerFn = default_cooldown_stagger,
        aimd_max_concurrency: int = 16,
        aimd_recovery_successes: int = 3,
        max_cooldown_wait_s: float | None = None,
    ) -> LLMRegistry:
        if app_cfg.budget.mode == "stub_zero_cost":
            raise LLMBudgetExceededError(
                "Cannot construct live LLMRegistry when budget.mode='stub_zero_cost' "
                "(set budget.mode='live_llm' with explicit positive USD & token caps)"
            )
        if app_cfg.llm is None:
            raise ValueError("AppConfig.llm is None; configure an 'llm:' section before building")
        return cls(
            app_cfg.llm,
            budget_cfg=app_cfg.budget,
            role_overrides=role_overrides,
            environ=environ,
            transport=transport,
            sync_transport=sync_transport,
            profile_executor=profile_executor,
            sync_profile_executor=sync_profile_executor,
            audit_hook=audit_hook,
            clock=clock,
            sleeper=sleeper,
            sync_sleeper=sync_sleeper,
            jitter_fn=jitter_fn,
            stagger_fn=stagger_fn,
            aimd_max_concurrency=aimd_max_concurrency,
            aimd_recovery_successes=aimd_recovery_successes,
            max_cooldown_wait_s=max_cooldown_wait_s,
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

    def get_async_client(self, provider_id: str) -> httpx.AsyncClient:
        return self._clients[provider_id]

    def get_sync_client(self, provider_id: str) -> httpx.Client:
        """Lazily create a dedicated sync ``httpx.Client`` for safe sync Embedding/Rerank."""
        with self._sync_lock:
            existing = self._sync_clients.get(provider_id)
            if existing is not None:
                return existing
            prov_cfg = self._cfg.providers[provider_id]
            kwargs: dict[str, Any] = {"timeout": httpx.Timeout(prov_cfg.timeout_seconds)}
            if self._sync_transport is not None:
                kwargs["transport"] = self._sync_transport
            client = httpx.Client(**kwargs)
            self._sync_clients[provider_id] = client
            return client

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
            registry=self,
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
            registry=self,
            provider_id=prof.provider,
            profile_id=pid,
            provider_cfg=prov,
            profile_cfg=prof,
            auth=self._auths[prof.provider],
        )

    def close_sync_clients(self) -> None:
        with self._sync_lock:
            clients = list(self._sync_clients.values())
            self._sync_clients.clear()
        for client in clients:
            client.close()

    async def aclose(self) -> None:
        self.close_sync_clients()
        for client in self._clients.values():
            await client.aclose()

    async def __aenter__(self) -> LLMRegistry:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()
