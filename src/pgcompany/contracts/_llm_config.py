"""Strict Pydantic v2 three-tier LLM configuration models (TC-11 / Plan 07).

Strictly obeys ``R1-CONTRACTS-PURE`` (ZERO ``httpx``, ZERO ``.env`` disk loading).
Enforces all seven Plan 07 safety & consistency redlines at config-parse time:
1. ``auth.env_var`` regex + plaintext-key rejection (blocks ``sk-...``, hex keys, spaces).
2. ``base_url`` requires ``https://`` (``http://`` permitted ONLY for local loopback).
3. Sensitive auth headers forbidden in ``extra_headers``.
4. Reference closure (providers -> profiles -> roles / fallbacks).
5. Fallbacks DAG strictly acyclic; ``pinned=True`` mutually exclusive with non-empty fallbacks.
6. ``openai_embeddings`` profiles enforce ``dimensions == 384`` (aligned with ``HALFVEC(384)``).
7. Cloud profiles (``auth.kind != "none"``) forbid silent ``$0`` pricing bypass unless
   ``allow_zero_pricing=True`` is explicitly declared.
"""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pgcompany.contracts.llm import EMBEDDING_DIMENSIONS, ReasoningEffort

_DIALECT_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
BUILTIN_LLM_DIALECTS: frozenset[str] = frozenset(
    {
        "openai_responses",
        "openai_chat",
        "anthropic_messages",
        "gemini_generate",
        "openai_embeddings",
        "http_rerank",
    }
)
LLMDialect = str
LLMUrlStyle = Literal["standard", "azure_v1", "azure_deployment", "custom"]
LLMAuthKind = Literal["env_api_key", "azure_entra_id", "none"]
LLMCacheStyle = Literal["none", "implicit_prefix", "anthropic_explicit"]
MaxTokensField = Literal["max_output_tokens", "max_completion_tokens", "max_tokens"]

_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,63}$")
_PURE_HEX_KEY_RE = re.compile(r"^[0-9A-F]{24,}$")
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_FORBIDDEN_EXTRA_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
    }
)


class _StrictLLMModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMAuthConfig(_StrictLLMModel):
    """Secret-free authentication descriptor (references env var name or Entra scope)."""

    kind: LLMAuthKind = "env_api_key"
    env_var: str | None = None
    header: str = Field(default="Authorization", min_length=1)
    prefix: str = "Bearer "
    scope: str | None = None

    @model_validator(mode="after")
    def _validate_auth_contract(self) -> LLMAuthConfig:
        if self.kind == "env_api_key":
            if self.env_var is None or not self.env_var.strip():
                raise ValueError("auth.env_var is required when auth.kind == 'env_api_key'")
            if not _ENV_VAR_NAME_RE.fullmatch(self.env_var) or _PURE_HEX_KEY_RE.fullmatch(
                self.env_var
            ):
                raise ValueError(
                    "auth.env_var must be an uppercase environment variable name matching "
                    "^[A-Z][A-Z0-9_]{2,63}$ (never a plaintext API key)"
                )
        elif self.kind == "none":
            if self.env_var is not None:
                raise ValueError("auth.env_var must be omitted when auth.kind == 'none'")
        elif self.kind == "azure_entra_id" and self.env_var is not None:
            raise ValueError("auth.env_var must be omitted when auth.kind == 'azure_entra_id'")
        return self


class LLMProviderConfig(_StrictLLMModel):
    """HTTP transport, URL style, timeouts, and auth descriptor for one model endpoint."""

    dialect: LLMDialect = Field(min_length=2)
    base_url: str = Field(min_length=1)
    url_style: LLMUrlStyle = "standard"
    path_template: str | None = None
    extra_query_params: dict[str, str] = Field(default_factory=dict)
    extra_headers: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    total_request_timeout_seconds: float = Field(default=120.0, gt=0.0, le=1_800.0)
    max_cooldown_wait_seconds: float = Field(default=120.0, ge=0.0, le=1_800.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    auth: LLMAuthConfig = Field(default_factory=LLMAuthConfig)

    @field_validator("dialect")
    @classmethod
    def _validate_dialect_identifier(cls, value: str) -> str:
        cleaned = value.strip()
        if not _DIALECT_NAME_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid LLM dialect {value!r}: must match ^[a-z][a-z0-9_]{{1,47}}$")
        return cleaned

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        scheme = parsed.scheme.lower()
        host = (parsed.hostname or "").lower()
        if scheme not in ("https", "http"):
            raise ValueError(f"base_url must use https:// (or loopback http://), got {value!r}")
        if not host:
            raise ValueError(f"base_url must include a valid hostname, got {value!r}")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("base_url must never embed credentials")
        if parsed.query or parsed.fragment:
            raise ValueError(
                "base_url must not contain query parameters or fragments "
                "(use extra_query_params instead)"
            )
        if scheme == "http" and host not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"Plaintext http:// base_url is forbidden for non-loopback host {host!r}; "
                "use https://"
            )
        return cleaned

    @field_validator("extra_headers")
    @classmethod
    def _reject_secret_headers(cls, headers: dict[str, str]) -> dict[str, str]:
        for key in headers:
            if key.strip().lower() in _FORBIDDEN_EXTRA_HEADERS:
                raise ValueError(
                    f"Sensitive auth header {key!r} must not appear in extra_headers "
                    "(configure auth.env_var instead)"
                )
        return headers

    @model_validator(mode="after")
    def _validate_timeouts_and_path(self) -> LLMProviderConfig:
        if self.total_request_timeout_seconds < self.timeout_seconds:
            raise ValueError("total_request_timeout_seconds must be >= timeout_seconds")
        if self.url_style == "custom" and (
            self.path_template is None or not self.path_template.strip()
        ):
            raise ValueError("path_template is required when url_style == 'custom'")
        if self.path_template is not None and not self.path_template.startswith("/"):
            raise ValueError("path_template must start with '/'")
        return self


class LLMProfileCapabilities(_StrictLLMModel):
    """Data-driven model capabilities (eliminates scattered ``if model in name`` hacks)."""

    supports_tools: bool = True
    supports_temperature: bool = True
    supports_strict_tool_schema: bool = False
    reasoning_effort: ReasoningEffort | None = None
    cache_style: LLMCacheStyle = "implicit_prefix"
    max_tokens_field: MaxTokensField | None = None
    supports_prompt_cache_key: bool = False
    send_dimensions: bool = True


class LLMPricingConfig(_StrictLLMModel):
    """Per-1M-token USD TOTAL pricing including cached reads and cache writes.

    ``cached_input`` and ``cache_write`` default to ``None``, which inherits ``input`` (exact
    for OpenAI/Azure/vLLM implicit prefix caching where cache writes cost 1.0x ``input``).
    Specify ``cache_write`` explicitly only when a vendor charges a distinct total write rate
    (e.g. Anthropic 1.25x ``input``).
    """

    input: float = Field(default=0.0, ge=0.0)
    cached_input: float | None = Field(default=None, ge=0.0)
    cache_write: float | None = Field(default=None, ge=0.0)
    output: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _validate_cache_write_rate(self) -> LLMPricingConfig:
        if self.input > 0.0 and self.cache_write is not None and self.cache_write < self.input:
            raise ValueError(
                "pricing_per_1m_usd.cache_write is a TOTAL per-1M token rate (not an extra "
                "surcharge) and cannot be lower than input when input > 0; omit cache_write "
                "to bill cache-creation tokens at the standard input rate"
            )
        return self

    @property
    def effective_cached_input(self) -> float:
        return self.input if self.cached_input is None else self.cached_input

    @property
    def effective_cache_write(self) -> float:
        return self.input if self.cache_write is None else self.cache_write


class LLMProfileConfig(_StrictLLMModel):
    """Named model deployment, capability declaration, pricing, and fallback policy."""

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    deployment: str | None = None
    max_output_tokens: int = Field(default=4_096, ge=1, le=262_144)
    dimensions: int | None = None
    capabilities: LLMProfileCapabilities = Field(default_factory=LLMProfileCapabilities)
    pricing_per_1m_usd: LLMPricingConfig | None = None
    allow_zero_pricing: bool = False
    pinned: bool = False
    fallbacks: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_profile(self) -> LLMProfileConfig:
        if self.pinned and self.fallbacks:
            raise ValueError(
                "pinned=True is mutually exclusive with non-empty fallbacks "
                "(measurement/judge profiles cannot silently switch models)"
            )
        if self.dimensions is not None and self.dimensions != EMBEDDING_DIMENSIONS:
            raise ValueError(
                "Embedding profile dimensions must equal PostgreSQL "
                f"HALFVEC({EMBEDDING_DIMENSIONS}), got {self.dimensions}"
            )
        if len(set(self.fallbacks)) != len(self.fallbacks):
            raise ValueError("fallbacks must not contain duplicate profile IDs")
        return self

    @property
    def effective_deployment(self) -> str:
        return self.deployment or self.model

    @property
    def effective_pricing(self) -> LLMPricingConfig:
        return self.pricing_per_1m_usd or LLMPricingConfig()


class LLMConfig(_StrictLLMModel):
    """Three-tier model configuration: ``providers -> profiles -> roles``."""

    providers: dict[str, LLMProviderConfig] = Field(min_length=1)
    profiles: dict[str, LLMProfileConfig] = Field(min_length=1)
    roles: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_closure_pricing_and_dag(self) -> LLMConfig:
        for pid, profile in self.profiles.items():
            provider = self.providers.get(profile.provider)
            if provider is None:
                raise ValueError(
                    f"Profile {pid!r} references unknown provider {profile.provider!r}"
                )
            if provider.dialect == "openai_embeddings" and (
                profile.dimensions != EMBEDDING_DIMENSIONS
            ):
                raise ValueError(
                    f"Embedding profile {pid!r} must declare dimensions={EMBEDDING_DIMENSIONS}"
                )
            if provider.auth.kind != "none" and not profile.allow_zero_pricing:
                p = profile.pricing_per_1m_usd
                if p is None:
                    raise ValueError(
                        f"Cloud profile {pid!r} (auth.kind={provider.auth.kind!r}) must declare "
                        "explicit pricing_per_1m_usd (or set allow_zero_pricing=True)"
                    )
                if provider.dialect != "http_rerank" and p.input == 0.0 and p.output == 0.0:
                    raise ValueError(
                        f"Cloud profile {pid!r} cannot default to $0 pricing "
                        "(set real pricing_per_1m_usd or explicit allow_zero_pricing=True)"
                    )
            for fb in profile.fallbacks:
                if fb not in self.profiles:
                    raise ValueError(f"Profile {pid!r} fallback references unknown profile {fb!r}")

        for role_name, target_pid in self.roles.items():
            if target_pid not in self.profiles:
                raise ValueError(f"Role {role_name!r} references unknown profile {target_pid!r}")

        # Strict cycle check on fallback DAG (white=0, gray=1, black=2)
        color: dict[str, int] = {pid: 0 for pid in self.profiles}

        def _dfs(node: str, trail: list[str]) -> None:
            color[node] = 1
            for nxt in self.profiles[node].fallbacks:
                if color[nxt] == 1:
                    cycle = " -> ".join([*trail, nxt])
                    raise ValueError(f"Cycle detected in LLM profile fallbacks: {cycle}")
                if color[nxt] == 0:
                    _dfs(nxt, [*trail, nxt])
            color[node] = 2

        for pid in sorted(self.profiles):
            if color[pid] == 0:
                _dfs(pid, [pid])

        return self


__all__ = [
    "BUILTIN_LLM_DIALECTS",
    "LLMAuthConfig",
    "LLMAuthKind",
    "LLMCacheStyle",
    "LLMConfig",
    "LLMDialect",
    "LLMPricingConfig",
    "LLMProfileCapabilities",
    "LLMProfileConfig",
    "LLMProviderConfig",
    "LLMUrlStyle",
    "MaxTokensField",
]
