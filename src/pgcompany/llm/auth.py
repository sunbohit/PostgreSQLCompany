"""Secret-safe authentication providers and explicit opt-in ``.env`` loader (TC-11 / Plan 07).

Security invariants:
1. Resolved secrets are ALWAYS wrapped in ``SecretStr`` (``__str__``/``__repr__`` return ``***``).
2. ``.env.local`` is NEVER implicitly loaded inside ``contracts/config.py``; callers opt in via
   ``load_dotenv_file()`` (e.g. CLI ``--env-file``).
3. ``azure_entra_id`` lazily imports ``azure.identity`` only when configured and offloads its
   synchronous ``get_token()`` onto ``asyncio.to_thread()`` so the event loop never blocks.
"""

from __future__ import annotations

import asyncio
import hmac
import importlib
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from pgcompany.contracts.config import LLMAuthConfig
from pgcompany.contracts.llm import LLMAuthError

_SENSITIVE_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "api-key",
        "x-api-key",
        "x-goog-api-key",
    }
)
_DEFAULT_AZURE_COGNITIVE_SCOPE = "https://cognitiveservices.azure.com/.default"


class SecretStr:
    """In-memory secret wrapper that never reveals its value in ``str()`` or ``repr()``."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        self._value = value

    def get_secret_value(self) -> str:
        return self._value

    def __str__(self) -> str:
        return "***"

    def __repr__(self) -> str:
        return "SecretStr('***')"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SecretStr):
            return hmac.compare_digest(self._value, other._value)
        return False

    def __hash__(self) -> int:
        return hash(self._value)


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of HTTP headers with all authentication values replaced by ``***``."""
    return {
        k: ("***" if k.strip().lower() in _SENSITIVE_HEADER_KEYS else v) for k, v in headers.items()
    }


def load_dotenv_file(path: str | Path, *, override: bool = False) -> tuple[str, ...]:
    """Explicitly load ``KEY=VALUE`` pairs from a local ``.env`` file into ``os.environ``.

    Returns the sorted tuple of environment variable names populated (never their values).
    """
    env_path = Path(path)
    if not env_path.is_file():
        raise FileNotFoundError(f"Environment file not found: {env_path}")
    loaded_keys: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if not key:
            continue
        if override or key not in os.environ:
            os.environ[key] = val
            loaded_keys.append(key)
    return tuple(sorted(loaded_keys))


class AuthProvider(Protocol):
    """Async & sync credential resolver returning HTTP auth headers without leaking secrets."""

    def get_headers_sync(self) -> dict[str, str]: ...

    async def get_headers(self) -> dict[str, str]: ...


class NoneAuthProvider:
    """No-op auth for local loopback inference servers (vLLM, SGLang, Ollama, TEI)."""

    def get_headers_sync(self) -> dict[str, str]:
        return {}

    async def get_headers(self) -> dict[str, str]:
        return {}


class EnvApiKeyAuthProvider:
    """Reads an API key strictly from an environment variable and wraps it in ``SecretStr``."""

    def __init__(
        self,
        *,
        env_var: str,
        header: str,
        prefix: str,
        provider_id: str,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._env_var = env_var
        self._header = header
        self._prefix = prefix
        self._provider_id = provider_id
        self._environ = environ

    def _resolve_secret(self) -> SecretStr:
        source = self._environ if self._environ is not None else os.environ
        raw = source.get(self._env_var, "").strip()
        if not raw:
            raise LLMAuthError(
                f"Missing or empty environment variable {self._env_var!r} "
                f"required by LLM provider {self._provider_id!r}",
                provider_id=self._provider_id,
            )
        return SecretStr(raw)

    def get_headers_sync(self) -> dict[str, str]:
        secret = self._resolve_secret()
        return {self._header: f"{self._prefix}{secret.get_secret_value()}"}

    async def get_headers(self) -> dict[str, str]:
        return self.get_headers_sync()


class AzureEntraIdAuthProvider:
    """Lazy-imported Azure Entra ID credential wrapper (non-blocking via ``to_thread``)."""

    def __init__(
        self,
        *,
        header: str,
        prefix: str,
        scope: str | None,
        provider_id: str,
    ) -> None:
        self._header = header
        self._prefix = prefix
        self._scope = scope or _DEFAULT_AZURE_COGNITIVE_SCOPE
        self._provider_id = provider_id
        self._credential: Any | None = None
        self._cached_token: SecretStr | None = None
        self._expires_at: float = 0.0
        self._lock = threading.Lock()

    def _ensure_credential(self) -> Any:
        if self._credential is not None:
            return self._credential
        try:
            az_mod = importlib.import_module("azure.identity")
        except ImportError as exc:
            raise LLMAuthError(
                f"Provider {self._provider_id!r} uses auth.kind='azure_entra_id' which requires "
                "the optional extra: pip install 'pgcompany[llm,azure-auth]'",
                provider_id=self._provider_id,
            ) from exc
        self._credential = az_mod.DefaultAzureCredential()
        return self._credential

    def get_headers_sync(self) -> dict[str, str]:
        now = time.time()
        if self._cached_token is not None and now < self._expires_at - 60.0:
            return {self._header: f"{self._prefix}{self._cached_token.get_secret_value()}"}
        with self._lock:
            now = time.time()
            if self._cached_token is not None and now < self._expires_at - 60.0:
                return {self._header: f"{self._prefix}{self._cached_token.get_secret_value()}"}
            cred = self._ensure_credential()
            try:
                access_token = cred.get_token(self._scope)
            except Exception as exc:  # pragma: no cover - depends on external azure-identity
                raise LLMAuthError(
                    f"Azure Entra ID token acquisition failed for {self._provider_id!r}: "
                    f"{type(exc).__name__}",
                    provider_id=self._provider_id,
                ) from exc
            self._cached_token = SecretStr(str(access_token.token))
            self._expires_at = float(getattr(access_token, "expires_on", now + 300.0))
            return {self._header: f"{self._prefix}{self._cached_token.get_secret_value()}"}

    async def get_headers(self) -> dict[str, str]:
        return await asyncio.to_thread(self.get_headers_sync)


def build_auth_provider(
    auth_cfg: LLMAuthConfig,
    *,
    provider_id: str,
    environ: Mapping[str, str] | None = None,
) -> AuthProvider:
    """Construct the concrete ``AuthProvider`` for one ``LLMProviderConfig``."""
    if auth_cfg.kind == "none":
        return NoneAuthProvider()
    if auth_cfg.kind == "env_api_key":
        if not auth_cfg.env_var:
            raise LLMAuthError("auth.env_var is required", provider_id=provider_id)
        return EnvApiKeyAuthProvider(
            env_var=auth_cfg.env_var,
            header=auth_cfg.header,
            prefix=auth_cfg.prefix,
            provider_id=provider_id,
            environ=environ,
        )
    if auth_cfg.kind == "azure_entra_id":
        return AzureEntraIdAuthProvider(
            header=auth_cfg.header,
            prefix=auth_cfg.prefix,
            scope=auth_cfg.scope,
            provider_id=provider_id,
        )
    raise LLMAuthError(f"Unsupported auth kind {auth_cfg.kind!r}", provider_id=provider_id)


__all__ = [
    "AuthProvider",
    "AzureEntraIdAuthProvider",
    "EnvApiKeyAuthProvider",
    "NoneAuthProvider",
    "SecretStr",
    "build_auth_provider",
    "load_dotenv_file",
    "redact_headers",
]
