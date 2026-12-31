"""Neutral lightweight multi-provider LLM transport package (TC-11 / Plan 07).

Strictly obeys ``R9-LLM-PURE-TRANSPORT``: depends ONLY on ``pgcompany.contracts.*`` and
``httpx`` (zero ``store/``, ``kernel/``, ``simulation/``, ``agents/``, ``evaluation/``, or
``operations/`` imports).
"""

from pgcompany.llm.auth import (
    AuthProvider,
    AzureEntraIdAuthProvider,
    EnvApiKeyAuthProvider,
    NoneAuthProvider,
    SecretStr,
    build_auth_provider,
    load_dotenv_file,
    redact_headers,
)
from pgcompany.llm.drivers import (
    ChatDriverFn,
    get_chat_driver,
    register_chat_driver,
)
from pgcompany.llm.middleware import (
    LATENCY_BUCKET_BOUNDS_MS,
    AIMDConcurrencyController,
    AIMDLease,
    AIMDStateSnapshot,
    CompanyBudgetGuardMiddleware,
    CompanyBudgetLedger,
    CooldownTracker,
    PinAndFallbackMiddleware,
    ProfileExecutor,
    RetryCooldownMiddleware,
    SyncProfileExecutor,
    UsageAndAuditMiddleware,
    UsageBucketSnapshot,
    UsageHistogramCollector,
    classify_error_bucket,
    default_jitter,
    latency_bucket_index,
)
from pgcompany.llm.probe import ProbeCheckResult, ProbeReport, run_profile_probe
from pgcompany.llm.registry import (
    AsyncHTTPEmbeddingProvider,
    AsyncHTTPRerankProvider,
    LLMRegistry,
    parse_role_overrides,
)

__all__ = [
    "LATENCY_BUCKET_BOUNDS_MS",
    "AIMDConcurrencyController",
    "AIMDLease",
    "AIMDStateSnapshot",
    "AsyncHTTPEmbeddingProvider",
    "AsyncHTTPRerankProvider",
    "AuthProvider",
    "AzureEntraIdAuthProvider",
    "ChatDriverFn",
    "CompanyBudgetGuardMiddleware",
    "CompanyBudgetLedger",
    "CooldownTracker",
    "EnvApiKeyAuthProvider",
    "LLMRegistry",
    "NoneAuthProvider",
    "PinAndFallbackMiddleware",
    "ProbeCheckResult",
    "ProbeReport",
    "ProfileExecutor",
    "RetryCooldownMiddleware",
    "SecretStr",
    "SyncProfileExecutor",
    "UsageAndAuditMiddleware",
    "UsageBucketSnapshot",
    "UsageHistogramCollector",
    "build_auth_provider",
    "classify_error_bucket",
    "default_jitter",
    "get_chat_driver",
    "latency_bucket_index",
    "load_dotenv_file",
    "parse_role_overrides",
    "redact_headers",
    "register_chat_driver",
    "run_profile_probe",
]
