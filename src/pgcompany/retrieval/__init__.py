"""Bitemporal ACL hybrid retrieval, record reader, and EvidenceBundle builder [core]."""

from pgcompany.retrieval.embed_worker import EmbedBatchReport, EmbedWorker
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.port import RetrievalConfig, RetrievalPort
from pgcompany.retrieval.rerank_client import (
    DeterministicHashEmbeddingProvider,
    DisabledRerankProvider,
    LexicalCrossRerankProvider,
    LocalONNXEmbeddingProvider,
    QueryCacheStats,
    QueryEmbeddingCache,
    RerankClient,
)

__all__ = [
    "DeterministicHashEmbeddingProvider",
    "DisabledRerankProvider",
    "EmbedBatchReport",
    "EmbedWorker",
    "LexicalCrossRerankProvider",
    "LocalONNXEmbeddingProvider",
    "PgHybridRetriever",
    "QueryCacheStats",
    "QueryEmbeddingCache",
    "RerankClient",
    "RetrievalConfig",
    "RetrievalPort",
]
