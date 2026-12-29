"""Bitemporal ACL hybrid retrieval, record reader, and EvidenceBundle builder [core]."""

from pgcompany.retrieval.completeness import (
    EntityPredicate,
    ScannedEntityContent,
    certify_bundle_absence,
    certify_group_hierarchy_scope,
    certify_org_reporting_tree_scope,
    certify_project_graph_scope,
    receipt_from_keyword_search,
    regex_predicate,
    substring_predicate,
)
from pgcompany.retrieval.embed_worker import EmbedBatchReport, EmbedWorker
from pgcompany.retrieval.evidence_bundle import build_evidence_bundle
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.port import RetrievalConfig, RetrievalPort
from pgcompany.retrieval.record_reader import (
    DEFAULT_PAGE_CHARS,
    DEFAULT_SHORT_RECORD_THRESHOLD,
    extract_document_outline,
    read_record_page,
    read_record_spans,
    resolve_read_span,
)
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
    "DEFAULT_PAGE_CHARS",
    "DEFAULT_SHORT_RECORD_THRESHOLD",
    "DeterministicHashEmbeddingProvider",
    "DisabledRerankProvider",
    "EmbedBatchReport",
    "EmbedWorker",
    "EntityPredicate",
    "LexicalCrossRerankProvider",
    "LocalONNXEmbeddingProvider",
    "PgHybridRetriever",
    "QueryCacheStats",
    "QueryEmbeddingCache",
    "RerankClient",
    "RetrievalConfig",
    "RetrievalPort",
    "ScannedEntityContent",
    "build_evidence_bundle",
    "certify_bundle_absence",
    "certify_group_hierarchy_scope",
    "certify_org_reporting_tree_scope",
    "certify_project_graph_scope",
    "extract_document_outline",
    "read_record_page",
    "read_record_spans",
    "receipt_from_keyword_search",
    "regex_predicate",
    "resolve_read_span",
    "substring_predicate",
]
