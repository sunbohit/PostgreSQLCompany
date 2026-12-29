"""Pluggable ``RetrievalPort`` Protocol and hybrid retrieval configuration (TC-19).

Keeping ``RetrievalPort`` strictly decoupled allows swapping the in-database PostgreSQL
ParadeDB + ``pgvector`` engine for an external read-replica pool along ``outbox`` without
touching any business, simulation, agent, or evaluation caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import psycopg

from pgcompany.contracts.retrieval import RetrievalQuery, RetrievalResult

HnswIterativeScanMode = Literal["relaxed_order", "strict_order", "off"]


@dataclass(frozen=True)
class RetrievalConfig:
    """Tuning parameters for the PostgreSQL BM25 + ``pgvector`` hybrid retrieval pipeline."""

    bm25_live_limit: int = 60
    vec_live_limit: int = 60
    bm25_historical_limit: int = 200
    vec_historical_limit: int = 60
    historical_exact_vec_max_rows: int = 25_000
    hnsw_iterative_scan: HnswIterativeScanMode = "relaxed_order"
    hnsw_max_scan_tuples: int = 20_000
    bm25_weight: float = 0.5
    vec_weight: float = 0.5
    min_vec_score: float = 1e-6
    rerank_top_n: int = 30
    query_lru_maxsize: int = 1_024
    snippet_max_chars: int = 240

    def __post_init__(self) -> None:
        for name in (
            "bm25_live_limit",
            "vec_live_limit",
            "bm25_historical_limit",
            "vec_historical_limit",
            "hnsw_max_scan_tuples",
            "rerank_top_n",
            "snippet_max_chars",
        ):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"RetrievalConfig.{name} must be a positive int, got {val!r}")
        if (
            type(self.historical_exact_vec_max_rows) is not int
            or self.historical_exact_vec_max_rows < 0
        ):
            raise ValueError(
                "RetrievalConfig.historical_exact_vec_max_rows must be >= 0, "
                f"got {self.historical_exact_vec_max_rows!r}"
            )
        if type(self.query_lru_maxsize) is not int or self.query_lru_maxsize < 0:
            raise ValueError(
                f"RetrievalConfig.query_lru_maxsize must be >= 0, got {self.query_lru_maxsize!r}"
            )
        if self.bm25_weight < 0.0 or self.vec_weight < 0.0:
            raise ValueError("bm25_weight and vec_weight must be non-negative")
        if self.bm25_weight + self.vec_weight <= 0.0:
            raise ValueError("bm25_weight + vec_weight must be strictly positive")


@runtime_checkable
class RetrievalPort(Protocol):
    """Single pluggable port for bitemporal, ACL-filtered hybrid search."""

    def search(
        self,
        conn: psycopg.Connection[Any],
        query: RetrievalQuery,
    ) -> RetrievalResult: ...
