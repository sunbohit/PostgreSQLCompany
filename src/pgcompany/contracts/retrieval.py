"""Pure data contracts and provider Protocols for PostgreSQL hybrid retrieval (TC-19).

Design invariants:
1. ``R1-CONTRACTS-PURE``: depends ONLY on stdlib and sibling ``pgcompany.contracts`` modules.
2. Seamless ``Plan 07`` seam: ``EmbeddingProvider`` and ``RerankProvider`` Protocols match the
   unified multi-provider model layer with strict ``HALFVEC(384)`` dimension validation.
3. Byte-deterministic invariance: ``RetrievalResult.canonical_digest()`` hashes only the
   role-visible semantic result and watermarks (excluding wall-clock ``timings``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable
from uuid import UUID

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.hashing import canonical_sha256

EMBEDDING_DIMENSIONS: int = 384

QueryCacheLayer = Literal["none", "lru", "pg_cache", "computed"]


class RetrievalError(RuntimeError):
    """Base error for hybrid retrieval and embedding pipeline failures."""


class EmbeddingDimensionError(ValueError):
    """Raised when an embedding vector does not match PostgreSQL ``HALFVEC(384)``."""


def validate_embedding_vector(
    vec: Sequence[float],
    *,
    expected_dim: int = EMBEDDING_DIMENSIONS,
) -> tuple[float, ...]:
    """Validate fixed dimensionality and finite float values for ``pgvector`` ``HALFVEC``."""
    if len(vec) != expected_dim:
        raise EmbeddingDimensionError(
            f"Expected embedding vector of dimension {expected_dim}, got {len(vec)}"
        )
    result: list[float] = []
    for idx, raw in enumerate(vec):
        val = float(raw)
        if not math.isfinite(val):
            raise EmbeddingDimensionError(
                f"Embedding vector contains non-finite value at index {idx}: {raw!r}"
            )
        result.append(val)
    return tuple(result)


def format_halfvec_literal(vec: Sequence[float]) -> str:
    """Format a validated 384-d vector as a compact ``pgvector`` ``halfvec`` text literal."""
    checked = validate_embedding_vector(vec)
    return "[" + ",".join(f"{v:.6g}" for v in checked) + "]"


def parse_halfvec_literal(raw: str) -> tuple[float, ...]:
    """Parse a PostgreSQL ``halfvec`` text literal ``'[0.1,-0.2,...]'`` into a float tuple."""
    text = raw.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise EmbeddingDimensionError(f"Invalid halfvec literal format: {raw[:40]!r}")
    inner = text[1:-1].strip()
    if not inner:
        raise EmbeddingDimensionError("Empty halfvec literal")
    values = [float(part) for part in inner.split(",")]
    return validate_embedding_vector(values)


@dataclass(frozen=True)
class RerankScore:
    """Single deterministic Cross-Encoder rerank result for a candidate index."""

    index: int
    score: float

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index < 0:
            raise ValueError(f"RerankScore.index must be a non-negative int, got {self.index!r}")
        if not math.isfinite(self.score):
            raise ValueError(f"RerankScore.score must be finite, got {self.score!r}")


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Pluggable micro-batch embedding provider aligned with PostgreSQL ``HALFVEC(384)``."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        company_id: UUID | None = None,
    ) -> tuple[tuple[float, ...], ...]: ...


@runtime_checkable
class RerankProvider(Protocol):
    """Pluggable Cross-Encoder reranker returning deterministic ``(score DESC, index ASC)``."""

    @property
    def model_id(self) -> str: ...

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        company_id: UUID | None = None,
    ) -> tuple[RerankScore, ...]: ...


@dataclass(frozen=True)
class CharSpan:
    """Exact UTF-8 character offset range inside an entity's ``body_text`` (for TC-20 reader)."""

    char_start: int
    char_end: int

    def __post_init__(self) -> None:
        if type(self.char_start) is not int or self.char_start < 0:
            raise ValueError(f"char_start must be >= 0, got {self.char_start!r}")
        if type(self.char_end) is not int or self.char_end < self.char_start:
            raise ValueError(
                f"char_end ({self.char_end!r}) must be >= char_start ({self.char_start!r})"
            )


@dataclass(frozen=True)
class SearchFilters:
    """Optional structured metadata predicates applied inside the same SQL retrieval query."""

    entity_types: tuple[str, ...] | None = None
    parent_entity_id: str | None = None
    owner_actor_id: str | None = None
    available_after: datetime | None = None
    available_before: datetime | None = None

    def __post_init__(self) -> None:
        if self.entity_types is not None and any(not t.strip() for t in self.entity_types):
            raise ValueError("SearchFilters.entity_types must not contain empty strings")
        if self.available_after is not None and self.available_after.tzinfo is None:
            raise ValueError("SearchFilters.available_after must be timezone-aware")
        if self.available_before is not None and self.available_before.tzinfo is None:
            raise ValueError("SearchFilters.available_before must be timezone-aware")
        if (
            self.available_after is not None
            and self.available_before is not None
            and self.available_after > self.available_before
        ):
            raise ValueError("SearchFilters.available_after cannot be later than available_before")


@dataclass(frozen=True)
class RetrievalQuery:
    """Strict bitemporal, ACL-scoped hybrid search query (reserving optional ``BranchScope``)."""

    company_id: UUID
    principal_id: str
    snapshot_seq: int
    as_of: datetime
    query_text: str
    filters: SearchFilters = field(default_factory=SearchFilters)
    limit: int = 20
    enable_vector: bool = True
    enable_rerank: bool = False
    branch: BranchScope | None = None

    def __post_init__(self) -> None:
        if not self.principal_id.strip():
            raise ValueError("RetrievalQuery.principal_id must be non-empty")
        if type(self.snapshot_seq) is not int or self.snapshot_seq < 0:
            raise ValueError(
                f"RetrievalQuery.snapshot_seq must be a non-negative int, got {self.snapshot_seq!r}"
            )
        if self.as_of.tzinfo is None:
            raise ValueError("RetrievalQuery.as_of must be timezone-aware")
        if not self.query_text.strip():
            raise ValueError("RetrievalQuery.query_text must be non-empty")
        if type(self.limit) is not int or not (1 <= self.limit <= 100):
            raise ValueError(f"RetrievalQuery.limit must be in [1, 100], got {self.limit!r}")


@dataclass(frozen=True)
class SearchHit:
    """Role-visible ranked search hit with exact character pointer and component scores."""

    chunk_id: int
    entity_id: str
    version: int
    entity_type: str
    parent_entity_id: str | None
    parent_title: str
    owner_actor_id: str
    commit_seq: int
    available_at: datetime
    title: str
    summary_snippet: str
    at: CharSpan
    bm25_score: float
    vec_score: float
    fused_score: float
    rerank_score: float | None = None


@dataclass(frozen=True)
class SearchTimings:
    """Per-stage wall-clock latency breakdown (milliseconds) for profiling and benchmarks.

    ``sql_ms`` retains backward-compatible Stage-2 total latency (``db_fetch_ms + python_fuse_ms``),
    while ``db_fetch_ms`` (pure PostgreSQL recall + branch merge) and ``python_fuse_ms`` (Python
    tokenization, principal-scoped BM25 rescoring, fusion, and deduplication) break it apart.
    """

    embed_ms: float
    sql_ms: float
    rerank_ms: float
    render_ms: float
    total_ms: float
    query_cache_layer: QueryCacheLayer
    db_fetch_ms: float = 0.0
    python_fuse_ms: float = 0.0


@dataclass(frozen=True)
class RetrievalResult:
    """Honest, watermark-annotated hybrid search response."""

    company_id: UUID
    principal_id: str
    snapshot_seq: int
    as_of: datetime
    query_text: str
    hits: tuple[SearchHit, ...]
    bm25_seq: int
    embed_seq: int
    truncated: bool
    timings: SearchTimings

    def canonical_payload(self) -> dict[str, object]:
        """Return deterministic semantic payload excluding non-deterministic wall-clock timings."""
        return {
            "company_id": self.company_id,
            "principal_id": self.principal_id,
            "snapshot_seq": self.snapshot_seq,
            "as_of": self.as_of,
            "query_text": self.query_text,
            "hits": self.hits,
            "bm25_seq": self.bm25_seq,
            "embed_seq": self.embed_seq,
            "truncated": self.truncated,
        }

    def canonical_digest(self) -> str:
        """SHA-256 digest over deterministic semantic results, scores, ordering, and watermarks."""
        return canonical_sha256(self.canonical_payload())
