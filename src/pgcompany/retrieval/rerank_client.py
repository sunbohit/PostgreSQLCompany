"""Shared micro-batch Embedding/Rerank clients and two-tier query vector cache (TC-19).

Implements:
1. ``DeterministicHashEmbeddingProvider``: zero-dependency, offline-deterministic 384-d L2
   normalized ``EmbeddingProvider`` aligned with PostgreSQL ``HALFVEC(384)``.
2. ``LocalONNXEmbeddingProvider``: optional local ONNX backend hook (only imports ``onnxruntime``
   / ``tokenizers`` lazily when explicitly instantiated, keeping ``pgcompany[core]`` lean).
3. ``QueryEmbeddingCache``: L1 thread-safe in-process LRU -> L2 PostgreSQL ``UNLOGGED``
   ``query_embedding_cache`` -> micro-batch ``EmbeddingProvider`` with explicit layer telemetry.
4. ``LexicalCrossRerankProvider``, ``DisabledRerankProvider``, and ``RerankClient``: deterministic
   ``(score DESC, index ASC)`` reranking with zero-overhead disable toggle.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.retrieval import (
    EMBEDDING_DIMENSIONS,
    EmbeddingDimensionError,
    EmbeddingProvider,
    QueryCacheLayer,
    RerankProvider,
    RerankScore,
    format_halfvec_literal,
    parse_halfvec_literal,
    validate_embedding_vector,
)
from pgcompany.retrieval._query_compiler import parse_search_query, tokenize_text


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _l2_normalize(raw: list[float]) -> tuple[float, ...]:
    norm_sq = sum(v * v for v in raw)
    if norm_sq <= 0.0:
        return tuple(raw)
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return tuple(v * inv_norm for v in raw)


class DeterministicHashEmbeddingProvider:
    """Zero-dependency, cross-platform deterministic 384-d feature-hashing ``EmbeddingProvider``.

    Projects word unigrams, word bigrams (for adjacent code/phrase affinity), and character
    3-grams via SHA-256 signed projections into ``HALFVEC(384)`` and L2-normalizes the output.
    """

    def __init__(
        self,
        *,
        model_id: str = "pgcompany-hash-v1-384",
        dimensions: int = EMBEDDING_DIMENSIONS,
    ) -> None:
        if dimensions != EMBEDDING_DIMENSIONS:
            raise EmbeddingDimensionError(
                f"PostgreSQL search_chunks requires HALFVEC({EMBEDDING_DIMENSIONS}), "
                f"got dimensions={dimensions}"
            )
        self._model_id = model_id
        self._dimensions = dimensions

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _embed_one(self, text: str) -> tuple[float, ...]:
        vec = [0.0] * self._dimensions
        tokens = tokenize_text(text)
        if not tokens:
            vec[0] = 1.0
            return tuple(vec)

        def _project(feature: str, weight: float) -> None:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            # Two independent signed hashes per feature to reduce collision variance
            idx1 = int.from_bytes(digest[0:4], "big") % self._dimensions
            sign1 = 1.0 if (digest[4] & 1) == 0 else -1.0
            idx2 = int.from_bytes(digest[5:9], "big") % self._dimensions
            sign2 = 1.0 if (digest[9] & 1) == 0 else -1.0
            vec[idx1] += sign1 * weight
            vec[idx2] += sign2 * (weight * 0.5)

        for idx, tok in enumerate(tokens):
            _project(f"w:{tok}", 2.0)
            if idx + 1 < len(tokens):
                _project(f"b:{tok}_{tokens[idx + 1]}", 1.5)
            if len(tok) >= 3:
                for pos in range(len(tok) - 2):
                    _project(f"g:{tok[pos : pos + 3]}", 0.35)
        return _l2_normalize(vec)

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        company_id: UUID | None = None,
    ) -> tuple[tuple[float, ...], ...]:
        del company_id
        return tuple(self._embed_one(t) for t in texts)


class LocalONNXEmbeddingProvider:
    """Optional offline ONNX Runtime micro-batch embedding adapter (lazy dependency import).

    Allows plugging a local 384-d Sentence-Transformer ONNX model (e.g. ``bge-small`` /
    ``all-MiniLM-L6-v2``) without pulling ``onnxruntime`` into ``pgcompany[core]``.
    """

    def __init__(
        self,
        *,
        model_path: str,
        tokenizer_path: str,
        model_id: str,
        dimensions: int = EMBEDDING_DIMENSIONS,
        max_length: int = 256,
    ) -> None:
        if dimensions != EMBEDDING_DIMENSIONS:
            raise EmbeddingDimensionError(
                f"LocalONNXEmbeddingProvider requires dimensions={EMBEDDING_DIMENSIONS}, "
                f"got {dimensions}"
            )
        try:
            ort = importlib.import_module("onnxruntime")
            tok_mod = importlib.import_module("tokenizers")
        except ImportError as exc:
            raise RuntimeError(
                "LocalONNXEmbeddingProvider requires optional packages 'onnxruntime' and "
                "'tokenizers' to be installed."
            ) from exc

        self._model_id = model_id
        self._dimensions = dimensions
        self._max_length = max_length
        self._tokenizer: Any = tok_mod.Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding(length=None)
        self._session: Any = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_batch(
        self,
        texts: Sequence[str],
        *,
        company_id: UUID | None = None,
    ) -> tuple[tuple[float, ...], ...]:
        del company_id
        if not texts:
            return ()
        encodings = self._tokenizer.encode_batch(list(texts))
        input_ids = [enc.ids for enc in encodings]
        attention_mask = [enc.attention_mask for enc in encodings]
        feeds: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        input_names = {inp.name for inp in self._session.get_inputs()}
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = [enc.type_ids for enc in encodings]
        outputs = self._session.run(None, feeds)
        token_embeddings = outputs[0]
        results: list[tuple[float, ...]] = []
        for row_idx, mask in enumerate(attention_mask):
            pooled = [0.0] * self._dimensions
            valid = 0.0
            for tok_idx, active in enumerate(mask):
                if active:
                    vec = token_embeddings[row_idx][tok_idx]
                    for dim_idx in range(self._dimensions):
                        pooled[dim_idx] += float(vec[dim_idx])
                    valid += 1.0
            if valid > 0.0:
                pooled = [v / valid for v in pooled]
            results.append(validate_embedding_vector(_l2_normalize(pooled)))
        return tuple(results)


@dataclass(frozen=True)
class QueryCacheStats:
    """Read-only counters for verifying L1 LRU and L2 PostgreSQL cache hit behavior."""

    lru_hits: int
    pg_hits: int
    provider_calls: int


class QueryEmbeddingCache:
    """Two-tier query vector cache: L1 thread-safe in-process LRU -> L2 PG UNLOGGED table."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        *,
        lru_maxsize: int = 1_024,
    ) -> None:
        if provider.dimensions != EMBEDDING_DIMENSIONS:
            raise EmbeddingDimensionError(
                f"EmbeddingProvider {provider.model_id!r} reported dimensions="
                f"{provider.dimensions}, expected {EMBEDDING_DIMENSIONS}"
            )
        if type(lru_maxsize) is not int or lru_maxsize < 0:
            raise ValueError(f"lru_maxsize must be >= 0, got {lru_maxsize!r}")
        self._provider = provider
        self._lru_maxsize = lru_maxsize
        self._lock = threading.Lock()
        self._lru: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._lru_hits = 0
        self._pg_hits = 0
        self._provider_calls = 0

    @property
    def provider(self) -> EmbeddingProvider:
        return self._provider

    @property
    def stats(self) -> QueryCacheStats:
        with self._lock:
            return QueryCacheStats(
                lru_hits=self._lru_hits,
                pg_hits=self._pg_hits,
                provider_calls=self._provider_calls,
            )

    def clear_local_lru(self) -> None:
        """Clear ONLY L1 process LRU (useful for testing L2 PG ``query_embedding_cache``)."""
        with self._lock:
            self._lru.clear()

    def _lru_get(self, key: tuple[str, str]) -> str | None:
        if self._lru_maxsize <= 0:
            return None
        with self._lock:
            val = self._lru.get(key)
            if val is not None:
                self._lru.move_to_end(key)
                self._lru_hits += 1
            return val

    def _lru_put(self, key: tuple[str, str], literal: str) -> None:
        if self._lru_maxsize <= 0:
            return
        with self._lock:
            self._lru[key] = literal
            self._lru.move_to_end(key)
            while len(self._lru) > self._lru_maxsize:
                self._lru.popitem(last=False)

    def get_from_lru(self, normalized_query: str) -> str | None:
        """Tier 1: O(1) thread-safe in-process LRU lookup (0 DB RTT)."""
        key = (self._provider.model_id, _sha256_hex(normalized_query))
        return self._lru_get(key)

    def lookup_pg_cache_on_cursor(
        self,
        cur: psycopg.Cursor[Any],
        normalized_query: str,
    ) -> str | None:
        """Tier 2: single-RTT read-only lookup inside an existing cursor/transaction."""
        model_id = self._provider.model_id
        q_sha = _sha256_hex(normalized_query)
        cur.execute(
            """
            SELECT embedding::text
              FROM query_embedding_cache
             WHERE model_id = %s AND query_sha256 = %s
            """,
            (model_id, q_sha),
        )
        row = cur.fetchone()
        if row is None or not row[0]:
            return None
        lit = str(row[0]).strip()
        if not (lit.startswith("[") and lit.endswith("]")):
            lit = format_halfvec_literal(parse_halfvec_literal(lit))
        with self._lock:
            self._pg_hits += 1
        self._lru_put((model_id, q_sha), lit)
        return lit

    def compute_and_store(
        self,
        conn: psycopg.Connection[Any],
        normalized_query: str,
        *,
        company_id: UUID | None = None,
        allow_pg_write: bool = True,
    ) -> str:
        """Tier 3: invoke ``EmbeddingProvider`` outside retrieval txn and persist to PG cache."""
        model_id = self._provider.model_id
        q_sha = _sha256_hex(normalized_query)
        vectors = self._provider.embed_batch([normalized_query], company_id=company_id)
        if len(vectors) != 1:
            raise EmbeddingDimensionError(
                f"EmbeddingProvider returned {len(vectors)} vectors for 1 query"
            )
        lit = format_halfvec_literal(validate_embedding_vector(vectors[0]))
        with self._lock:
            self._provider_calls += 1
        self._lru_put((model_id, q_sha), lit)

        can_write_pg = allow_pg_write
        if can_write_pg and conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS:
            with conn.cursor() as cur:
                cur.execute("SHOW transaction_read_only")
                ro_row = cur.fetchone()
                if ro_row is not None and str(ro_row[0]).lower() == "on":
                    can_write_pg = False

        if can_write_pg:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO query_embedding_cache (
                        model_id, query_sha256, embedding, last_hit_at
                    ) VALUES (%s, %s, %s::halfvec, now())
                    ON CONFLICT (model_id, query_sha256)
                    DO UPDATE SET embedding = EXCLUDED.embedding,
                                  last_hit_at = now()
                    """,
                    (model_id, q_sha, lit),
                )
        return lit

    def get_or_compute_literal(
        self,
        conn: psycopg.Connection[Any],
        normalized_query: str,
        *,
        company_id: UUID | None = None,
        allow_pg_write: bool = True,
    ) -> tuple[str, QueryCacheLayer]:
        """Resolve a query's ``HALFVEC(384)`` literal via L1 LRU -> L2 PG -> provider."""
        cached_lit = self.get_from_lru(normalized_query)
        if cached_lit is not None:
            return cached_lit, "lru"

        in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
        if in_outer_tx:
            with conn.cursor() as cur:
                pg_lit = self.lookup_pg_cache_on_cursor(cur, normalized_query)
        else:
            with conn.transaction(), conn.cursor() as cur:
                pg_lit = self.lookup_pg_cache_on_cursor(cur, normalized_query)
        if pg_lit is not None:
            return pg_lit, "pg_cache"

        lit = self.compute_and_store(
            conn,
            normalized_query,
            company_id=company_id,
            allow_pg_write=allow_pg_write,
        )
        return lit, "computed"


class DisabledRerankProvider:
    """Explicit no-op reranker that preserves incoming candidate ordering."""

    @property
    def model_id(self) -> str:
        return "disabled"

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        company_id: UUID | None = None,
    ) -> tuple[RerankScore, ...]:
        del query, company_id
        limit = max(0, min(top_k, len(documents)))
        return tuple(RerankScore(index=i, score=float(limit - i)) for i in range(limit))


class LexicalCrossRerankProvider:
    """Deterministic offline Cross-Encoder substitute scoring exact phrase + term coverage.

    Zero external dependencies; guarantees strict ``(score DESC, index ASC)`` tie-breaking and
    rewards exact code/phrase proximity and multi-term query coverage.
    """

    def __init__(self, *, model_id: str = "pgcompany-lexical-cross-v1") -> None:
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        company_id: UUID | None = None,
    ) -> tuple[RerankScore, ...]:
        del company_id
        if not documents or top_k <= 0:
            return ()
        parsed = parse_search_query(query)
        q_tokens = set(parsed.all_highlight_tokens)
        q_len = max(1, len(q_tokens))

        scored: list[RerankScore] = []
        for idx, doc in enumerate(documents):
            doc_lower = doc.lower()
            doc_toks = set(tokenize_text(doc))
            coverage = len(q_tokens & doc_toks) / q_len
            phrase_hits = sum(1 for p in parsed.exact_phrases if p.lower() in doc_lower)
            phrase_bonus = (
                (phrase_hits / len(parsed.exact_phrases)) if parsed.exact_phrases else 0.0
            )
            full_query_bonus = 0.25 if parsed.normalized_query in doc_lower else 0.0
            score = 0.6 * coverage + 0.4 * phrase_bonus + full_query_bonus
            scored.append(RerankScore(index=idx, score=score))

        scored.sort(key=lambda item: (-item.score, item.index))
        return tuple(scored[:top_k])


class RerankClient:
    """Validated wrapper around any ``RerankProvider`` enforcing bounds and deterministic ties."""

    def __init__(
        self,
        provider: RerankProvider | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self._provider = provider
        self._enabled = enabled and provider is not None

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def model_id(self) -> str:
        return self._provider.model_id if self._provider is not None else "disabled"

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int,
        company_id: UUID | None = None,
    ) -> tuple[RerankScore, ...]:
        if not self._enabled or self._provider is None or not documents or top_k <= 0:
            return ()
        raw = self._provider.rerank(query, documents, top_k=top_k, company_id=company_id)
        seen: set[int] = set()
        validated: list[RerankScore] = []
        for item in raw:
            if item.index >= len(documents):
                raise ValueError(
                    f"RerankProvider {self.model_id!r} returned out-of-range index "
                    f"{item.index} for {len(documents)} documents"
                )
            if item.index in seen:
                continue
            seen.add(item.index)
            validated.append(item)
        validated.sort(key=lambda item: (-item.score, item.index))
        return tuple(validated[:top_k])
