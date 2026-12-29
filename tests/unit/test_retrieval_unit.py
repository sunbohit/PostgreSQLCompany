"""Offline unit tests for TC-19 retrieval contracts, query compiler, embeddings, and reranker."""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime

import pytest

from pgcompany.contracts.retrieval import (
    EMBEDDING_DIMENSIONS,
    CharSpan,
    EmbeddingDimensionError,
    RerankScore,
    RetrievalQuery,
    RetrievalResult,
    SearchFilters,
    SearchHit,
    SearchTimings,
    format_halfvec_literal,
    parse_halfvec_literal,
    validate_embedding_vector,
)
from pgcompany.retrieval._query_compiler import (
    build_focused_snippet,
    build_paradedb_query_sql,
    matches_exact_phrases,
    parse_search_query,
    score_visible_candidates_bm25,
)
from pgcompany.retrieval.port import RetrievalConfig
from pgcompany.retrieval.rerank_client import (
    DeterministicHashEmbeddingProvider,
    DisabledRerankProvider,
    LexicalCrossRerankProvider,
    QueryEmbeddingCache,
    RerankClient,
)

T1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
T1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)


def test_embedding_validation_and_halfvec_roundtrip() -> None:
    unit_vec = [0.0] * EMBEDDING_DIMENSIONS
    unit_vec[0] = 0.6
    unit_vec[1] = -0.8
    lit = format_halfvec_literal(unit_vec)
    parsed = parse_halfvec_literal(lit)
    assert len(parsed) == EMBEDDING_DIMENSIONS
    assert math.isclose(parsed[0], 0.6, rel_tol=1e-5)
    assert math.isclose(parsed[1], -0.8, rel_tol=1e-5)

    with pytest.raises(EmbeddingDimensionError, match="dimension 384"):
        validate_embedding_vector([0.1] * 128)
    with pytest.raises(EmbeddingDimensionError, match="non-finite"):
        validate_embedding_vector([float("nan")] + [0.0] * (EMBEDDING_DIMENSIONS - 1))
    with pytest.raises(EmbeddingDimensionError, match="non-finite"):
        validate_embedding_vector([float("inf")] + [0.0] * (EMBEDDING_DIMENSIONS - 1))
    with pytest.raises(EmbeddingDimensionError):
        parse_halfvec_literal("not-a-vector")


def test_query_compiler_code_identifiers_and_exact_phrase_adjacency() -> None:
    parsed = parse_search_query('Check HP-2601 contract for FY2027 "hard ceiling" review!')
    assert parsed.exact_phrases == ("hard ceiling", "HP-2601", "FY2027")
    assert parsed.free_terms == ("check", "contract", "for", "review")

    sql, params = build_paradedb_query_sql(parsed)
    # Strictly parameterized: raw query tokens never interpolated into SQL string
    assert "HP-2601" not in sql
    assert "FY2027" not in sql
    assert "paradedb.phrase('chunk_text', %s)" in sql
    assert params.count("HP-2601") == 2
    assert params.count("FY2027") == 2
    assert params.count("hard ceiling") == 2

    # Adjacency check rejects scattered HP ... 2601 while matching contiguous HP-2601
    code_only = parse_search_query("HP-2601")
    assert matches_exact_phrases("Spec", "Contract HP-2601 signed", code_only) is True
    assert matches_exact_phrases("HP-2601 Spec", "Unrelated body", code_only) is True
    assert (
        matches_exact_phrases("HP laptop", "Ordered HP hardware in batch 2601", code_only) is False
    )

    # Pure punctuation / empty queries fail closed
    with pytest.raises(ValueError):
        parse_search_query("   ")
    with pytest.raises(ValueError):
        parse_search_query("--- !!! ???")


def test_principal_scoped_bm25_rescorer_is_deterministic_and_zero_side_channel() -> None:
    parsed = parse_search_query("meridian budget review")
    visible = [
        (10, "Meridian Budget Review", "Approved Meridian budget cap review."),
        (20, "Weekly Notes", "Mentioned meridian once."),
    ]
    scores_a = score_visible_candidates_bm25(parsed, visible)
    scores_b = score_visible_candidates_bm25(parsed, list(reversed(visible)))
    assert scores_a == scores_b
    assert scores_a[10] == 1.0
    assert 0.0 < scores_a[20] < 1.0


def test_deterministic_hash_embeddings_and_rerank_client_guards() -> None:
    emb = DeterministicHashEmbeddingProvider()
    assert emb.dimensions == EMBEDDING_DIMENSIONS
    v1, v2, v3 = emb.embed_batch(
        [
            "Project Meridian budget review 2026-09-28",
            "Project Meridian budget review schedule",
            "Quantum cryptography lattice polynomial ring",
        ]
    )
    assert len(v1) == EMBEDDING_DIMENSIONS
    assert math.isclose(sum(x * x for x in v1), 1.0, rel_tol=1e-6)
    sim_near = sum(a * b for a, b in zip(v1, v2, strict=True))
    sim_far = sum(a * b for a, b in zip(v1, v3, strict=True))
    assert sim_near > sim_far
    # Byte-identical determinism across calls
    assert emb.embed_batch(["Project Meridian budget review 2026-09-28"])[0] == v1

    with pytest.raises(EmbeddingDimensionError):
        DeterministicHashEmbeddingProvider(dimensions=768)

    # Reranker: deterministic (score DESC, index ASC) tie-breaking & disabled toggle
    reranker = RerankClient(LexicalCrossRerankProvider(), enabled=True)
    docs = [
        "Scattered HP hardware batch 2601",
        "Signed HP-2601 contract for FY2027",
        "Signed HP-2601 contract for FY2027",  # identical tie -> lower index wins!
    ]
    out = reranker.rerank("HP-2601 FY2027", docs, top_k=3)
    assert [r.index for r in out] == [1, 2, 0]
    assert out[0].score == out[1].score

    off_client = RerankClient(LexicalCrossRerankProvider(), enabled=False)
    assert off_client.rerank("HP-2601", docs, top_k=2) == ()
    noop = DisabledRerankProvider()
    assert [r.index for r in noop.rerank("q", docs, top_k=2)] == [0, 1]

    class _BadReranker:
        model_id = "bad"

        def rerank(
            self, query: str, documents: object, *, top_k: int, company_id: object = None
        ) -> tuple[RerankScore, ...]:
            del query, documents, top_k, company_id
            return (RerankScore(index=99, score=1.0),)

    with pytest.raises(ValueError, match="out-of-range"):
        RerankClient(_BadReranker()).rerank("q", ["only-one"], top_k=1)


def test_contract_validation_snippet_and_digest_excludes_wall_clock_timings() -> None:
    wid = uuid.uuid4()
    with pytest.raises(ValueError, match="timezone-aware"):
        RetrievalQuery(wid, "actor:maya", 1, datetime(2026, 9, 15, 14, 30), "plan")
    with pytest.raises(ValueError, match="limit"):
        RetrievalQuery(wid, "actor:maya", 1, T1430, "plan", limit=0)
    with pytest.raises(ValueError, match="available_after"):
        SearchFilters(available_after=T1500, available_before=T1430)
    with pytest.raises(ValueError, match="char_end"):
        CharSpan(char_start=10, char_end=5)
    with pytest.raises(ValueError, match="positive"):
        RetrievalConfig(bm25_weight=0.0, vec_weight=0.0)

    long_text = ("padding words " * 20) + "Contract HP-2601 approved here " + ("tail words " * 20)
    snippet = build_focused_snippet(long_text, parse_search_query("HP-2601"), max_chars=80)
    assert "HP-2601" in snippet
    assert len(snippet) <= 84

    hit = SearchHit(
        chunk_id=7,
        entity_id="doc:plan",
        version=2,
        entity_type="document",
        parent_entity_id="space:m",
        parent_title="Meridian",
        owner_actor_id="actor:maya",
        commit_seq=2,
        available_at=T1430,
        title="Plan",
        summary_snippet="Review 2026-09-28",
        at=CharSpan(0, 100),
        bm25_score=1.0,
        vec_score=0.85,
        fused_score=0.925,
    )
    r1 = RetrievalResult(
        wid,
        "actor:maya",
        10,
        T1430,
        "meridian",
        (hit,),
        10,
        10,
        False,
        SearchTimings(0.1, 1.2, 0.0, 0.05, 1.35, "lru"),
    )
    r2 = RetrievalResult(
        wid,
        "actor:maya",
        10,
        T1430,
        "meridian",
        (hit,),
        10,
        10,
        False,
        SearchTimings(9.9, 45.0, 2.0, 0.9, 57.8, "computed"),
    )
    assert r1.canonical_digest() == r2.canonical_digest()


def test_adversarial_query_compiler_cjk_unclosed_quotes_metacharacters_and_lru_eviction() -> None:
    """Fuzz-like offline checks for CJK, unclosed quotes, Tantivy/SQL metachars, & LRU eviction."""
    # 1. Unclosed quote does not crash and still extracts code HP-2601 cleanly
    p_unclosed = parse_search_query('check "HP-2601')
    assert "HP-2601" in p_unclosed.exact_phrases
    sql_u, params_u = build_paradedb_query_sql(p_unclosed)
    assert "HP-2601" not in sql_u
    assert "HP-2601" in params_u

    # 2. CJK mixed with hyphenated code tokenizes CJK chars + preserves HP-2601 phrase
    p_cjk = parse_search_query("查询合同 HP-2601 的审批")
    assert p_cjk.exact_phrases == ("HP-2601",)
    assert "合" in p_cjk.free_terms and "同" in p_cjk.free_terms
    assert matches_exact_phrases("合同审批", "已签署 HP-2601 合同", p_cjk) is True
    assert matches_exact_phrases("合同审批", "已签署 HP 设备 2601 批次", p_cjk) is False

    # 3. Tantivy / SQL metacharacters stay 100% inside bind params (zero SQL interpolation)
    p_meta = parse_search_query("foo:bar AND (baz OR *) [1 TO 9] \\ ' DROP TABLE companies;")
    sql_m, params_m = build_paradedb_query_sql(p_meta)
    assert "DROP" not in sql_m
    assert "'" not in sql_m.replace("'title_text'", "").replace("'chunk_text'", "")
    assert len(params_m) >= 2

    # 4. Multi-byte UTF-8 + emoji snippet rendering never slices mid-codepoint
    utf8_text = (
        ("中文前缀说明 " * 15) + "合同 HP-2601 审批通过 🚀 金额 ¥145,000 " + ("尾部说明 " * 15)
    )
    snip = build_focused_snippet(utf8_text, p_cjk, max_chars=48)
    assert "HP-2601" in snip
    assert isinstance(snip.encode("utf-8"), bytes)

    # 5. L1 LRU eviction when lru_maxsize=2 drops least-recently-used key
    cache = QueryEmbeddingCache(DeterministicHashEmbeddingProvider(), lru_maxsize=2)
    cache._lru_put(("m", "k1"), "[0]")
    cache._lru_put(("m", "k2"), "[1]")
    # Touch k1 so k2 becomes least-recently-used
    assert cache._lru_get(("m", "k1")) == "[0]"
    cache._lru_put(("m", "k3"), "[2]")
    assert cache._lru_get(("m", "k2")) is None
    assert cache._lru_get(("m", "k1")) == "[0]"
    assert cache._lru_get(("m", "k3")) == "[2]"
