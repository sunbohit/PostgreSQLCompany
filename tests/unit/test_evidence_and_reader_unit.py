"""Offline unit tests for TC-20 evidence contracts, record_reader helpers, and absence guards."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

import pytest

from pgcompany.contracts.evidence import (
    EvidenceBundle,
    EvidenceEdge,
    EvidenceExcerpt,
    EvidenceRecord,
    IncompleteScopeProofError,
    PartialReadProofError,
    ReadCoverage,
    ScannedEntityRef,
    ScopeCompletenessReceipt,
    VersionChainEntry,
    merge_char_spans,
)
from pgcompany.contracts.retrieval import CharSpan, RetrievalResult, SearchTimings
from pgcompany.retrieval.completeness import (
    certify_bundle_absence,
    receipt_from_keyword_search,
    regex_predicate,
    substring_predicate,
)
from pgcompany.retrieval.record_reader import extract_document_outline, resolve_read_span

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
SHA_A = "a" * 64
SHA_B = "b" * 64


def test_read_coverage_merging_scopes_and_bounds_validation() -> None:
    # Overlapping & adjacent spans coalesce into full coverage
    cov = ReadCoverage(
        total_chars=28_000,
        spans=(CharSpan(2000, 15000), CharSpan(0, 2500), CharSpan(15000, 28000)),
    )
    assert cov.spans == (CharSpan(0, 28_000),)
    assert cov.is_full is True
    assert cov.read_scope == "full"
    assert cov.coverage_ratio == 1.0

    # Partial single & multi-segment scopes reported honestly
    part1 = ReadCoverage(total_chars=28_000, spans=(CharSpan(0, 2000),))
    assert part1.is_full is False
    assert part1.read_scope == "partial(0..2000/28000)"

    part2 = part1.union((CharSpan(10_000, 12_000),))
    assert part2.is_full is False
    assert part2.read_scope == "partial(0..2000,10000..12000/28000)"
    assert part2.covered_chars == 4_000

    # Empty document is vacuously full; OOB span rejected fail-closed
    assert ReadCoverage(total_chars=0, spans=()).is_full is True
    assert ReadCoverage(total_chars=0, spans=()).read_scope == "full"
    with pytest.raises(ValueError, match="exceeds total_chars"):
        merge_char_spans((CharSpan(0, 11),), total_chars=10)


def test_record_reader_outline_and_strict_span_boundary_protection() -> None:
    md_doc = (
        "# Executive Summary\nIntro paragraph.\n\n"
        "## Section 2: Pricing\nPrice details.\n\n"
        "第三条 违约责任\n中文条款内容 🚀 金额 ¥145,000。\n"
    )
    outline = extract_document_outline(md_doc)
    assert [s.heading for s in outline] == [
        "Executive Summary",
        "Section 2: Pricing",
        "第三条 违约责任",
    ]
    assert outline[-1].char_end == len(md_doc)

    # Unstructured long doc emits navigable segment fallback outline
    unstructured = "x" * 10_000
    fb_outline = extract_document_outline(unstructured, fallback_window_chars=4_000)
    assert len(fb_outline) == 3
    assert (fb_outline[0].char_start, fb_outline[-1].char_end) == (0, 10_000)

    # Default short vs long resolution
    assert resolve_read_span(md_doc, short_threshold=4_000) == CharSpan(0, len(md_doc))
    assert resolve_read_span(unstructured, short_threshold=4_000, page_chars=2_000) == CharSpan(
        0, 2_000
    )

    # Search-term centered window on multi-byte UTF-8 text
    sp_term = resolve_read_span(md_doc, search_term="¥145,000", page_chars=30)
    assert "¥145,000" in md_doc[sp_term.char_start : sp_term.char_end]

    # Strict boundary errors: reversed, negative, bool, empty, OOB start, OOB end (clamp_end=False)
    with pytest.raises(ValueError):
        resolve_read_span(md_doc, at=(50, 10))
    with pytest.raises(ValueError):
        resolve_read_span(md_doc, at=(-1, 10))
    with pytest.raises(ValueError):
        resolve_read_span(md_doc, at=(False, True))
    with pytest.raises(ValueError):
        resolve_read_span(md_doc, at=(5, 5))
    with pytest.raises(ValueError):
        resolve_read_span(md_doc, at=(len(md_doc), len(md_doc) + 5))
    with pytest.raises(ValueError, match="exceeds total_chars"):
        resolve_read_span(md_doc, at=(10, len(md_doc) + 1), clamp_end=False)
    # Opt-in clamp_end=True clamps trailing page cleanly
    assert resolve_read_span(md_doc, at=(10, len(md_doc) + 50), clamp_end=True) == CharSpan(
        10, len(md_doc)
    )
    with pytest.raises(ValueError, match="at most one"):
        resolve_read_span(md_doc, at=(0, 10), search_term="Intro")


def test_evidence_bundle_freezing_json_roundtrip_and_tamper_rejection() -> None:
    wid = uuid.uuid4()
    rec_a = EvidenceRecord(
        entity_id="doc:a",
        version=2,
        entity_type="document",
        title="Plan A",
        parent_entity_id="space:m",
        parent_title="Meridian",
        commit_seq=5,
        occurred_at=T1200,
        available_at=T1200,
        effective_time=None,
        actor_id="actor:maya",
        content_sha256=SHA_A,
        binary_sha256=None,
        coverage=ReadCoverage(total_chars=11, spans=(CharSpan(0, 11),)),
        excerpts=(EvidenceExcerpt(CharSpan(0, 11), "Hello Corp!"),),
        version_chain=(VersionChainEntry(1, 1, T1200, T1200, "actor:maya", "Plan A", SHA_A),),
        inclusion_reason="seed",
        hop_distance=0,
    )
    rec_b = EvidenceRecord(
        entity_id="doc:b",
        version=1,
        entity_type="document",
        title="Attachment B",
        parent_entity_id=None,
        parent_title="",
        commit_seq=6,
        occurred_at=T1200,
        available_at=T1200,
        effective_time=None,
        actor_id="actor:daniel",
        content_sha256=SHA_B,
        binary_sha256=None,
        coverage=ReadCoverage(total_chars=4, spans=(CharSpan(0, 4),)),
        excerpts=(EvidenceExcerpt(CharSpan(0, 4), "Body"),),
        inclusion_reason="attachment",
        hop_distance=1,
    )
    edge = EvidenceEdge("doc:a", "attaches", "doc:b", 6, T1200)

    # Order-independent canonical bundle_sha256
    b1 = EvidenceBundle(wid, "actor:maya", 10, T1430, "v1", 10, 10, (rec_b, rec_a), (edge,))
    b2 = EvidenceBundle(wid, "actor:maya", 10, T1430, "v1", 10, 10, (rec_a, rec_b), (edge,))
    assert b1.bundle_sha256 == b2.bundle_sha256
    assert b1.verify_integrity() is True
    assert [r.entity_id for r in b1.records] == ["doc:a", "doc:b"]

    # Lossless JSON round-trip (crucial for TC-21 TaskContract & task_cases.bundle_json)
    encoded = json.dumps(b1.to_dict(), sort_keys=True)
    restored = EvidenceBundle.from_dict(json.loads(encoded))
    assert restored == b1
    assert restored.verify_integrity() is True

    # Tampered sha256 or dangling edge endpoint rejected fail-closed
    bad_dict = b1.to_dict()
    bad_dict["policy_version"] = "v2"
    with pytest.raises(ValueError, match="sha256 mismatch"):
        EvidenceBundle.from_dict(bad_dict)

    with pytest.raises(ValueError, match="not present in authorized records"):
        EvidenceBundle(
            wid,
            "actor:maya",
            10,
            T1430,
            "v1",
            10,
            10,
            (rec_a,),
            (EvidenceEdge("doc:a", "attaches", "doc:private_missing", 6, T1200),),
        )

    # Fake full coverage with truncated excerpt rejected fail-closed
    with pytest.raises(ValueError, match="does not match declared coverage.spans"):
        EvidenceRecord(
            entity_id="doc:fake",
            version=1,
            entity_type="document",
            title="Fake",
            parent_entity_id=None,
            parent_title="",
            commit_seq=1,
            occurred_at=T1200,
            available_at=T1200,
            effective_time=None,
            actor_id="actor:maya",
            content_sha256=SHA_A,
            binary_sha256=None,
            coverage=ReadCoverage(total_chars=100, spans=(CharSpan(0, 100),)),
            excerpts=(EvidenceExcerpt(CharSpan(0, 10), "0123456789"),),
        )

    # P1 #4: unordered excerpts, overlapping excerpts, and missing excerpts on partial read refused
    with pytest.raises(ValueError, match="strictly ordered and non-overlapping"):
        EvidenceRecord(
            entity_id="doc:unord",
            version=1,
            entity_type="document",
            title="Unordered",
            parent_entity_id=None,
            parent_title="",
            commit_seq=1,
            occurred_at=T1200,
            available_at=T1200,
            effective_time=None,
            actor_id="actor:maya",
            content_sha256=SHA_A,
            binary_sha256=None,
            coverage=ReadCoverage(total_chars=20, spans=(CharSpan(0, 20),)),
            excerpts=(
                EvidenceExcerpt(CharSpan(10, 20), "CLAUSE end"),
                EvidenceExcerpt(CharSpan(0, 10), "ok BREACH "),
            ),
        )

    with pytest.raises(ValueError, match="strictly ordered and non-overlapping"):
        EvidenceRecord(
            entity_id="doc:overlap",
            version=1,
            entity_type="document",
            title="Overlap",
            parent_entity_id=None,
            parent_title="",
            commit_seq=1,
            occurred_at=T1200,
            available_at=T1200,
            effective_time=None,
            actor_id="actor:maya",
            content_sha256=SHA_A,
            binary_sha256=None,
            coverage=ReadCoverage(total_chars=12, spans=(CharSpan(0, 12),)),
            excerpts=(
                EvidenceExcerpt(CharSpan(0, 8), "abcdefAB"),
                EvidenceExcerpt(CharSpan(6, 12), "ABghij"),
            ),
        )

    with pytest.raises(ValueError, match="does not match declared coverage.spans"):
        EvidenceRecord(
            entity_id="doc:empty_ex",
            version=1,
            entity_type="document",
            title="Missing Excerpt",
            parent_entity_id=None,
            parent_title="",
            commit_seq=1,
            occurred_at=T1200,
            available_at=T1200,
            effective_time=None,
            actor_id="actor:maya",
            content_sha256=SHA_A,
            binary_sha256=None,
            coverage=ReadCoverage(total_chars=100, spans=(CharSpan(0, 50),)),
            excerpts=(),
        )

    # P2 #3: graph_truncated participates in bundle_sha256 and JSON round-trip
    b_trunc = EvidenceBundle(
        wid, "actor:maya", 10, T1430, "v1", 10, 10, (rec_a, rec_b), (edge,), graph_truncated=True
    )
    assert b_trunc.bundle_sha256 != b1.bundle_sha256
    assert EvidenceBundle.from_dict(b_trunc.to_dict()) == b_trunc


def test_partial_read_negative_proof_refused_and_topk_search_never_exhaustive() -> None:
    wid = uuid.uuid4()
    # 28,000-char doc with only first 2,000 chars read -> read_scope='partial(0..2000/28000)'
    partial_rec = EvidenceRecord(
        entity_id="doc:contract_28k",
        version=1,
        entity_type="document",
        title="Master Agreement",
        parent_entity_id=None,
        parent_title="",
        commit_seq=5,
        occurred_at=T1200,
        available_at=T1200,
        effective_time=None,
        actor_id="actor:helena",
        content_sha256=SHA_A,
        binary_sha256=None,
        coverage=ReadCoverage(total_chars=28_000, spans=(CharSpan(0, 2_000),)),
        excerpts=(EvidenceExcerpt(CharSpan(0, 2_000), "A" * 2_000),),
    )
    assert partial_rec.read_scope == "partial(0..2000/28000)"
    bundle_partial = EvidenceBundle(wid, "actor:maya", 5, T1430, "v1", 5, 5, (partial_rec,))

    # Attempting to prove "no breach clause in full doc" MUST raise PartialReadProofError!
    with pytest.raises(PartialReadProofError, match="partial\\(0..2000/28000\\)"):
        certify_bundle_absence(
            bundle_partial,
            entity_ids=("doc:contract_28k",),
            predicate=substring_predicate("breach clause"),
            predicate_description="no breach clause in full contract",
        )

    # Full read + caught-up watermarks -> exhaustive=True & proves_absence=True
    full_rec = EvidenceRecord(
        entity_id="doc:contract_clean",
        version=1,
        entity_type="document",
        title="Clean Agreement",
        parent_entity_id=None,
        parent_title="",
        commit_seq=5,
        occurred_at=T1200,
        available_at=T1200,
        effective_time=None,
        actor_id="actor:helena",
        content_sha256=SHA_B,
        binary_sha256=None,
        coverage=ReadCoverage(total_chars=20, spans=(CharSpan(0, 20),)),
        excerpts=(EvidenceExcerpt(CharSpan(0, 20), "Standard clean terms"),),
    )
    bundle_full = EvidenceBundle(wid, "actor:maya", 5, T1430, "v1", 5, 5, (full_rec,))
    ok_receipt = certify_bundle_absence(
        bundle_full,
        entity_ids=("doc:contract_clean",),
        predicate=regex_predicate(r"breach\s+clause"),
        predicate_description="no breach clause",
        require_exhaustive=True,
    )
    assert ok_receipt.exhaustive is True
    assert ok_receipt.proves_absence is True
    assert ScopeCompletenessReceipt.from_dict(ok_receipt.to_dict()) == ok_receipt

    # Lagging embed watermark honestly prevents exhaustive=True
    bundle_lag = EvidenceBundle(wid, "actor:maya", 5, T1430, "v1", 5, 3, (full_rec,))
    lag_receipt = certify_bundle_absence(
        bundle_lag,
        entity_ids=("doc:contract_clean",),
        predicate=substring_predicate("breach"),
        predicate_description="no breach",
    )
    assert lag_receipt.watermarks_caught_up is False
    assert lag_receipt.exhaustive is False
    assert lag_receipt.proves_absence is False

    # Empty Top-K keyword search MUST NEVER produce exhaustive=True
    empty_search = RetrievalResult(
        wid,
        "actor:maya",
        5,
        T1430,
        "breach clause",
        (),
        5,
        5,
        False,
        SearchTimings(0.1, 1.0, 0.0, 0.01, 1.11, "lru"),
    )
    kw_receipt = receipt_from_keyword_search(
        empty_search, predicate_description="search for breach clause"
    )
    assert kw_receipt.exhaustive is False
    assert kw_receipt.proves_absence is False
    assert "keyword_topk_search_cannot_prove_absence" in kw_receipt.non_exhaustive_reasons
    with pytest.raises(IncompleteScopeProofError):
        receipt_from_keyword_search(
            empty_search, predicate_description="search", require_exhaustive=True
        )

    # Contract-level guard rejects constructing exhaustive=True with invalid flags
    with pytest.raises(ValueError, match="keyword_search"):
        ScopeCompletenessReceipt(
            wid,
            "actor:maya",
            5,
            T1430,
            "v1",
            "keyword_search",
            ("q",),
            (),
            None,
            None,
            None,
            (),
            (ScannedEntityRef("doc:a", 1, SHA_A, "full"),),
            (),
            "desc",
            5,
            5,
            5,
            True,
            False,
            False,
            True,
        )
