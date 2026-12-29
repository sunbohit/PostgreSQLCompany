"""Deterministic BM25 query compiler, phrase matcher, and principal-scoped rescorer (TC-19).

Pure-Python module with ZERO database dependencies:
1. Parses raw queries into exact quoted phrases, hyphenated/alphanumeric code identifiers
   (e.g. ``HP-2601``, ``FY2027``, ``CVE-2026-99``, ``v2.1.0``), and free natural-language terms.
2. Compiles strictly parameterized ParadeDB ``pg_search`` SQL expressions (``paradedb.boolean`` /
   ``paradedb.phrase`` / ``paradedb.match``) with zero raw query-string interpolation.
3. Rescores already-authorized visible candidates using a self-contained principal-scoped
   Okapi BM25 formula so modifying or inserting private documents NEVER alters an unrelated
   principal's BM25 scores, normalized ratios, or ranking via global partition IDF/avgdl drift.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_RAW_WORD_RE = re.compile(r"\S+")
# Matches code-like tokens: hyphen/slash/dot/underscore separated alnum (HP-2601, CVE-2026-99,
# v2.1.0, 2026-09-28, PR_42) OR mixed letter+digit identifiers (FY2027, Q3, B2B).
_CODE_TOKEN_RE = re.compile(
    r"^(?:"
    r"[A-Za-z0-9]+(?:[-_/.][A-Za-z0-9]+)+"
    r"|[A-Za-z]+[0-9]+[A-Za-z0-9]*"
    r"|[0-9]+[A-Za-z]+[A-Za-z0-9]*"
    r")$"
)
# Tokenization aligned with Tantivy's default tokenizer (ASCII alnum runs + CJK characters).
_TOKEN_RE = re.compile(r"[0-9A-Za-z]+|[\u4e00-\u9fff]")
_EDGE_PUNCT = ".,;:!?()[]{}<>'\"`~"

_BM25_K1: float = 1.2
_BM25_B: float = 0.75
_TITLE_FIELD_BOOST: float = 2.0


@dataclass(frozen=True)
class ParsedSearchQuery:
    """Normalized lexical decomposition of a user search query."""

    raw_query: str
    normalized_query: str
    exact_phrases: tuple[str, ...]
    exact_phrase_token_seqs: tuple[tuple[str, ...], ...]
    free_terms: tuple[str, ...]

    @property
    def all_highlight_tokens(self) -> tuple[str, ...]:
        seen: list[str] = []
        for seq in self.exact_phrase_token_seqs:
            for tok in seq:
                if tok not in seen:
                    seen.append(tok)
        for tok in self.free_terms:
            if tok not in seen:
                seen.append(tok)
        return tuple(seen)


def tokenize_text(text: str) -> tuple[str, ...]:
    """Tokenize text into lowercase alphanumeric / CJK tokens matching Tantivy default rules."""
    return tuple(m.group(0).lower() for m in _TOKEN_RE.finditer(text))


def _contains_contiguous_subseq(haystack: Sequence[str], needle: Sequence[str]) -> int:
    """Count non-overlapping contiguous occurrences of ``needle`` in ``haystack``."""
    n = len(needle)
    if n == 0 or len(haystack) < n:
        return 0
    if n == 1:
        target = needle[0]
        return sum(1 for tok in haystack if tok == target)
    count = 0
    idx = 0
    limit = len(haystack) - n + 1
    while idx < limit:
        matched = True
        for offset in range(n):
            if haystack[idx + offset] != needle[offset]:
                matched = False
                break
        if matched:
            count += 1
            idx += n
        else:
            idx += 1
    return count


def parse_search_query(query_text: str) -> ParsedSearchQuery:
    """Parse ``query_text`` into exact phrase/code constraints and free natural-language terms."""
    cleaned = " ".join(query_text.split())
    if not cleaned:
        raise ValueError("query_text must be non-empty")

    exact_phrases: list[str] = []
    exact_seqs: list[tuple[str, ...]] = []
    seen_seqs: set[tuple[str, ...]] = set()

    def _add_exact(phrase: str) -> None:
        seq = tokenize_text(phrase)
        if seq and seq not in seen_seqs:
            seen_seqs.add(seq)
            exact_phrases.append(phrase.strip())
            exact_seqs.append(seq)

    # 1. Extract explicit double-quoted phrases first
    for m in _QUOTED_PHRASE_RE.finditer(cleaned):
        _add_exact(m.group(1))
    remainder = _QUOTED_PHRASE_RE.sub(" ", cleaned)

    # 2. Classify remaining whitespace-delimited words into code identifiers vs free terms
    free_terms: list[str] = []
    seen_free: set[str] = set()
    for raw_word in _RAW_WORD_RE.findall(remainder):
        stripped = raw_word.strip(_EDGE_PUNCT)
        if not stripped:
            continue
        if _CODE_TOKEN_RE.match(stripped):
            _add_exact(stripped)
        else:
            for tok in tokenize_text(stripped):
                if tok not in seen_free:
                    seen_free.add(tok)
                    free_terms.append(tok)

    if not exact_phrases and not free_terms:
        raise ValueError(f"query_text contains no searchable alphanumeric terms: {query_text!r}")

    return ParsedSearchQuery(
        raw_query=query_text,
        normalized_query=cleaned.lower(),
        exact_phrases=tuple(exact_phrases),
        exact_phrase_token_seqs=tuple(exact_seqs),
        free_terms=tuple(free_terms),
    )


def build_paradedb_query_sql(parsed: ParsedSearchQuery) -> tuple[str, tuple[object, ...]]:
    """Build a strictly parameterized ParadeDB ``SearchQueryInput`` SQL expression.

    - Every ``exact_phrase`` (quoted phrase or code like ``HP-2601`` / ``FY2027``) becomes a
      ``must`` clause requiring contiguous token adjacency in ``title_text`` OR ``chunk_text``.
    - ``free_terms`` become ``should`` match clauses across ``title_text`` and ``chunk_text``
      (or a ``must`` clause when no ``exact_phrases`` are present).
    """
    must_clauses: list[str] = []
    should_clauses: list[str] = []
    params: list[object] = []

    for phrase in parsed.exact_phrases:
        must_clauses.append(
            "paradedb.boolean(should => ARRAY["
            "paradedb.phrase('title_text', %s), "
            "paradedb.phrase('chunk_text', %s)"
            "])"
        )
        params.extend((phrase, phrase))

    if parsed.free_terms:
        free_text = " ".join(parsed.free_terms)
        free_clause = (
            "paradedb.boolean(should => ARRAY["
            "paradedb.match('title_text', %s), "
            "paradedb.match('chunk_text', %s)"
            "])"
        )
        params.extend((free_text, free_text))
        if must_clauses:
            should_clauses.append(free_clause)
        else:
            must_clauses.append(free_clause)

    parts: list[str] = []
    if must_clauses:
        parts.append(f"must => ARRAY[{', '.join(must_clauses)}]")
    if should_clauses:
        parts.append(f"should => ARRAY[{', '.join(should_clauses)}]")
    return f"paradedb.boolean({', '.join(parts)})", tuple(params)


def matches_exact_phrases(
    title_text: str,
    chunk_text: str,
    parsed: ParsedSearchQuery,
) -> bool:
    """Verify every required exact phrase/code occurs contiguously in title or chunk text."""
    if not parsed.exact_phrase_token_seqs:
        return True
    title_toks = tokenize_text(title_text)
    chunk_toks = tokenize_text(chunk_text)
    for seq in parsed.exact_phrase_token_seqs:
        if (
            _contains_contiguous_subseq(title_toks, seq) == 0
            and _contains_contiguous_subseq(chunk_toks, seq) == 0
        ):
            return False
    return True


def score_visible_candidates_bm25(
    parsed: ParsedSearchQuery,
    candidates: Sequence[tuple[int, str, str]],
) -> dict[int, float]:
    """Compute zero-side-channel normalized BM25 scores strictly within visible ``candidates``.

    ``candidates`` is a sequence of ``(chunk_id, title_text, chunk_text)`` already authorized for
    the querying principal at ``(snapshot_seq, as_of)``. Because IDF and ``avgdl`` are derived
    solely from this authorized candidate set, mutations to any private/unauthorized document
    produce ZERO floating-point drift in the returned scores.
    """
    if not candidates:
        return {}

    query_units: list[tuple[str, ...]] = list(parsed.exact_phrase_token_seqs)
    seen_units: set[tuple[str, ...]] = set(query_units)
    for term in parsed.free_terms:
        free_unit: tuple[str, ...] = (term,)
        if free_unit not in seen_units:
            seen_units.add(free_unit)
            query_units.append(free_unit)

    if not query_units:
        return {cid: 0.0 for cid, _, _ in candidates}

    doc_title_toks: list[tuple[str, ...]] = []
    doc_body_toks: list[tuple[str, ...]] = []
    doc_lengths: list[float] = []
    doc_tfs: list[dict[tuple[str, ...], float]] = []
    df_counts: Counter[tuple[str, ...]] = Counter()

    for _cid, title_text, chunk_text in candidates:
        t_toks = tokenize_text(title_text)
        b_toks = tokenize_text(chunk_text)
        doc_title_toks.append(t_toks)
        doc_body_toks.append(b_toks)
        doc_lengths.append(float(max(1, len(t_toks) + len(b_toks))))

        tf_map: dict[tuple[str, ...], float] = {}
        for unit in query_units:
            t_hits = _contains_contiguous_subseq(t_toks, unit)
            b_hits = _contains_contiguous_subseq(b_toks, unit)
            weighted_tf = _TITLE_FIELD_BOOST * t_hits + float(b_hits)
            if weighted_tf > 0.0:
                tf_map[unit] = weighted_tf
                df_counts[unit] += 1
        doc_tfs.append(tf_map)

    n_docs = len(candidates)
    avgdl = sum(doc_lengths) / n_docs
    raw_scores: dict[int, float] = {}
    max_raw = 0.0

    for idx, (cid, _title, _body) in enumerate(candidates):
        dl = doc_lengths[idx]
        norm_denom_base = _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (dl / avgdl))
        score = 0.0
        for unit, tf in doc_tfs[idx].items():
            df = df_counts[unit]
            # Standard non-negative Robertson-Sparck Jones IDF with +1 smoothing
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            # Code/phrase units get a mild boost over single free terms
            unit_boost = 1.5 if len(unit) > 1 or unit in parsed.exact_phrase_token_seqs else 1.0
            score += unit_boost * idf * ((tf * (_BM25_K1 + 1.0)) / (tf + norm_denom_base))
        raw_scores[cid] = score
        if score > max_raw:
            max_raw = score

    if max_raw <= 0.0:
        return {cid: 0.0 for cid, _, _ in candidates}
    return {cid: raw / max_raw for cid, raw in raw_scores.items()}


def build_focused_snippet(
    chunk_text: str,
    parsed: ParsedSearchQuery,
    *,
    max_chars: int = 240,
) -> str:
    """Render a compact summary snippet centered around the first matching query phrase/token."""
    collapsed = " ".join(chunk_text.split())
    if len(collapsed) <= max_chars:
        return collapsed

    lowered = collapsed.lower()
    best_pos = -1
    for phrase in parsed.exact_phrases:
        pos = lowered.find(phrase.lower())
        if pos >= 0:
            best_pos = pos
            break
    if best_pos < 0:
        for tok in parsed.all_highlight_tokens:
            pos = lowered.find(tok)
            if pos >= 0:
                best_pos = pos
                break

    if best_pos <= 0:
        return collapsed[: max_chars - 1].rstrip() + "…"

    half = max_chars // 2
    start = max(0, best_pos - half)
    end = min(len(collapsed), start + max_chars)
    if end - start < max_chars and start > 0:
        start = max(0, end - max_chars)

    snippet = collapsed[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(collapsed):
        snippet = snippet + "…"
    return snippet
