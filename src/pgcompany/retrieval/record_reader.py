"""Positioned, paginated record reader with outline extraction and honest ``read_scope`` (TC-20).

Design invariants:
1. Short records (``len(body_text) <= short_threshold``) return full text (``read_scope='full'``).
2. Long records return a deterministic structural ``outline``, ``total_chars``, and either the
   initial page or an exact character-offset slice ``at=CharSpan(char_start, char_end)`` (or
   window centered around ``search_term``), honestly tagged ``partial(start..end/total)``.
3. Strict boundary protection: negative offsets, reversed ranges, boolean-disguised ints, and
   out-of-bounds indices raise ``ValueError`` fail-closed; Python ``str`` indexing guarantees
   multi-byte UTF-8 / CJK / emoji characters are never split mid-codepoint.
4. All authorization passes strictly through ``observe.read_entity_as()`` inside a single short
   ``SET LOCAL TRANSACTION READ ONLY`` snapshot (zero ``idle in transaction`` leaks).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import OutlineSection, ReadCoverage, RecordPage
from pgcompany.contracts.observation import ObservedRecord
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.simulation.observe import read_entity_as

DEFAULT_SHORT_RECORD_THRESHOLD: int = 4_000
DEFAULT_PAGE_CHARS: int = 4_000

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_SECTION_HEADING_RE = re.compile(
    r"^(?:(?:Section|Clause|Article|Chapter|Appendix)\s+[A-Za-z0-9.\-]+(?:[:.\-—\s].*)?"
    r"|第[一二三四五六七八九十百千万0-9]+[章节条款][：:.\s]?.*)$",
    re.IGNORECASE,
)


def extract_document_outline(
    body_text: str,
    *,
    fallback_window_chars: int = DEFAULT_PAGE_CHARS,
) -> tuple[OutlineSection, ...]:
    """Deterministically extract navigable heading landmarks with exact UTF-8 char offsets."""
    total = len(body_text)
    if total == 0:
        return ()

    headings: list[tuple[str, int, int]] = []
    offset = 0
    for raw_line in body_text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if stripped:
            md = _MD_HEADING_RE.match(stripped)
            if md:
                level = len(md.group(1))
                title = md.group(2).strip()[:120]
                if title:
                    headings.append((title, level, offset))
            elif len(stripped) <= 100 and _SECTION_HEADING_RE.match(stripped):
                headings.append((stripped[:120], 2, offset))
        offset += len(raw_line)

    if headings:
        sections: list[OutlineSection] = []
        for idx, (title, level, start) in enumerate(headings):
            end = headings[idx + 1][2] if idx + 1 < len(headings) else total
            sections.append(
                OutlineSection(heading=title, level=level, char_start=start, char_end=end)
            )
        return tuple(sections)

    # Unstructured long text fallback: emit even chunk landmarks so callers can jump cleanly
    if total <= fallback_window_chars:
        return ()

    fallback: list[OutlineSection] = []
    step = max(256, fallback_window_chars)
    part_no = 1
    pos = 0
    while pos < total:
        end = min(total, pos + step)
        fallback.append(
            OutlineSection(
                heading=f"Segment {part_no} ({pos}..{end})",
                level=1,
                char_start=pos,
                char_end=end,
            )
        )
        part_no += 1
        pos = end
    return tuple(fallback)


def _normalize_span_arg(at: CharSpan | tuple[int, int]) -> CharSpan:
    if isinstance(at, CharSpan):
        return at
    if isinstance(at, tuple) and len(at) == 2:
        start, end = at
        if type(start) is not int or type(end) is not int:
            raise ValueError(f"Span bounds must be exact ints, got {at!r}")
        return CharSpan(char_start=start, char_end=end)
    raise ValueError(f"Expected CharSpan or (char_start, char_end) tuple, got {at!r}")


def resolve_read_span(
    body_text: str,
    *,
    at: CharSpan | tuple[int, int] | None = None,
    search_term: str | None = None,
    short_threshold: int = DEFAULT_SHORT_RECORD_THRESHOLD,
    page_chars: int = DEFAULT_PAGE_CHARS,
    clamp_end: bool = False,
) -> CharSpan:
    """Resolve and strictly validate the ``[char_start, char_end)`` slice to read."""
    if type(short_threshold) is not int or short_threshold < 1:
        raise ValueError(f"short_threshold must be a positive int, got {short_threshold!r}")
    if type(page_chars) is not int or page_chars < 1:
        raise ValueError(f"page_chars must be a positive int, got {page_chars!r}")
    if at is not None and search_term is not None:
        raise ValueError("Specify at most one of 'at' or 'search_term', not both")

    total = len(body_text)

    if at is not None:
        span = _normalize_span_arg(at)
        if total == 0:
            if span.char_start == 0 and span.char_end == 0:
                return span
            raise ValueError(
                f"Requested span [{span.char_start}, {span.char_end}) is out of bounds "
                "for empty document (total_chars=0)"
            )
        if span.char_start >= total:
            raise ValueError(
                f"char_start={span.char_start} is out of bounds for total_chars={total}"
            )
        if span.char_end == span.char_start:
            raise ValueError(
                f"Empty read span [{span.char_start}, {span.char_end}) rejected for "
                f"non-empty document (total_chars={total})"
            )
        if span.char_end > total:
            if not clamp_end:
                raise ValueError(
                    f"char_end={span.char_end} exceeds total_chars={total} "
                    "(pass clamp_end=True to clamp trailing page)"
                )
            return CharSpan(char_start=span.char_start, char_end=total)
        return span

    if search_term is not None:
        needle = search_term.strip()
        if not needle:
            raise ValueError("search_term must be non-empty when provided")
        if total == 0:
            return CharSpan(0, 0)
        pos = body_text.lower().find(needle.lower())
        if pos < 0:
            end = min(total, page_chars)
            return CharSpan(0, end)
        half = page_chars // 2
        start = max(0, pos - half)
        end = min(total, start + page_chars)
        if end - start < page_chars and start > 0:
            start = max(0, end - page_chars)
        return CharSpan(start, end)

    # Default read: full body if short record, else initial page [0, page_chars)
    if total <= short_threshold:
        return CharSpan(0, total)
    return CharSpan(0, min(total, page_chars))


def _fetch_version_content_sha256(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    entity_id: str,
    version: int,
    branch: BranchScope | None = None,
) -> str:
    if branch is not None and branch.is_isolated and branch.branch_id is not None:
        cur.execute(
            """
            SELECT content_sha256
              FROM branch_entity_versions
             WHERE slot_id = %s
               AND branch_id = %s
               AND company_id = %s
               AND entity_id = %s
               AND version = %s
            """,
            (branch.slot_id, branch.branch_id, company_id, entity_id, version),
        )
        b_row = cur.fetchone()
        if b_row is not None and b_row[0]:
            return str(b_row[0]).strip()

    cur.execute(
        """
        SELECT content_sha256
          FROM entity_versions
         WHERE company_id = %s AND entity_id = %s AND version = %s
        """,
        (company_id, entity_id, version),
    )
    row = cur.fetchone()
    if row is None or not row[0]:
        raise RuntimeError(
            f"Authorized entity_versions row missing content_sha256: "
            f"({company_id}, {entity_id!r}, v{version})"
        )
    return str(row[0]).strip()


def _build_record_page(
    rec: ObservedRecord,
    *,
    company_id: UUID,
    principal_id: str,
    snapshot_seq: int,
    as_of: datetime,
    content_sha256: str,
    span: CharSpan,
    short_threshold: int,
    page_chars: int,
    outline: tuple[OutlineSection, ...] | None = None,
) -> RecordPage:
    total = len(rec.body_text)
    cov = ReadCoverage(total_chars=total, spans=(span,))
    is_long = total > short_threshold
    resolved_outline = (
        outline
        if outline is not None
        else extract_document_outline(rec.body_text, fallback_window_chars=page_chars)
    )
    has_more = span.char_end < total
    return RecordPage(
        company_id=company_id,
        principal_id=principal_id,
        snapshot_seq=snapshot_seq,
        as_of=as_of,
        entity_id=rec.entity_id,
        version=rec.version,
        entity_type=rec.entity_type,
        title=rec.title,
        parent_entity_id=rec.parent_entity_id,
        parent_title=rec.parent_title,
        commit_seq=rec.commit_seq,
        occurred_at=rec.occurred_at,
        available_at=rec.available_at,
        effective_time=rec.effective_time,
        actor_id=rec.actor_id,
        content_sha256=content_sha256,
        binary_sha256=rec.binary_sha256,
        metadata=dict(rec.metadata),
        total_chars=total,
        returned_span=span,
        text=rec.body_text[span.char_start : span.char_end],
        outline=resolved_outline,
        read_scope=cov.read_scope,
        has_more=has_more,
        next_char_start=span.char_end if has_more else None,
        is_long_document=is_long,
    )


def read_record_page(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    at: CharSpan | tuple[int, int] | None = None,
    search_term: str | None = None,
    short_threshold: int = DEFAULT_SHORT_RECORD_THRESHOLD,
    page_chars: int = DEFAULT_PAGE_CHARS,
    clamp_end: bool = False,
    policy_version: str = "v1",
    branch: BranchScope | None = None,
) -> RecordPage:
    """Read a short record in full or a positioned slice of a long record through ``observe()``."""

    def _run(c: psycopg.Connection[Any]) -> RecordPage:
        rec = read_entity_as(
            c,
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            policy_version=policy_version,
            branch=branch,
        )
        with c.cursor() as cur:
            sha = _fetch_version_content_sha256(
                cur,
                company_id=company_id,
                entity_id=rec.entity_id,
                version=rec.version,
                branch=branch,
            )
        span = resolve_read_span(
            rec.body_text,
            at=at,
            search_term=search_term,
            short_threshold=short_threshold,
            page_chars=page_chars,
            clamp_end=clamp_end,
        )
        return _build_record_page(
            rec,
            company_id=company_id,
            principal_id=principal_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            content_sha256=sha,
            span=span,
            short_threshold=short_threshold,
            page_chars=page_chars,
        )

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        return _run(conn)

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return _run(conn)


def read_record_spans(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    principal_id: str,
    entity_id: str,
    snapshot_seq: int,
    as_of: datetime,
    spans: Sequence[CharSpan | tuple[int, int]],
    short_threshold: int = DEFAULT_SHORT_RECORD_THRESHOLD,
    page_chars: int = DEFAULT_PAGE_CHARS,
    clamp_end: bool = False,
    policy_version: str = "v1",
    branch: BranchScope | None = None,
) -> tuple[tuple[RecordPage, ...], ReadCoverage]:
    """Read multiple character-offset segments in one snapshot with merged ``ReadCoverage``."""
    if not spans:
        raise ValueError("read_record_spans() requires at least one span")

    def _run(c: psycopg.Connection[Any]) -> tuple[tuple[RecordPage, ...], ReadCoverage]:
        rec = read_entity_as(
            c,
            company_id=company_id,
            principal_id=principal_id,
            entity_id=entity_id,
            snapshot_seq=snapshot_seq,
            as_of=as_of,
            policy_version=policy_version,
            branch=branch,
        )
        with c.cursor() as cur:
            sha = _fetch_version_content_sha256(
                cur,
                company_id=company_id,
                entity_id=rec.entity_id,
                version=rec.version,
                branch=branch,
            )
        shared_outline = extract_document_outline(rec.body_text, fallback_window_chars=page_chars)
        pages: list[RecordPage] = []
        resolved_spans: list[CharSpan] = []
        for raw_sp in spans:
            sp = resolve_read_span(
                rec.body_text,
                at=raw_sp,
                short_threshold=short_threshold,
                page_chars=page_chars,
                clamp_end=clamp_end,
            )
            resolved_spans.append(sp)
            pages.append(
                _build_record_page(
                    rec,
                    company_id=company_id,
                    principal_id=principal_id,
                    snapshot_seq=snapshot_seq,
                    as_of=as_of,
                    content_sha256=sha,
                    span=sp,
                    short_threshold=short_threshold,
                    page_chars=page_chars,
                    outline=shared_outline,
                )
            )
        coverage = ReadCoverage(total_chars=len(rec.body_text), spans=tuple(resolved_spans))
        return tuple(pages), coverage

    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        return _run(conn)

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return _run(conn)
