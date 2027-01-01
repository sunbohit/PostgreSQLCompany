"""Opt-in read-only ``search_records`` & ``read_record_page`` tools (zero ``domains/`` edits).

Shared across ``LocalEnvSession`` (when ``enable_retrieval_tools=True``), ``ToolShellRandomizer``
(when ``include_retrieval_tools=True``), ``OpenEnvServer`` (``POST /read_page`` / ``WS read_page``),
and ``MCPToolGateway`` (``env_read_page``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import ReadCoverage, RecordPage
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE, AccessDeniedError
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery, RetrievalResult
from pgcompany.contracts.tools import (
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    CanonicalToolSpec,
    ToolCallRequest,
    ToolExecutionReceipt,
    ToolShellProfile,
    ToolShellSpec,
    parse_lossless_bool,
    parse_lossless_int,
)
from pgcompany.retrieval._exploration_tools import (
    EXPLORATION_ALLOWED_KEYS,
    LIST_OBLIGATIONS_CANONICAL_SPEC,
    LIST_RECORDS_CANONICAL_SPEC,
    LOOKUP_DIRECTORY_CANONICAL_SPEC,
    execute_exploration_tool,
    parse_list_obligations_arguments,
    parse_list_records_arguments,
    parse_lookup_directory_arguments,
)
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.record_reader import (
    DEFAULT_PAGE_CHARS,
    DEFAULT_SHORT_RECORD_THRESHOLD,
    read_record_page,
)

SEARCH_RECORDS_CANONICAL_SPEC = CanonicalToolSpec(
    canonical_name="search_records",
    kind="read",
    allowed_actor_kinds=("internal", "external"),
    default_shell=ToolShellSpec(
        canonical_name="search_records",
        exposed_name="search_records",
        description=(
            "Run read-only ACL-enforced BM25/hybrid search across records you are authorized "
            "to view at the current snapshot."
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "query_text": {"type": "string", "minLength": 1},
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 50},
                "enable_vector": {"type": ["boolean", "null"]},
            },
            "required": ["query_text"],
            "additionalProperties": False,
        },
    ),
)

READ_RECORD_PAGE_CANONICAL_SPEC = CanonicalToolSpec(
    canonical_name="read_record_page",
    kind="read",
    allowed_actor_kinds=("internal", "external"),
    default_shell=ToolShellSpec(
        canonical_name="read_record_page",
        exposed_name="read_record_page",
        description=(
            "Read a short record in full or a positioned character-offset page of a long "
            "record, returning outline landmarks and honest read_scope ('full' or 'partial(...)'). "
            "Optional parameters may be omitted or null."
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "entity_id": {"type": "string", "minLength": 1},
                "char_start": {"type": ["integer", "null"], "minimum": 0},
                "char_end": {"type": ["integer", "null"], "minimum": 0},
                "search_term": {"type": ["string", "null"]},
                "page_chars": {"type": ["integer", "null"], "minimum": 1, "maximum": 20000},
            },
            "required": ["entity_id"],
            "additionalProperties": False,
        },
    ),
)

SESSION_RETRIEVAL_CANONICAL_TOOLS: tuple[CanonicalToolSpec, ...] = (
    SEARCH_RECORDS_CANONICAL_SPEC,
    READ_RECORD_PAGE_CANONICAL_SPEC,
    LIST_RECORDS_CANONICAL_SPEC,
    LIST_OBLIGATIONS_CANONICAL_SPEC,
    LOOKUP_DIRECTORY_CANONICAL_SPEC,
)


def list_session_retrieval_tools(
    shell_profile: ToolShellProfile | None = None,
) -> tuple[ToolShellSpec, ...]:
    """Return exposed ``ToolShellSpec`` entries for opt-in session retrieval & pagination tools."""
    if shell_profile is None:
        return tuple(s.default_shell for s in SESSION_RETRIEVAL_CANONICAL_TOOLS)
    return tuple(shell_profile.resolve_shell(s) for s in SESSION_RETRIEVAL_CANONICAL_TOOLS)


def parse_read_page_arguments(
    args: Mapping[str, Any],
) -> tuple[str, CharSpan | None, str | None, int]:
    """Strictly validate ``read_record_page`` arguments while tolerating strict-schema sentinels.

    Nullable optional fields (``None``), whitespace-only ``search_term``, and the zero-length
    default sentinel ``(char_start=0, char_end=0)`` emitted by strict structured-output tool
    callers are normalized to omitted (``None``); malformed types, negative bounds, non-zero
    empty/inverted spans, and genuine span-vs-search_term conflicts remain strictly rejected.
    """
    raw_eid = args.get("entity_id")
    if not isinstance(raw_eid, str) or not raw_eid.strip():
        raise ValueError("read_record_page requires non-empty string 'entity_id'")
    entity_id = raw_eid.strip()

    raw_page_chars = args.get("page_chars")
    if raw_page_chars is None:
        page_chars = DEFAULT_PAGE_CHARS
    else:
        ok_pc, coerced_pc = parse_lossless_int(raw_page_chars)
        if not ok_pc or coerced_pc is None or not (1 <= coerced_pc <= 20_000):
            raise ValueError("page_chars must be an integer in [1, 20000]")
        page_chars = coerced_pc

    raw_start = args.get("char_start")
    raw_end = args.get("char_end")
    raw_term = args.get("search_term")

    if raw_start is not None:
        ok_s, coerced_s = parse_lossless_int(raw_start)
        if not ok_s or coerced_s is None or coerced_s < 0:
            raise ValueError("char_start must be a non-negative integer")
        raw_start = coerced_s
    if raw_end is not None:
        ok_e, coerced_e = parse_lossless_int(raw_end)
        if not ok_e or coerced_e is None or coerced_e < 0:
            raise ValueError("char_end must be a non-negative integer")
        raw_end = coerced_e

    # Strict-schema LLM callers often fill all declared optional fields with 0/0 or whitespace
    # when intending "not provided". Normalize those exact no-op sentinels to omitted.
    if raw_start == 0 and raw_end == 0:
        raw_start = None
        raw_end = None

    search_term: str | None = None
    if raw_term is not None:
        if not isinstance(raw_term, str):
            raise ValueError("search_term must be a string or null when provided")
        stripped = raw_term.strip()
        if stripped:
            search_term = stripped

    if search_term is not None:
        # TC-28: Also tolerate (char_start=0, char_end=None, search_term="<non-empty>")
        # emitted by strict structured-output callers filling default 0 for char_start.
        if raw_start == 0 and raw_end is None:
            raw_start = None
        if raw_start is not None or raw_end is not None:
            raise ValueError("Specify at most one of char_start/char_end or search_term")
        return entity_id, None, search_term, page_chars

    if raw_start is None and raw_end is None:
        return entity_id, None, None, page_chars

    if raw_start is None:
        raise ValueError("char_end requires char_start")

    if raw_end is None:
        char_end = raw_start + page_chars
    else:
        if raw_end <= raw_start:
            raise ValueError("char_end must be an integer > char_start")
        char_end = raw_end
    return entity_id, CharSpan(char_start=raw_start, char_end=char_end), None, page_chars


def update_cumulative_read_coverage(
    tracker: dict[tuple[str, int], ReadCoverage],
    page: RecordPage,
) -> ReadCoverage:
    """Merge ``page.returned_span`` into episode coverage keyed by ``(entity_id, version)``."""
    key = (page.entity_id, page.version)
    prev = tracker.get(key)
    spans = (*prev.spans, page.returned_span) if prev is not None else (page.returned_span,)
    merged = ReadCoverage(total_chars=page.total_chars, spans=spans)
    tracker[key] = merged
    return merged


def serialize_record_page_payload(
    page: RecordPage,
    *,
    cumulative_coverage: ReadCoverage | None = None,
    episode_id: str | None = None,
) -> dict[str, Any]:
    """Serialize ``RecordPage`` with honest single-page and cumulative ``read_scope``."""
    effective_scope = (
        cumulative_coverage.read_scope if cumulative_coverage is not None else page.read_scope
    )
    payload: dict[str, Any] = {
        "entity_id": page.entity_id,
        "version": page.version,
        "entity_type": page.entity_type,
        "title": page.title,
        "commit_seq": page.commit_seq,
        "content_sha256": page.content_sha256,
        "total_chars": page.total_chars,
        "returned_span": {
            "char_start": page.returned_span.char_start,
            "char_end": page.returned_span.char_end,
        },
        "text": page.text,
        "page_read_scope": page.read_scope,
        "read_scope": effective_scope,
        "has_more": page.has_more,
        "next_char_start": page.next_char_start,
        "is_long_document": page.is_long_document,
        "outline": [sec.to_dict() for sec in page.outline],
    }
    if episode_id is not None:
        payload["episode_id"] = episode_id
    return payload


def _serialize_search_hits(res: RetrievalResult, snapshot_seq: int) -> dict[str, Any]:
    return {
        "snapshot_seq": snapshot_seq,
        "truncated": res.truncated,
        "hits": [
            {
                "entity_id": h.entity_id,
                "version": h.version,
                "entity_type": h.entity_type,
                "title": h.title,
                "summary_snippet": h.summary_snippet,
                "parent_entity_id": h.parent_entity_id,
                "parent_title": h.parent_title,
                "bm25_score": h.bm25_score,
                "vec_score": h.vec_score,
                "fused_score": h.fused_score,
            }
            for h in res.hits
        ],
    }


def _rejected_receipt(
    req: ToolCallRequest,
    canonical_name: str,
    exposed_name: str,
    error_code: str,
    message: str,
) -> ToolExecutionReceipt:
    return ToolExecutionReceipt(
        company_id=req.company_id,
        command_id=req.command_id,
        canonical_tool_name=canonical_name,
        exposed_tool_name=exposed_name,
        status="rejected",
        commit_seq=None,
        error_code=error_code,
        message=message,
    )


def _ok_receipt(
    req: ToolCallRequest,
    canonical_name: str,
    exposed_name: str,
    result: dict[str, Any],
) -> ToolExecutionReceipt:
    return ToolExecutionReceipt(
        company_id=req.company_id,
        command_id=req.command_id,
        canonical_tool_name=canonical_name,
        exposed_tool_name=exposed_name,
        status="committed",
        commit_seq=None,
        error_code=None,
        message="OK",
        result=result,
    )


_SEARCH_RECORDS_ALLOWED_KEYS: frozenset[str] = frozenset({"query_text", "limit", "enable_vector"})
_READ_RECORD_PAGE_ALLOWED_KEYS: frozenset[str] = frozenset(
    {"entity_id", "char_start", "char_end", "search_term", "page_chars"}
)


def execute_session_retrieval_tool(
    conn: psycopg.Connection[Any],
    req: ToolCallRequest,
    *,
    retriever: PgHybridRetriever,
    shell_profile: ToolShellProfile | None = None,
    branch: BranchScope | None = None,
    coverage_tracker: dict[tuple[str, int], ReadCoverage] | None = None,
    short_threshold: int = DEFAULT_SHORT_RECORD_THRESHOLD,
) -> ToolExecutionReceipt | None:
    """Execute ``search_records`` or ``read_record_page`` if matched; else return ``None``."""
    profile = shell_profile or ToolShellProfile()
    resolved = profile.resolve_exposed_call(req.tool_name, SESSION_RETRIEVAL_CANONICAL_TOOLS)
    if resolved is None:
        return None
    spec, shell = resolved

    try:
        canon_args, _ignored = profile.translate_arguments(shell, req.arguments)
    except ValueError as exc:
        return _rejected_receipt(
            req, spec.canonical_name, shell.exposed_name, ERR_INVALID_ARGUMENTS, str(exc)
        )

    allowed_keys = (
        _SEARCH_RECORDS_ALLOWED_KEYS
        if spec.canonical_name == "search_records"
        else _READ_RECORD_PAGE_ALLOWED_KEYS
        if spec.canonical_name == "read_record_page"
        else EXPLORATION_ALLOWED_KEYS[spec.canonical_name]
    )
    unknown_keys = sorted(k for k in canon_args if k not in allowed_keys)
    if unknown_keys:
        return _rejected_receipt(
            req,
            spec.canonical_name,
            shell.exposed_name,
            ERR_INVALID_ARGUMENTS,
            f"{spec.canonical_name} received unexpected argument(s): {', '.join(unknown_keys)}",
        )

    if spec.canonical_name in EXPLORATION_ALLOWED_KEYS:
        return execute_exploration_tool(
            conn,
            req,
            canonical_name=spec.canonical_name,
            exposed_name=shell.exposed_name,
            canon_args=canon_args,
            branch=branch,
        )

    if spec.canonical_name == "search_records":
        raw_q = canon_args.get("query_text")
        if not isinstance(raw_q, str) or not raw_q.strip():
            return _rejected_receipt(
                req,
                "search_records",
                shell.exposed_name,
                ERR_INVALID_ARGUMENTS,
                "search_records requires non-empty string 'query_text'",
            )
        raw_limit = canon_args.get("limit")
        if raw_limit is None:
            eff_limit = 10
        else:
            ok_lim, coerced_lim = parse_lossless_int(raw_limit)
            if not ok_lim or coerced_lim is None or not (1 <= coerced_lim <= 50):
                return _rejected_receipt(
                    req,
                    "search_records",
                    shell.exposed_name,
                    ERR_INVALID_ARGUMENTS,
                    "limit must be an integer in [1, 50]",
                )
            eff_limit = coerced_lim
        raw_vec = canon_args.get("enable_vector")
        if raw_vec is None:
            eff_vec = False
        else:
            ok_vec, coerced_vec = parse_lossless_bool(raw_vec)
            if not ok_vec or coerced_vec is None:
                return _rejected_receipt(
                    req,
                    "search_records",
                    shell.exposed_name,
                    ERR_INVALID_ARGUMENTS,
                    "enable_vector must be a boolean",
                )
            eff_vec = coerced_vec
        res = retriever.search(
            conn,
            RetrievalQuery(
                company_id=req.company_id,
                principal_id=req.actor_id,
                query_text=raw_q.strip(),
                snapshot_seq=req.observed_seq,
                as_of=req.as_of,
                limit=eff_limit,
                enable_vector=eff_vec,
                branch=branch,
            ),
        )
        return _ok_receipt(
            req, "search_records", shell.exposed_name, _serialize_search_hits(res, req.observed_seq)
        )

    # read_record_page
    try:
        eid, at_span, search_term, page_chars = parse_read_page_arguments(canon_args)
    except ValueError as exc:
        return _rejected_receipt(
            req, "read_record_page", shell.exposed_name, ERR_INVALID_ARGUMENTS, str(exc)
        )
    try:
        page = read_record_page(
            conn,
            company_id=req.company_id,
            principal_id=req.actor_id,
            entity_id=eid,
            snapshot_seq=req.observed_seq,
            as_of=req.as_of,
            at=at_span,
            search_term=search_term,
            short_threshold=short_threshold,
            page_chars=page_chars,
            clamp_end=True,
            branch=branch,
        )
    except AccessDeniedError:
        return _rejected_receipt(
            req,
            "read_record_page",
            shell.exposed_name,
            ERR_RESOURCE_UNAVAILABLE,
            NEUTRAL_UNAVAILABLE_MESSAGE,
        )
    except ValueError as exc:
        return _rejected_receipt(
            req, "read_record_page", shell.exposed_name, ERR_INVALID_ARGUMENTS, str(exc)
        )

    cum_cov = (
        update_cumulative_read_coverage(coverage_tracker, page)
        if coverage_tracker is not None
        else None
    )
    return _ok_receipt(
        req,
        "read_record_page",
        shell.exposed_name,
        serialize_record_page_payload(page, cumulative_coverage=cum_cov),
    )


__all__ = [
    "LIST_OBLIGATIONS_CANONICAL_SPEC",
    "LIST_RECORDS_CANONICAL_SPEC",
    "LOOKUP_DIRECTORY_CANONICAL_SPEC",
    "READ_RECORD_PAGE_CANONICAL_SPEC",
    "SEARCH_RECORDS_CANONICAL_SPEC",
    "SESSION_RETRIEVAL_CANONICAL_TOOLS",
    "execute_session_retrieval_tool",
    "list_session_retrieval_tools",
    "parse_list_obligations_arguments",
    "parse_list_records_arguments",
    "parse_lookup_directory_arguments",
    "parse_read_page_arguments",
    "serialize_record_page_payload",
    "update_cumulative_read_coverage",
]
