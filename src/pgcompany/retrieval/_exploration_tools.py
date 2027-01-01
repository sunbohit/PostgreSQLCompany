"""Structured read-only exploration tools: list_records, list_obligations, lookup_directory (TC-28).

Shared by ``retrieval/session_tools.py`` across ``LocalEnvSession``, ``DecisionBarrier``,
``OpenEnvServer``, ``MCPToolGateway``, and ``ToolShellRandomizer``.
All three return unified canonical ID keys (``entity_id``, ``source_entity_id``, ``actor_id``)
for ``TC-29`` visibility tracking, while strictly remaining directory summaries that MUST NEVER
bypass ``valid_evidence_sets`` content-reading verification in ``SQLTaskVerifier``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    CanonicalToolSpec,
    ToolCallRequest,
    ToolExecutionReceipt,
    ToolShellSpec,
    parse_lossless_bool,
    parse_lossless_int,
)
from pgcompany.store import _directory_reads, _exploration_reads

_LITERAL_NULL_SENTINELS: frozenset[str] = frozenset({"none", "null", "n/a", "nil"})
_VALID_OBLIGATION_STATE_FILTERS: frozenset[str] = frozenset(
    {"open", "waiting", "done", "cancelled", "missed", "active", "all"}
)

LIST_RECORDS_CANONICAL_SPEC = CanonicalToolSpec(
    canonical_name="list_records",
    kind="read",
    allowed_actor_kinds=("internal", "external"),
    default_shell=ToolShellSpec(
        canonical_name="list_records",
        exposed_name="list_records",
        description=(
            "List directory summaries of records you are authorized to view at the current "
            "snapshot (filterable by entity_type, status, parent_entity_id with pagination). "
            "Returns directory metadata only; call read_record or read_record_page to read body."
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "entity_type": {"type": ["string", "null"]},
                "status": {"type": ["string", "null"]},
                "parent_entity_id": {"type": ["string", "null"]},
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100},
                "offset": {"type": ["integer", "null"], "minimum": 0},
            },
            "required": [],
            "additionalProperties": False,
        },
    ),
)

LIST_OBLIGATIONS_CANONICAL_SPEC = CanonicalToolSpec(
    canonical_name="list_obligations",
    kind="read",
    allowed_actor_kinds=("internal", "external"),
    default_shell=ToolShellSpec(
        canonical_name="list_obligations",
        exposed_name="list_obligations",
        description=(
            "List authoritative obligations owned or requested by you at the current snapshot, "
            "including obligation_kind ('outcome' or 'routine'), owner_id, source_entity_id, "
            "due_at, and state. When state is omitted or null, returns only active ('open'/"
            "'waiting') obligations; pass state='all' or 'done' to inspect completed obligations."
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "state": {
                    "type": ["string", "null"],
                    "enum": [
                        "open",
                        "waiting",
                        "done",
                        "cancelled",
                        "missed",
                        "active",
                        "all",
                        None,
                    ],
                },
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100},
            },
            "required": [],
            "additionalProperties": False,
        },
    ),
)

LOOKUP_DIRECTORY_CANONICAL_SPEC = CanonicalToolSpec(
    canonical_name="lookup_directory",
    kind="read",
    allowed_actor_kinds=("internal", "external"),
    default_shell=ToolShellSpec(
        canonical_name="lookup_directory",
        exposed_name="lookup_directory",
        description=(
            "Look up authorized colleagues, roles, and organizational groups visible to you at "
            "the current snapshot. Omit role_query and group_id to list the full visible "
            "directory; pass role_query to resolve a specific role or colleague (multiple "
            "candidates reject with AMBIGUOUS_RECIPIENT and the full candidate list)."
        ),
        parameters_schema={
            "type": "object",
            "properties": {
                "group_id": {"type": ["string", "null"]},
                "role_query": {"type": ["string", "null"]},
                "include_inactive": {"type": ["boolean", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    ),
)

EXPLORATION_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "list_records": frozenset({"entity_type", "status", "parent_entity_id", "limit", "offset"}),
    "list_obligations": frozenset({"state", "limit"}),
    "lookup_directory": frozenset({"group_id", "role_query", "include_inactive"}),
}


def _check_optional_str_or_ref(
    field_name: str,
    raw_val: Any,
    *,
    allow_empty_as_none: bool,
    reject_literal_null: bool = True,
) -> str | None:
    if raw_val is None:
        return None
    if not isinstance(raw_val, str):
        raise ValueError(f"{field_name} must be a string or null")
    stripped = raw_val.strip()
    if not stripped:
        if allow_empty_as_none:
            return None
        raise ValueError(f"{field_name} must be a non-empty string or null")
    if reject_literal_null and stripped.lower() in _LITERAL_NULL_SENTINELS:
        raise ValueError(f"Omit '{field_name}' or pass JSON null instead of literal '{raw_val}'")
    return stripped


def parse_list_records_arguments(
    args: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None, int, int]:
    """Validate and normalize ``list_records`` arguments."""
    entity_type = _check_optional_str_or_ref(
        "entity_type", args.get("entity_type"), allow_empty_as_none=True
    )
    status = _check_optional_str_or_ref("status", args.get("status"), allow_empty_as_none=True)
    parent_entity_id = _check_optional_str_or_ref(
        "parent_entity_id", args.get("parent_entity_id"), allow_empty_as_none=True
    )

    raw_limit = args.get("limit")
    if raw_limit is None:
        limit = 25
    else:
        ok_lim, coerced_lim = parse_lossless_int(raw_limit)
        if not ok_lim or coerced_lim is None or not (1 <= coerced_lim <= 100):
            raise ValueError("limit must be an integer in [1, 100] or null")
        limit = coerced_lim

    raw_offset = args.get("offset")
    if raw_offset is None:
        offset = 0
    else:
        ok_off, coerced_off = parse_lossless_int(raw_offset)
        if not ok_off or coerced_off is None or coerced_off < 0:
            raise ValueError("offset must be a non-negative integer or null")
        offset = coerced_off

    return entity_type, status, parent_entity_id, limit, offset


def parse_list_obligations_arguments(
    args: Mapping[str, Any],
) -> tuple[str | None, int]:
    """Validate and normalize ``list_obligations`` arguments."""
    state = _check_optional_str_or_ref("state", args.get("state"), allow_empty_as_none=True)
    if state is not None:
        state_l = state.lower()
        if state_l not in _VALID_OBLIGATION_STATE_FILTERS:
            raise ValueError(
                f"Unsupported state={state!r}; expected one of "
                f"{sorted(_VALID_OBLIGATION_STATE_FILTERS)}"
            )
        state = state_l

    raw_limit = args.get("limit")
    if raw_limit is None:
        limit = 25
    else:
        ok_lim, coerced_lim = parse_lossless_int(raw_limit)
        if not ok_lim or coerced_lim is None or not (1 <= coerced_lim <= 100):
            raise ValueError("limit must be an integer in [1, 100] or null")
        limit = coerced_lim

    return state, limit


def parse_lookup_directory_arguments(
    args: Mapping[str, Any],
) -> tuple[str | None, str | None, bool]:
    """Validate and normalize ``lookup_directory`` arguments."""
    group_id = _check_optional_str_or_ref(
        "group_id", args.get("group_id"), allow_empty_as_none=True
    )
    role_query = _check_optional_str_or_ref(
        "role_query", args.get("role_query"), allow_empty_as_none=True
    )

    raw_inc = args.get("include_inactive")
    if raw_inc is None:
        include_inactive = False
    else:
        ok_inc, coerced_inc = parse_lossless_bool(raw_inc)
        if not ok_inc or coerced_inc is None:
            raise ValueError("include_inactive must be a boolean or null")
        include_inactive = coerced_inc

    return group_id, role_query, include_inactive


def _run_readonly_cur[T](
    conn: psycopg.Connection[Any],
    fn: Callable[[psycopg.Cursor[Any]], T],
) -> T:
    in_outer_tx = conn.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS
    if in_outer_tx:
        with conn.cursor() as cur:
            return fn(cur)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        return fn(cur)


def execute_exploration_tool(
    conn: psycopg.Connection[Any],
    req: ToolCallRequest,
    *,
    canonical_name: str,
    exposed_name: str,
    canon_args: Mapping[str, Any],
    branch: BranchScope | None = None,
) -> ToolExecutionReceipt:
    """Execute ``list_records``, ``list_obligations``, or ``lookup_directory``."""
    if canonical_name == "list_records":
        try:
            etype, status, parent_id, limit, offset = parse_list_records_arguments(canon_args)
        except ValueError as exc:
            return ToolExecutionReceipt(
                company_id=req.company_id,
                command_id=req.command_id,
                canonical_tool_name=canonical_name,
                exposed_tool_name=exposed_name,
                status="rejected",
                commit_seq=None,
                error_code=ERR_INVALID_ARGUMENTS,
                message=str(exc),
            )
        records, has_more = _run_readonly_cur(
            conn,
            lambda cur: _exploration_reads.list_visible_records_merged(
                cur,
                company_id=req.company_id,
                principal_id=req.actor_id,
                snapshot_seq=req.observed_seq,
                as_of=req.as_of,
                entity_type=etype,
                status=status,
                parent_entity_id=parent_id,
                limit=limit,
                offset=offset,
                branch=branch,
            ),
        )
        return ToolExecutionReceipt(
            company_id=req.company_id,
            command_id=req.command_id,
            canonical_tool_name=canonical_name,
            exposed_tool_name=exposed_name,
            status="committed",
            commit_seq=None,
            error_code=None,
            message="OK",
            result={
                "snapshot_seq": req.observed_seq,
                "records": records,
                "returned_count": len(records),
                "offset": offset,
                "has_more": has_more,
                "next_offset": (offset + len(records)) if has_more else None,
            },
        )

    if canonical_name == "list_obligations":
        try:
            state, limit = parse_list_obligations_arguments(canon_args)
        except ValueError as exc:
            return ToolExecutionReceipt(
                company_id=req.company_id,
                command_id=req.command_id,
                canonical_tool_name=canonical_name,
                exposed_tool_name=exposed_name,
                status="rejected",
                commit_seq=None,
                error_code=ERR_INVALID_ARGUMENTS,
                message=str(exc),
            )
        obligations, has_more = _run_readonly_cur(
            conn,
            lambda cur: _exploration_reads.list_actor_obligations_merged(
                cur,
                company_id=req.company_id,
                principal_id=req.actor_id,
                snapshot_seq=req.observed_seq,
                as_of=req.as_of,
                state=state,
                limit=limit,
                branch=branch,
            ),
        )
        return ToolExecutionReceipt(
            company_id=req.company_id,
            command_id=req.command_id,
            canonical_tool_name=canonical_name,
            exposed_tool_name=exposed_name,
            status="committed",
            commit_seq=None,
            error_code=None,
            message="OK",
            result={
                "snapshot_seq": req.observed_seq,
                "obligations": obligations,
                "returned_count": len(obligations),
                "has_more": has_more,
            },
        )

    # lookup_directory
    try:
        gid, rquery, inc_inactive = parse_lookup_directory_arguments(canon_args)
    except ValueError as exc:
        return ToolExecutionReceipt(
            company_id=req.company_id,
            command_id=req.command_id,
            canonical_tool_name=canonical_name,
            exposed_tool_name=exposed_name,
            status="rejected",
            commit_seq=None,
            error_code=ERR_INVALID_ARGUMENTS,
            message=str(exc),
        )

    res = _run_readonly_cur(
        conn,
        lambda cur: _directory_reads.lookup_directory_merged(
            cur,
            company_id=req.company_id,
            principal_id=req.actor_id,
            snapshot_seq=req.observed_seq,
            as_of=req.as_of,
            group_id=gid,
            role_query=rquery,
            include_inactive=inc_inactive,
            branch=branch,
        ),
    )
    status_kind = res.get("lookup_status")
    if status_kind == "ambiguous":
        q_str = str(res.get("query") or "")
        cands = res.get("candidates", [])
        return ToolExecutionReceipt(
            company_id=req.company_id,
            command_id=req.command_id,
            canonical_tool_name=canonical_name,
            exposed_tool_name=exposed_name,
            status="rejected",
            commit_seq=None,
            error_code=ERR_AMBIGUOUS_RECIPIENT,
            message=(
                f"Ambiguous directory query {q_str!r} matched {len(cands)} distinct entries; "
                "clarify using an exact actor_id or group_id"
            ),
            result={
                "snapshot_seq": req.observed_seq,
                "ambiguous": True,
                "clarification_required": True,
                "query": q_str,
                "candidate_count": len(cands),
                "candidates": cands,
            },
        )
    if status_kind == "not_found":
        return ToolExecutionReceipt(
            company_id=req.company_id,
            command_id=req.command_id,
            canonical_tool_name=canonical_name,
            exposed_tool_name=exposed_name,
            status="rejected",
            commit_seq=None,
            error_code=ERR_RESOURCE_UNAVAILABLE,
            message=NEUTRAL_UNAVAILABLE_MESSAGE,
        )
    return ToolExecutionReceipt(
        company_id=req.company_id,
        command_id=req.command_id,
        canonical_tool_name=canonical_name,
        exposed_tool_name=exposed_name,
        status="committed",
        commit_seq=None,
        error_code=None,
        message="OK",
        result={
            "snapshot_seq": req.observed_seq,
            "actors": res.get("actors", []),
            "groups": res.get("groups", []),
            "ambiguous": False,
        },
    )


__all__ = [
    "EXPLORATION_ALLOWED_KEYS",
    "LIST_OBLIGATIONS_CANONICAL_SPEC",
    "LIST_RECORDS_CANONICAL_SPEC",
    "LOOKUP_DIRECTORY_CANONICAL_SPEC",
    "execute_exploration_tool",
    "parse_list_obligations_arguments",
    "parse_list_records_arguments",
    "parse_lookup_directory_arguments",
]
