"""Pure formatting and receipt helpers shared by ``LocalEnvSession``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
from datetime import datetime
from typing import Any

import psycopg

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.evidence import ReadCoverage
from pgcompany.contracts.hashing import canonical_json_bytes, canonical_sha256
from pgcompany.contracts.kernel import (
    CommandConflictError,
    CompanyNotWritableError,
    StaleEpochError,
    UnsupportedBranchError,
)
from pgcompany.contracts.llm import LLMError
from pgcompany.contracts.observation import (
    AuthorizationUnavailableError,
    MemoryRevocationMode,
    ObservationEnvelope,
)
from pgcompany.contracts.reactive import (
    PreloadedContextTurn,
    ReactiveResponse,
    RecordedReactiveEvent,
    make_reactive_command_id,
)
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.contracts.tools import (
    ActorIdentity,
    ToolCallRequest,
    ToolExecutionReceipt,
    ToolShellProfile,
    ToolShellSpec,
)
from pgcompany.contracts.trajectory import InfraErrorInfo, TurnRecord
from pgcompany.contracts.verification import CheckDetail, TaskAnchor, VerificationResult
from pgcompany.kernel.acl import record_shown_visibility_receipt
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.tool_compile import execute_tool, load_session_bootstrap_cur
from pgcompany.prompts import load_prompt_template
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.session_tools import (
    execute_session_retrieval_tool,
    list_session_retrieval_tools,
)
from pgcompany.simulation.observe import observe

DEFAULT_SYSTEM_INSTRUCTIONS: str = load_prompt_template("agents/actor_org_rules").raw_markdown

INFRA_EXCEPTIONS: tuple[type[BaseException], ...] = (
    psycopg.Error,
    OSError,
    TimeoutError,
    StaleEpochError,
    CompanyNotWritableError,
    CommandConflictError,
    AuthorizationUnavailableError,
    UnsupportedBranchError,
)
REACTIVE_INFRA_EXCEPTIONS: tuple[type[BaseException], ...] = (*INFRA_EXCEPTIONS, LLMError)


def build_infra_error(exc: BaseException) -> InfraErrorInfo:
    retryable = (
        exc.retryable
        if isinstance(exc, LLMError)
        else isinstance(exc, (psycopg.OperationalError, OSError, TimeoutError))
    )
    return InfraErrorInfo(error_type=type(exc).__name__, message=str(exc), retryable=retryable)


def format_static_prefix(
    instructions: str,
    actor: ActorIdentity,
    visible_tools: tuple[ToolShellSpec, ...],
) -> tuple[str, str]:
    """Build deterministic Prefix-Cache-friendly static system prompt + its SHA-256 digest."""
    tool_names = [t.exposed_name for t in visible_tools]
    prefix_payload = {
        "instructions": instructions,
        "actor_id": actor.actor_id,
        "actor_kind": actor.actor_kind,
        "display_name": actor.display_name,
        "role_title": actor.role_title,
        "tools": [
            {
                "name": t.exposed_name,
                "description": t.description,
                "parameters_schema": t.parameters_schema,
            }
            for t in visible_tools
        ],
    }
    digest = canonical_sha256(prefix_payload)
    text = (
        f"{instructions}\n"
        f"Actor: {actor.display_name} ({actor.actor_id}, {actor.role_title or actor.actor_kind})\n"
        f"Available tools: {', '.join(tool_names)}"
    )
    return text, digest


def extract_written_entity_ids(receipt: ToolExecutionReceipt) -> set[str]:
    written: set[str] = set()
    if receipt.status not in ("committed", "scheduled"):
        return written
    raw_vers = receipt.result.get("written_versions")
    if isinstance(raw_vers, dict):
        written.update(str(k) for k in raw_vers)
    for key in ("entity_id", "meeting_id", "minutes_entity_id", "request_entity_id", "group_id"):
        val = receipt.result.get(key)
        if isinstance(val, str) and val:
            written.add(val)
    return written


def env_error_verification(check_id: str, message: str) -> VerificationResult:
    return VerificationResult(
        task_validity="valid",
        execution_status="env_error",
        outcome_passed=None,
        outcome_score=None,
        checks=(CheckDetail(check_id=check_id, category="policy", passed=False, message=message),),
    )


def format_tool_receipt_text(receipt: ToolExecutionReceipt) -> str:
    """Serialize structured tool receipt into canonical JSON for lossless trajectory logs."""
    payload: dict[str, Any] = {
        "status": receipt.status,
        "message": receipt.message,
    }
    if receipt.error_code is not None:
        payload["error_code"] = receipt.error_code
    if receipt.result:
        payload["result"] = receipt.result
    return canonical_json_bytes(payload).decode("utf-8")


def build_parse_error_turns(
    start_index: int,
    *,
    raw_text: str,
    tool_name: str,
    raw_arguments_json: str,
    error_message: str,
    snapshot_seq: int,
    at_sim_time: datetime,
    token_ids: tuple[int, ...] | None = None,
    logprobs: tuple[float, ...] | None = None,
) -> tuple[TurnRecord, TurnRecord]:
    """Construct faithful ``(assistant, tool)`` turn pair for a model JSON parse error."""
    agent_turn = TurnRecord(
        turn_index=start_index,
        producer="agent_generated",
        role="assistant",
        content_text=raw_text or raw_arguments_json,
        tool_name=tool_name,
        tool_arguments=None,
        snapshot_seq=snapshot_seq,
        at_sim_time=at_sim_time,
        token_ids=token_ids,
        logprobs=logprobs,
    )
    feedback_json = canonical_json_bytes(
        {
            "status": "parse_error",
            "tool_name": tool_name,
            "error": error_message,
            "raw_arguments_json": raw_arguments_json,
        }
    ).decode("utf-8")
    env_turn = TurnRecord(
        turn_index=start_index + 1,
        producer="env_returned",
        role="tool",
        content_text=feedback_json,
        tool_name=tool_name,
        tool_receipt=None,
        infra_error=None,
        snapshot_seq=snapshot_seq,
        at_sim_time=at_sim_time,
    )
    return agent_turn, env_turn


def build_terminate_without_response_turns(
    start_index: int,
    *,
    reason: str,
    snapshot_seq: int,
    at_sim_time: datetime,
    stop_reason: str | None = None,
    token_ids: tuple[int, ...] | None = None,
    logprobs: tuple[float, ...] | None = None,
) -> tuple[TurnRecord, ...]:
    """Construct terminal turn(s) when an episode ends without a synthetic ``final_response``."""
    out: list[TurnRecord] = []
    idx = start_index
    if stop_reason is not None:
        out.append(
            TurnRecord(
                turn_index=idx,
                producer="agent_generated",
                role="assistant",
                content_text="",
                snapshot_seq=snapshot_seq,
                at_sim_time=at_sim_time,
                token_ids=token_ids,
                logprobs=logprobs,
            )
        )
        idx += 1
    payload: dict[str, Any] = {"status": reason}
    if stop_reason is not None:
        payload["stop_reason"] = stop_reason
    out.append(
        TurnRecord(
            turn_index=idx,
            producer="env_returned",
            role="tool",
            content_text=canonical_json_bytes(payload).decode("utf-8"),
            tool_receipt=None,
            infra_error=None,
            snapshot_seq=snapshot_seq,
            at_sim_time=at_sim_time,
        )
    )
    return tuple(out)


def build_audited_read_turns(
    start_index: int,
    *,
    args_dict: Mapping[str, Any],
    receipt: ToolExecutionReceipt,
    snapshot_seq: int,
    at_sim_time: datetime,
    response_formatter: Callable[[ToolExecutionReceipt], str] | None = None,
) -> tuple[TurnRecord, TurnRecord]:
    """Build ``(assistant, tool)`` turns for an out-of-band audited read call."""
    agent_turn = TurnRecord(
        turn_index=start_index,
        producer="agent_generated",
        role="assistant",
        content_text="",
        tool_name=receipt.exposed_tool_name,
        tool_arguments=dict(args_dict),
        snapshot_seq=snapshot_seq,
        at_sim_time=at_sim_time,
    )
    formatted_text = (
        response_formatter(receipt)
        if response_formatter is not None
        else format_tool_receipt_text(receipt)
    )
    env_turn = TurnRecord(
        turn_index=start_index + 1,
        producer="env_returned",
        role="tool",
        content_text=formatted_text,
        tool_name=receipt.exposed_tool_name,
        tool_receipt=receipt,
        snapshot_seq=snapshot_seq,
        at_sim_time=at_sim_time,
    )
    return agent_turn, env_turn


def extract_full_inline_entity_ids(obs: ObservationEnvelope) -> set[str]:
    """Return entity IDs whose complete text fits untruncated inside ``summary_snippet``."""
    out: set[str] = set()
    for rec in obs.records:
        collapsed = " ".join(rec.body_text.split())
        if collapsed and collapsed == rec.summary_snippet:
            out.add(rec.entity_id)
    return out


def build_initial_turns(
    prefix_text: str,
    obs: ObservationEnvelope,
    anchor: TaskAnchor,
    preloaded: Sequence[PreloadedContextTurn] = (),
) -> list[TurnRecord]:
    """Build initial system/observation turns plus optional Backward-Context preloaded turns."""
    turns: list[TurnRecord] = [
        TurnRecord(turn_index=0, producer="system_prompt", role="system", content_text=prefix_text),
        TurnRecord(
            turn_index=1,
            producer="env_returned",
            role="user",
            content_text=(
                f"Initial observation at seq={anchor.snapshot_seq}, "
                f"as_of={anchor.as_of.isoformat()}: "
                f"{len(obs.records)} visible record(s), {len(obs.memories)} memory item(s)."
            ),
            snapshot_seq=anchor.snapshot_seq,
            at_sim_time=anchor.as_of,
        ),
    ]
    if preloaded:
        turns.extend(
            build_preloaded_context_turns(
                len(turns),
                preloaded,
                snapshot_seq=anchor.snapshot_seq,
                at_sim_time=anchor.as_of,
            )
        )
    return turns


def build_preloaded_context_turns(
    start_index: int,
    preloaded: Sequence[PreloadedContextTurn],
    *,
    snapshot_seq: int,
    at_sim_time: datetime,
) -> tuple[TurnRecord, ...]:
    """Render Backward-Context prior Q&A turns strictly as ``env_returned`` (``loss_mask=0``)."""
    turns: list[TurnRecord] = []
    for offset, item in enumerate(preloaded):
        turns.append(
            TurnRecord(
                turn_index=start_index + offset,
                producer="env_returned",
                role="user",
                content_text=item.format_content(offset + 1),
                snapshot_seq=snapshot_seq,
                at_sim_time=at_sim_time,
            )
        )
    return tuple(turns)


def apply_reactive_response_sync(
    conn_factory: Callable[[], AbstractContextManager[psycopg.Connection[Any]]],
    *,
    session_id: str,
    anchor: TaskAnchor,
    step_index: int,
    current_seq: int,
    last_observation: ObservationEnvelope | None,
    response: ReactiveResponse,
    next_turn_index: int,
    branch: BranchScope | None,
    registry: DomainPackRegistry,
    memory_revocation_mode: MemoryRevocationMode,
    refresh_observation_on_write: bool,
) -> tuple[
    int,
    ObservationEnvelope | None,
    TurnRecord | None,
    RecordedReactiveEvent,
]:
    """Commit isolated reactive colleague writes under ``env-react:<session_id>:t<n>`` prefix.

    Strictly never touches Agent ``committed_command_ids`` or the frozen base company.
    """
    new_seq = current_seq
    obs = last_observation
    committed_cids: list[str] = []
    rejected_writes: list[dict[str, Any]] = []

    if response.branch_writes:
        if branch is None or not branch.is_isolated:
            raise UnsupportedBranchError(
                "ReactiveResponder branch_writes require an isolated BranchScope "
                "(frozen base companies are never mutated by reactive colleagues)"
            )
        with conn_factory() as conn:
            any_committed = False
            for w_idx, bwrite in enumerate(response.branch_writes):
                react_cid = make_reactive_command_id(session_id, step_index, w_idx)
                rcpt = execute_tool(
                    conn,
                    ToolCallRequest(
                        company_id=anchor.company_id,
                        command_id=react_cid,
                        worker_epoch=anchor.worker_epoch,
                        actor_id=bwrite.actor_id,
                        observed_seq=new_seq,
                        as_of=anchor.as_of,
                        tool_name=bwrite.tool_name,
                        arguments=dict(bwrite.arguments),
                    ),
                    registry=registry,
                    shell_profile=None,
                    branch=branch,
                    memory_revocation_mode=memory_revocation_mode,
                )
                if rcpt.status in ("committed", "scheduled") and rcpt.commit_seq is not None:
                    committed_cids.append(react_cid)
                    if rcpt.commit_seq > new_seq:
                        new_seq = rcpt.commit_seq
                    any_committed = True
                else:
                    rejected_writes.append(
                        {
                            "command_id": react_cid,
                            "tool_name": bwrite.tool_name,
                            "status": rcpt.status,
                            "error_code": rcpt.error_code,
                            "message": rcpt.message,
                        }
                    )
            if any_committed and refresh_observation_on_write:
                with conn.transaction():
                    conn.execute("SET LOCAL TRANSACTION READ ONLY")
                    obs = observe(
                        conn,
                        company_id=anchor.company_id,
                        principal_id=anchor.principal_id,
                        snapshot_seq=new_seq,
                        as_of=anchor.as_of,
                        policy_version=anchor.policy_version,
                        branch=branch,
                    )

    reply_turn: TurnRecord | None = None
    if response.reply_text is not None:
        reply_turn = TurnRecord(
            turn_index=next_turn_index,
            producer="env_returned",
            role="user",
            content_text=response.reply_text,
            snapshot_seq=new_seq,
            at_sim_time=anchor.as_of,
        )

    ev_meta: dict[str, Any] = {
        **response.metadata,
        "recorded_from_replay": response.recorded_from_replay,
    }
    if rejected_writes:
        ev_meta["rejected_writes"] = rejected_writes
    recorded = RecordedReactiveEvent(
        step_index=step_index,
        responder_actor_id=response.responder_actor_id,
        reply_text=response.reply_text,
        branch_writes=response.branch_writes,
        committed_command_ids=tuple(committed_cids),
        resulting_seq=new_seq,
        metadata=ev_meta,
    )
    return new_seq, obs, reply_turn, recorded


def bootstrap_session_sync(
    conn_factory: Callable[[], AbstractContextManager[psycopg.Connection[Any]]],
    *,
    anchor: TaskAnchor,
    branch: BranchScope | None,
    registry: DomainPackRegistry,
    shell_profile: ToolShellProfile | None,
    enable_retrieval_tools: bool,
    record_shown_receipts: bool,
) -> tuple[str, ActorIdentity, tuple[ToolShellSpec, ...], ObservationEnvelope]:
    """Run short READ ONLY bootstrap + initial ``observe()`` for ``LocalEnvSession.reset()``."""
    with conn_factory() as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            domain_pack_id, actor = load_session_bootstrap_cur(
                cur,
                company_id=anchor.company_id,
                principal_id=anchor.principal_id,
                branch=branch,
                snapshot_seq=anchor.snapshot_seq,
            )
            visible_tools = registry.list_visible_tools(
                domain_pack_id, actor, shell_profile=shell_profile
            )
            if enable_retrieval_tools:
                visible_tools = (
                    *visible_tools,
                    *list_session_retrieval_tools(shell_profile),
                )
            obs = observe(
                conn,
                company_id=anchor.company_id,
                principal_id=anchor.principal_id,
                snapshot_seq=anchor.snapshot_seq,
                as_of=anchor.as_of,
                policy_version=anchor.policy_version,
                branch=branch,
            )
        if record_shown_receipts:
            for rec in obs.records:
                record_shown_visibility_receipt(
                    conn,
                    company_id=anchor.company_id,
                    principal_id=anchor.principal_id,
                    entity_id=rec.entity_id,
                    version=rec.version,
                    at_sim_time=anchor.as_of,
                    commit_seq=rec.commit_seq,
                    branch=branch,
                )
    return domain_pack_id, actor, visible_tools, obs


def maybe_record_shown_receipt(
    conn: psycopg.Connection[Any],
    *,
    enabled: bool,
    anchor: TaskAnchor,
    receipt: ToolExecutionReceipt,
    branch: BranchScope | None,
) -> None:
    if (
        enabled
        and receipt.canonical_tool_name in ("read_record", "read_record_page")
        and receipt.status == "committed"
        and isinstance(receipt.result.get("entity_id"), str)
        and isinstance(receipt.result.get("version"), int)
        and isinstance(receipt.result.get("commit_seq"), int)
    ):
        record_shown_visibility_receipt(
            conn,
            company_id=anchor.company_id,
            principal_id=anchor.principal_id,
            entity_id=receipt.result["entity_id"],
            version=receipt.result["version"],
            at_sim_time=anchor.as_of,
            commit_seq=receipt.result["commit_seq"],
            branch=branch,
        )


def validate_session_limits(
    *,
    max_steps: int,
    wrap_up_hint_threshold: int | None,
    read_record_max_chars: int | None,
) -> None:
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("LocalEnvSession.max_steps must be an integer >= 1")
    if wrap_up_hint_threshold is not None and (
        type(wrap_up_hint_threshold) is not int or wrap_up_hint_threshold < 1
    ):
        raise ValueError("LocalEnvSession.wrap_up_hint_threshold must be an integer >= 1")
    if read_record_max_chars is not None and (
        type(read_record_max_chars) is not int or read_record_max_chars < 1
    ):
        raise ValueError("LocalEnvSession.read_record_max_chars must be an integer >= 1")


def apply_read_record_truncation(
    receipt: ToolExecutionReceipt,
    *,
    max_chars: int | None,
    shell_profile: ToolShellProfile | None = None,
    coverage_tracker: dict[tuple[str, int], ReadCoverage] | None = None,
) -> ToolExecutionReceipt:
    """Optionally cap ``read_record`` body length to enforce ``read_record_page`` pagination."""
    if (
        max_chars is None
        or receipt.canonical_tool_name != "read_record"
        or receipt.status != "committed"
    ):
        return receipt
    body = receipt.result.get("body_text")
    if not isinstance(body, str) or len(body) <= max_chars:
        return receipt
    total_chars = len(body)
    eid = str(receipt.result.get("entity_id", ""))
    ver = receipt.result.get("version")
    page_tool = "read_record_page"
    if shell_profile is not None:
        override = shell_profile.overrides.get("read_record_page")
        if override is not None:
            page_tool = override.exposed_name

    eff_scope = f"partial(0..{max_chars}/{total_chars})"
    if coverage_tracker is not None and eid and isinstance(ver, int):
        key = (eid, ver)
        prev = coverage_tracker.get(key)
        span = CharSpan(char_start=0, char_end=max_chars)
        spans = (*prev.spans, span) if prev is not None else (span,)
        merged = ReadCoverage(total_chars=total_chars, spans=spans)
        coverage_tracker[key] = merged
        eff_scope = merged.read_scope

    new_result = dict(receipt.result)
    new_result["body_text"] = body[:max_chars]
    snippet = new_result.get("summary_snippet")
    if isinstance(snippet, str) and len(snippet) > max_chars:
        new_result["summary_snippet"] = snippet[:max_chars]
    new_result["truncated"] = True
    new_result["total_chars"] = total_chars
    new_result["returned_chars"] = max_chars
    new_result["next_char_start"] = max_chars
    new_result["page_read_scope"] = f"partial(0..{max_chars}/{total_chars})"
    new_result["read_scope"] = eff_scope
    new_result["truncation_hint"] = (
        f"Body truncated to {max_chars} of {total_chars} chars. "
        f"Use {page_tool}(entity_id={eid!r}, char_start={max_chars}) "
        "or search_term to read later sections."
    )
    msg = f"{receipt.message} (truncated to {max_chars}/{total_chars} chars; use {page_tool})"
    return replace(receipt, message=msg, result=new_result)


def execute_agent_tool_sync(
    conn_factory: Callable[[], AbstractContextManager[psycopg.Connection[Any]]],
    *,
    req: ToolCallRequest,
    anchor: TaskAnchor,
    current_seq: int,
    last_observation: ObservationEnvelope | None,
    enable_retrieval_tools: bool,
    retriever: PgHybridRetriever | None,
    registry: DomainPackRegistry,
    shell_profile: ToolShellProfile | None,
    branch: BranchScope | None,
    memory_revocation_mode: MemoryRevocationMode,
    read_coverage: dict[tuple[str, int], ReadCoverage],
    record_shown_receipts: bool,
    refresh_observation_on_write: bool,
    read_record_max_chars: int | None = None,
) -> tuple[ToolExecutionReceipt, int, ObservationEnvelope | None, PgHybridRetriever | None]:
    """Execute one Agent tool call in a short-lived PG connection and return updated state."""
    eff_retriever = retriever
    with conn_factory() as conn:
        ret_receipt: ToolExecutionReceipt | None = None
        if enable_retrieval_tools:
            if eff_retriever is None:
                eff_retriever = PgHybridRetriever(allow_cache_write=False)
            ret_receipt = execute_session_retrieval_tool(
                conn,
                req,
                retriever=eff_retriever,
                shell_profile=shell_profile,
                branch=branch,
                coverage_tracker=read_coverage,
            )
        receipt = (
            ret_receipt
            if ret_receipt is not None
            else execute_tool(
                conn,
                req,
                registry=registry,
                shell_profile=shell_profile,
                branch=branch,
                memory_revocation_mode=memory_revocation_mode,
            )
        )
        receipt = apply_read_record_truncation(
            receipt,
            max_chars=read_record_max_chars,
            shell_profile=shell_profile,
            coverage_tracker=read_coverage,
        )
        new_seq = current_seq
        if (
            receipt.commit_seq is not None
            and receipt.status in ("committed", "scheduled")
            and receipt.commit_seq == new_seq + 1
        ):
            new_seq = receipt.commit_seq
        maybe_record_shown_receipt(
            conn,
            enabled=record_shown_receipts,
            anchor=anchor,
            receipt=receipt,
            branch=branch,
        )
        if (
            refresh_observation_on_write
            and receipt.commit_seq is not None
            and receipt.status in ("committed", "scheduled")
        ):
            with conn.transaction():
                conn.execute("SET LOCAL TRANSACTION READ ONLY")
                obs: ObservationEnvelope | None = observe(
                    conn,
                    company_id=anchor.company_id,
                    principal_id=anchor.principal_id,
                    snapshot_seq=new_seq,
                    as_of=anchor.as_of,
                    policy_version=anchor.policy_version,
                    branch=branch,
                )
        else:
            obs = last_observation
    return receipt, new_seq, obs, eff_retriever


def format_step_tool_content(
    receipt: ToolExecutionReceipt,
    *,
    response_formatter: Callable[[ToolExecutionReceipt], str] | None,
    step_idx: int,
    max_steps: int,
    wrap_up_hint_threshold: int | None,
) -> tuple[str, bool]:
    """Format a tool receipt turn and append optional ``<= threshold`` wrap-up notice."""
    formatted_text = (
        response_formatter(receipt)
        if response_formatter is not None
        else format_tool_receipt_text(receipt)
    )
    reached_max = step_idx >= max_steps
    remaining = max(0, max_steps - step_idx)
    if (
        wrap_up_hint_threshold is not None
        and not reached_max
        and 0 < remaining <= wrap_up_hint_threshold
    ):
        formatted_text = (
            f"{formatted_text}\n"
            f"[STEP BUDGET NOTICE] {remaining} step(s) remaining "
            f"(step {step_idx}/{max_steps}). Finish any final check now and "
            "provide your concise, grounded final response."
        )
    return formatted_text, reached_max


__all__ = [
    "DEFAULT_SYSTEM_INSTRUCTIONS",
    "INFRA_EXCEPTIONS",
    "REACTIVE_INFRA_EXCEPTIONS",
    "apply_reactive_response_sync",
    "apply_read_record_truncation",
    "bootstrap_session_sync",
    "build_audited_read_turns",
    "build_infra_error",
    "build_initial_turns",
    "build_parse_error_turns",
    "build_preloaded_context_turns",
    "build_terminate_without_response_turns",
    "env_error_verification",
    "execute_agent_tool_sync",
    "extract_full_inline_entity_ids",
    "extract_written_entity_ids",
    "format_static_prefix",
    "format_step_tool_content",
    "format_tool_receipt_text",
    "maybe_record_shown_receipt",
    "validate_session_limits",
]
