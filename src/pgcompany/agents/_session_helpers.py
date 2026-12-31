"""Pure formatting and receipt helpers shared by ``LocalEnvSession``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

import psycopg

from pgcompany.contracts.hashing import canonical_json_bytes, canonical_sha256
from pgcompany.contracts.kernel import (
    CommandConflictError,
    CompanyNotWritableError,
    StaleEpochError,
    UnsupportedBranchError,
)
from pgcompany.contracts.observation import AuthorizationUnavailableError
from pgcompany.contracts.tools import ActorIdentity, ToolExecutionReceipt, ToolShellSpec
from pgcompany.contracts.trajectory import TurnRecord
from pgcompany.contracts.verification import CheckDetail, VerificationResult
from pgcompany.prompts import load_prompt_template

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


__all__ = [
    "DEFAULT_SYSTEM_INSTRUCTIONS",
    "INFRA_EXCEPTIONS",
    "build_audited_read_turns",
    "build_parse_error_turns",
    "build_terminate_without_response_turns",
    "env_error_verification",
    "extract_written_entity_ids",
    "format_static_prefix",
    "format_tool_receipt_text",
]
