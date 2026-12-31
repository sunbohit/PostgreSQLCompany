"""Protocol error taxonomy, config & JSON serializers for OpenEnv / MCP RLVR Gym (TC-P2)."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import psycopg
import psycopg_pool

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import (
    CommandConflictError,
    CompanyNotWritableError,
    StaleEpochError,
    UnsupportedBranchError,
)
from pgcompany.contracts.observation import (
    AuthorizationUnavailableError,
    MemoryRevocationMode,
    ObservationEnvelope,
)
from pgcompany.contracts.retrieval import RetrievalResult
from pgcompany.contracts.tools import ToolExecutionReceipt, ToolShellSpec
from pgcompany.contracts.trajectory import ActionProposal, InfraErrorInfo, StepOutcome, WaitReason
from pgcompany.contracts.verification import StepMode, TaskAnchor, TaskContract, VerificationResult
from pgcompany.env_adapters.split_firewall import (
    CompanyNotFoundError,
    DecomposedRLVRReward,
    ServiceAccessMode,
    SplitProtectionError,
    SplitTagFirewall,
    TaskCatalog,
    parse_untrusted_anchor_payload,
)
from pgcompany.prompts import load_prompt_template

_DEFAULT_SYSTEM_INSTRUCTIONS: str = load_prompt_template("agents/actor_org_rules").raw_markdown

TRANSIENT_INFRA_ERRORS: tuple[type[BaseException], ...] = (
    psycopg.Error,
    psycopg_pool.PoolTimeout,
    psycopg_pool.PoolClosed,
    TimeoutError,
    OSError,
    ConnectionError,
    StaleEpochError,
    CompanyNotWritableError,
    CommandConflictError,
    AuthorizationUnavailableError,
    UnsupportedBranchError,
)


class GymProtocolError(Exception):
    """Typed protocol/lifecycle error mapped deterministically to HTTP & MCP JSON-RPC codes."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.details = dict(details) if details else {}
        super().__init__(message)

    def to_error_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error_code": self.error_code,
            "status_code": self.status_code,
            "message": str(self),
        }
        if self.details:
            payload["details"] = self.details
        return payload


@dataclass(frozen=True)
class EpisodeManagerConfig:
    """Configuration for ``AsyncRLVREpisodeManager``."""

    access_mode: ServiceAccessMode = "train_only"
    allow_eval_holdout: bool = False
    allow_inline_contracts: bool = False
    max_active_episodes: int = 256
    max_steps_per_episode: int = 32
    episode_ttl_seconds: float = 300.0
    reaper_interval_seconds: float = 15.0
    slot_truncate_threshold: int = 16
    pool_min_size: int = 4
    pool_max_size: int = 32
    pool_timeout_seconds: float = 10.0
    record_shown_receipts: bool = False
    refresh_observation_on_write: bool = True
    enable_retrieval_tools: bool = False
    expose_check_messages: bool = False
    max_pareto_groups: int = 10_000
    mcp_session_ttl_seconds: float = 600.0
    memory_revocation_mode: MemoryRevocationMode = "strict_revoke"
    system_instructions: str = _DEFAULT_SYSTEM_INSTRUCTIONS

    def __post_init__(self) -> None:
        if self.max_active_episodes < 1:
            raise ValueError("max_active_episodes must be >= 1")
        if self.max_steps_per_episode < 1:
            raise ValueError("max_steps_per_episode must be >= 1")
        if self.episode_ttl_seconds <= 0:
            raise ValueError("episode_ttl_seconds must be > 0")
        if self.reaper_interval_seconds <= 0:
            raise ValueError("reaper_interval_seconds must be > 0")
        if self.slot_truncate_threshold < 1:
            raise ValueError("slot_truncate_threshold must be >= 1")
        if self.max_pareto_groups < 1:
            raise ValueError("max_pareto_groups must be >= 1")
        if self.mcp_session_ttl_seconds <= 0:
            raise ValueError("mcp_session_ttl_seconds must be > 0")


def serialize_observation(obs: ObservationEnvelope | None) -> dict[str, Any] | None:
    """Serialize ``ObservationEnvelope`` into deterministic JSON-ready OpenEnv/MCP dict."""
    if obs is None:
        return None
    return {
        "company_id": str(obs.company_id),
        "principal_id": obs.principal_id,
        "snapshot_seq": obs.snapshot_seq,
        "as_of": obs.as_of.isoformat(),
        "policy_version": obs.policy_version,
        "truncated": obs.truncated,
        "records": [
            {
                "entity_id": r.entity_id,
                "version": r.version,
                "entity_type": r.entity_type,
                "title": r.title,
                "body_text": r.body_text,
                "summary_snippet": r.summary_snippet,
                "parent_entity_id": r.parent_entity_id,
                "parent_title": r.parent_title,
                "occurred_at": r.occurred_at.isoformat(),
                "available_at": r.available_at.isoformat(),
                "effective_time": r.effective_time.isoformat() if r.effective_time else None,
                "commit_seq": r.commit_seq,
                "actor_id": r.actor_id,
                "binary_sha256": r.binary_sha256,
                "metadata": dict(r.metadata),
                "attachments": [
                    {
                        "entity_id": att.entity_id,
                        "version": att.version,
                        "entity_type": att.entity_type,
                        "title": att.title,
                        "binary_sha256": att.binary_sha256,
                    }
                    for att in r.attachments
                ],
            }
            for r in obs.records
        ],
        "memories": [
            {
                "memory_id": str(m.memory_id),
                "memory_kind": m.memory_kind,
                "content_text": m.content_text,
                "confidence": m.confidence,
                "observed_seq": m.observed_seq,
                "observed_at": m.observed_at.isoformat(),
                "source_entity_refs": list(m.source_entity_refs),
                "metadata": dict(m.metadata),
            }
            for m in obs.memories
        ],
    }


def serialize_tool_spec(spec: ToolShellSpec) -> dict[str, Any]:
    return {
        "name": spec.exposed_name,
        "description": spec.description,
        "inputSchema": spec.parameters_schema,
    }


def serialize_receipt(receipt: ToolExecutionReceipt | None) -> dict[str, Any] | None:
    if receipt is None:
        return None
    return {
        "company_id": str(receipt.company_id),
        "command_id": receipt.command_id,
        "tool_name": receipt.exposed_tool_name,
        "canonical_tool_name": receipt.canonical_tool_name,
        "status": receipt.status,
        "commit_seq": receipt.commit_seq,
        "error_code": receipt.error_code,
        "message": receipt.message,
        "result": dict(receipt.result),
        "replayed": receipt.replayed,
    }


def serialize_infra_error(infra: InfraErrorInfo | None) -> dict[str, Any] | None:
    if infra is None:
        return None
    return {
        "error_type": infra.error_type,
        "message": infra.message,
        "retryable": infra.retryable,
    }


def parse_action_proposal(raw: Mapping[str, Any]) -> ActionProposal:
    """Strictly parse OpenEnv/MCP JSON action payload, preserving ``token_ids`` & ``logprobs``."""
    raw_kind = raw.get("proposal_kind") or raw.get("kind")
    if raw_kind is None:
        if raw.get("tool_name"):
            raw_kind = "tool_call"
        elif raw.get("wait_reason"):
            raw_kind = "wait"
        elif "content_text" in raw or "final_response" in raw:
            raw_kind = "final_response"
        else:
            raise GymProtocolError(
                400,
                "INVALID_REQUEST",
                "Action payload requires proposal_kind ('tool_call', 'final_response', or 'wait')",
            )

    token_ids: tuple[int, ...] | None = None
    if raw.get("token_ids") is not None:
        raw_tids = raw["token_ids"]
        if not isinstance(raw_tids, list) or any(type(x) is not int for x in raw_tids):
            raise GymProtocolError(400, "INVALID_REQUEST", "token_ids must be a list of integers")
        token_ids = tuple(raw_tids)

    logprobs: tuple[float, ...] | None = None
    if raw.get("logprobs") is not None:
        raw_lps = raw["logprobs"]
        if not isinstance(raw_lps, list) or any(
            type(x) not in (int, float) or not math.isfinite(float(x)) for x in raw_lps
        ):
            raise GymProtocolError(
                400, "INVALID_REQUEST", "logprobs must be a list of finite numbers"
            )
        logprobs = tuple(float(x) for x in raw_lps)

    if token_ids is not None and logprobs is not None and len(token_ids) != len(logprobs):
        raise GymProtocolError(
            400,
            "INVALID_REQUEST",
            f"token_ids length ({len(token_ids)}) != logprobs length ({len(logprobs)})",
        )

    content_text = str(raw.get("content_text", raw.get("final_response", "")))
    if raw_kind == "tool_call":
        tname = raw.get("tool_name")
        if not isinstance(tname, str) or not tname.strip():
            raise GymProtocolError(400, "INVALID_REQUEST", "tool_call requires non-empty tool_name")
        args = raw.get("arguments", {})
        if not isinstance(args, Mapping):
            raise GymProtocolError(400, "INVALID_REQUEST", "tool_call arguments must be an object")
        cmd_id = raw.get("command_id")
        if cmd_id is not None and (not isinstance(cmd_id, str) or not cmd_id.strip()):
            raise GymProtocolError(400, "INVALID_REQUEST", "command_id must be a non-empty string")
        return ActionProposal.tool_call(
            tname.strip(),
            dict(args),
            command_id=cmd_id,
            content_text=content_text,
            token_ids=token_ids,
            logprobs=logprobs,
        )
    if raw_kind == "final_response":
        return ActionProposal.final_response(
            content_text,
            token_ids=token_ids,
            logprobs=logprobs,
        )
    if raw_kind == "wait":
        w_reason = raw.get("wait_reason")
        if w_reason not in ("waiting_dependency", "no_actionable_work", "need_clarification"):
            raise GymProtocolError(
                400,
                "INVALID_REQUEST",
                f"wait action requires valid wait_reason, got {w_reason!r}",
            )
        typed_reason: WaitReason = w_reason
        return ActionProposal.wait(
            typed_reason,
            content_text=content_text,
            token_ids=token_ids,
            logprobs=logprobs,
        )
    raise GymProtocolError(
        400,
        "INVALID_REQUEST",
        f"Unsupported proposal_kind={raw_kind!r}; expected 'tool_call', 'final_response', 'wait'",
    )


def build_env_error_verify_payload(
    *,
    episode_id: str,
    task_id: str,
    infra_error: InfraErrorInfo | None,
) -> dict[str, Any]:
    """Always emit ``reward=None`` & ``execution_status='env_error'`` on infra failure."""
    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "task_validity": "undetermined",
        "execution_status": "env_error",
        "outcome_passed": None,
        "outcome_score": None,
        "reward": None,
        "infra_error": serialize_infra_error(infra_error),
        "checks": [],
    }


def build_episode_state_payload(
    *,
    episode_id: str,
    task_id: str | None,
    domain_pack: str,
    split_tag: str,
    step_count: int,
    current_seq: int,
    done: bool,
    closed: bool,
    had_infra_error: bool,
    last_infra_error: InfraErrorInfo | None,
    prefix_sha256: str,
    slot_id: int,
    branch_id: str | None,
    turns: tuple[Any, ...],
    created_at_iso: str,
    last_activity_mono: float,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "domain_pack": domain_pack,
        "split_tag": split_tag,
        "step_mode": "frozen_company",
        "step_count": step_count,
        "current_seq": current_seq,
        "done": done,
        "closed": closed,
        "had_infra_error": had_infra_error,
        "infra_error": serialize_infra_error(last_infra_error),
        "prefix_sha256": prefix_sha256,
        "slot_id": slot_id,
        "branch_id": branch_id,
        "turn_count": len(turns),
        "turns_summary": [
            {
                "turn_index": t.turn_index,
                "producer": t.producer,
                "role": t.role,
                "tool_name": t.tool_name,
                "has_token_ids": t.token_ids is not None,
                "has_logprobs": t.logprobs is not None,
            }
            for t in turns
        ],
        "created_at": created_at_iso,
        "idle_seconds": round(time.monotonic() - last_activity_mono, 3),
    }


def validate_step_mode(raw_mode: object) -> StepMode:
    if raw_mode == "reactive_sim":
        raise GymProtocolError(
            400,
            "UNSUPPORTED_STEP_MODE",
            "step_mode='reactive_sim' is not implemented in Path A RLVR Gym; "
            "only deterministic 'frozen_company' is supported (silent downgrade forbidden).",
        )
    if raw_mode != "frozen_company":
        raise GymProtocolError(
            400,
            "INVALID_REQUEST",
            f"Unsupported step_mode={raw_mode!r}; expected 'frozen_company'",
        )
    return "frozen_company"


def resolve_reset_spec(
    payload: Mapping[str, Any],
    *,
    catalog: TaskCatalog,
    firewall: SplitTagFirewall,
    allow_inline_contracts: bool,
) -> tuple[TaskAnchor, TaskContract | None, str, str | None, bool]:
    """Validate reset payload, step_mode, TaskCatalog lookup, and request-level split_tag."""
    if "step_mode" in payload and payload["step_mode"] is not None:
        validate_step_mode(payload["step_mode"])

    auto_verify = bool(payload.get("auto_verify_on_done", False))
    task_id_raw = payload.get("task_id")
    if task_id_raw is not None:
        if not isinstance(task_id_raw, str) or not task_id_raw.strip():
            raise GymProtocolError(400, "INVALID_REQUEST", "task_id must be a non-empty string")
        entry = catalog.get(task_id_raw.strip())
        if entry is None:
            raise GymProtocolError(
                404,
                "TASK_NOT_FOUND",
                f"Task {task_id_raw!r} is not registered in server TaskCatalog",
            )
        contract = entry.contract
        validate_step_mode(contract.anchor.step_mode)
        if "split_tag" in payload and payload["split_tag"] is not None:
            firewall.assert_split_allowed(
                payload["split_tag"],
                task_id=contract.task_id,
                company_id=contract.anchor.company_id,
            )
        firewall.assert_split_allowed(
            contract.anchor.split_tag,
            task_id=contract.task_id,
            company_id=contract.anchor.company_id,
        )
        return contract.anchor, contract, entry.domain_pack, contract.task_id, auto_verify

    if "contract" in payload and payload["contract"] is not None:
        if not allow_inline_contracts:
            raise GymProtocolError(
                403,
                "INLINE_CONTRACT_FORBIDDEN",
                "Inline TaskContract submission is disabled on this server; "
                "register tasks server-side in TaskCatalog and reference by task_id.",
            )
        raw_c = payload["contract"]
        if not isinstance(raw_c, Mapping):
            raise GymProtocolError(400, "INVALID_REQUEST", "contract must be a JSON object")
        raw_a = raw_c.get("anchor")
        if not isinstance(raw_a, Mapping):
            raise GymProtocolError(400, "INVALID_REQUEST", "contract.anchor must be an object")
        validate_step_mode(raw_a.get("step_mode", "frozen_company"))
        anchor = parse_untrusted_anchor_payload(
            raw_a, firewall=firewall, task_id=str(raw_c.get("task_id", ""))
        )
        patched_c = dict(raw_c)
        patched_c["anchor"] = anchor.to_dict()
        contract = TaskContract.from_dict(patched_c)
        return contract.anchor, contract, "", contract.task_id, auto_verify

    if "anchor" in payload and payload["anchor"] is not None:
        raw_a = payload["anchor"]
        if not isinstance(raw_a, Mapping):
            raise GymProtocolError(400, "INVALID_REQUEST", "anchor must be a JSON object")
        validate_step_mode(raw_a.get("step_mode", "frozen_company"))
        anchor = parse_untrusted_anchor_payload(raw_a, firewall=firewall)
        return anchor, None, "", None, auto_verify

    raise GymProtocolError(
        400,
        "INVALID_REQUEST",
        "reset requires 'task_id' (or 'anchor'/'contract' when enabled)",
    )


def build_reset_response_payload(
    *,
    episode_id: str,
    obs: ObservationEnvelope,
    task_id: str | None,
    contract: TaskContract | None,
    domain_pack: str,
    anchor: TaskAnchor,
    branch: BranchScope,
    prefix_sha256: str,
    system_prompt: str,
    visible_tools: tuple[ToolShellSpec, ...],
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "observation": serialize_observation(obs),
        "reward": None,
        "done": False,
        "execution_status": "in_progress",
        "infra_error": None,
        "metadata": {
            "task_id": task_id,
            "prompt": contract.prompt if contract is not None else None,
            "domain_pack": domain_pack,
            "split_tag": anchor.split_tag,
            "step_mode": "frozen_company",
            "prefix_sha256": prefix_sha256,
            "system_prompt": system_prompt,
            "visible_tools": [serialize_tool_spec(t) for t in visible_tools],
            "slot_id": branch.slot_id,
            "branch_id": branch.branch_id,
            "snapshot_seq": anchor.snapshot_seq,
            "as_of": anchor.as_of.isoformat(),
            "counterfactual_group_id": (
                contract.counterfactual_group_id if contract is not None else None
            ),
            "pair_polarity": contract.pair_polarity if contract is not None else None,
        },
    }


def build_search_response_payload(
    *,
    episode_id: str,
    snapshot_seq: int,
    result: RetrievalResult,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "snapshot_seq": snapshot_seq,
        "truncated": result.truncated,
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
            for h in result.hits
        ],
    }


def build_step_infra_error_payload(
    *,
    episode_id: str,
    step_index: int,
    current_seq: int,
    prefix_sha256: str,
    infra: InfraErrorInfo,
    token_ids_recorded: int,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "step_index": step_index,
        "observation": None,
        "receipt": None,
        "reward": None,
        "done": True,
        "execution_status": "env_error",
        "infra_error": serialize_infra_error(infra),
        "metadata": {
            "current_seq": current_seq,
            "prefix_sha256": prefix_sha256,
            "token_ids_recorded": token_ids_recorded,
        },
    }


def build_step_response_payload(
    *,
    episode_id: str,
    outcome: StepOutcome,
    reward_dict: dict[str, Any] | None,
    exec_status: str,
    current_seq: int,
    prefix_sha256: str,
    turn_count: int,
    token_ids_recorded: int,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "step_index": outcome.step_index,
        "observation": serialize_observation(outcome.observation),
        "receipt": serialize_receipt(outcome.receipt),
        "reward": reward_dict,
        "done": outcome.done,
        "execution_status": exec_status,
        "infra_error": serialize_infra_error(outcome.infra_error),
        "metadata": {
            "current_seq": current_seq,
            "prefix_sha256": prefix_sha256,
            "turn_count": turn_count,
            "token_ids_recorded": token_ids_recorded,
        },
    }


def build_verify_response_payload(
    *,
    episode_id: str,
    task_id: str,
    ver: VerificationResult,
    decomposed: DecomposedRLVRReward | None,
    last_infra_error: InfraErrorInfo | None,
    expose_check_messages: bool = False,
) -> dict[str, Any]:
    checks_out = (
        [c.to_dict() for c in ver.checks]
        if expose_check_messages
        else [
            {"check_id": c.check_id, "category": c.category, "passed": c.passed} for c in ver.checks
        ]
    )
    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "task_validity": ver.task_validity,
        "execution_status": ver.execution_status,
        "outcome_passed": ver.outcome_passed,
        "outcome_score": ver.outcome_score,
        "reward": decomposed.to_dict() if decomposed is not None else None,
        "infra_error": serialize_infra_error(last_infra_error),
        "checks": checks_out,
    }


def build_closed_tombstone(
    *,
    episode_id: str,
    task_id: str | None,
    domain_pack: str,
    split_tag: str,
    step_count: int,
    current_seq: int,
    reason: str,
    had_infra_error: bool,
    slot_id: int,
    branch_id: str | None,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "domain_pack": domain_pack,
        "split_tag": split_tag,
        "step_count": step_count,
        "current_seq": current_seq,
        "done": True,
        "closed": True,
        "close_reason": reason,
        "had_infra_error": had_infra_error,
        "slot_id": slot_id,
        "branch_id": branch_id,
    }


def validate_batch_reset_items(
    items: Sequence[Mapping[str, Any]],
    *,
    catalog: TaskCatalog,
    firewall: SplitTagFirewall,
    allow_inline_contracts: bool,
) -> list[tuple[TaskAnchor, TaskContract | None, str | None]]:
    """Atomically validate step_mode & request-level split_tag for every item in a batch."""
    parsed_specs: list[tuple[TaskAnchor, TaskContract | None, str | None]] = []
    violations: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise GymProtocolError(400, "INVALID_REQUEST", f"items[{idx}] must be an object")
        try:
            anchor, contract, _pack, tid, _av = resolve_reset_spec(
                item,
                catalog=catalog,
                firewall=firewall,
                allow_inline_contracts=allow_inline_contracts,
            )
            parsed_specs.append((anchor, contract, tid))
        except SplitProtectionError as exc:
            violations.append(
                {
                    "index": idx,
                    "task_id": exc.task_id or item.get("task_id"),
                    "requested_split": exc.requested_split,
                    "authoritative_split": exc.authoritative_split,
                    "reason": str(exc),
                }
            )
    if violations:
        raise SplitProtectionError(
            f"Batch reset rejected atomically: {len(violations)} of {len(items)} item(s) "
            f"violated split_tag firewall under mode={firewall.access_mode!r}",
            access_mode=firewall.access_mode,
            blocked_items=tuple(violations),
        )
    return parsed_specs


def resolve_manifest_contracts(
    catalog: TaskCatalog,
    firewall: SplitTagFirewall,
    task_ids: Sequence[str] | None,
) -> list[TaskContract]:
    """Select contracts for manifest export (raising 404 on unknown explicit task_id)."""
    if task_ids is not None:
        contracts: list[TaskContract] = []
        for tid in task_ids:
            entry = catalog.get(tid)
            if entry is None:
                raise GymProtocolError(404, "TASK_NOT_FOUND", f"Unknown task_id {tid!r}")
            contracts.append(entry.contract)
        return contracts
    return [
        e.contract
        for e in catalog.all_entries()
        if e.contract.anchor.split_tag in firewall.allowed_splits
        and e.contract.anchor.split_tag != "eval_holdout"
    ]


def translate_reset_exception(exc: Exception, *, stage: str = "reset") -> GymProtocolError | None:
    """Map DB/company exceptions during reset into typed HTTP status codes."""
    if isinstance(exc, CompanyNotFoundError):
        return GymProtocolError(404, "COMPANY_NOT_FOUND", str(exc), details={"retryable": False})
    if isinstance(exc, CompanyNotWritableError):
        return GymProtocolError(409, "COMPANY_NOT_WRITABLE", str(exc), details={"retryable": False})
    if isinstance(exc, TRANSIENT_INFRA_ERRORS):
        return GymProtocolError(
            503,
            "INFRA_ERROR",
            f"Infrastructure error during {stage} ({type(exc).__name__}): {exc}",
            details={"execution_status": "env_error", "reward": None, "retryable": True},
        )
    return None


def build_server_aggregate_state(
    *,
    access_mode: str,
    active_episodes: int,
    inflight_resets: int,
    max_active_episodes: int,
    closed_episodes_tracked: int,
    reaped_episodes: int,
    registered_tasks: int,
    slot_active_counts: list[int],
    slot_dirty_counts: list[int],
    slot_pending_release_counts: list[int],
) -> dict[str, Any]:
    return {
        "access_mode": access_mode,
        "active_episodes": active_episodes,
        "inflight_resets": inflight_resets,
        "max_active_episodes": max_active_episodes,
        "closed_episodes_tracked": closed_episodes_tracked,
        "reaped_episodes": reaped_episodes,
        "registered_tasks": registered_tasks,
        "slot_active_counts": slot_active_counts,
        "slot_dirty_counts": slot_dirty_counts,
        "slot_pending_release_counts": slot_pending_release_counts,
    }


__all__ = [
    "TRANSIENT_INFRA_ERRORS",
    "EpisodeManagerConfig",
    "GymProtocolError",
    "build_closed_tombstone",
    "build_env_error_verify_payload",
    "build_episode_state_payload",
    "build_reset_response_payload",
    "build_search_response_payload",
    "build_server_aggregate_state",
    "build_step_infra_error_payload",
    "build_step_response_payload",
    "build_verify_response_payload",
    "parse_action_proposal",
    "resolve_manifest_contracts",
    "resolve_reset_spec",
    "serialize_infra_error",
    "serialize_observation",
    "serialize_receipt",
    "serialize_tool_spec",
    "translate_reset_exception",
    "validate_batch_reset_items",
    "validate_step_mode",
]
