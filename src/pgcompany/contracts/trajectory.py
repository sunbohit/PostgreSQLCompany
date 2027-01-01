"""Action proposal, step outcome, trajectory record, and holdout export guard (TC-09 / Plan 04).

Enforces:
- Explicit, unambiguous ``producer`` tagging on every turn
  (``system_prompt`` / ``agent_generated`` / ``env_returned``) so future post-training
  pipelines derive exact token-level ``loss_mask`` without guesswork.
- Hard structural separation between ``StepOutcome.infra_error`` (DB/fencing/infra fault)
  and business tool rejections (``receipt.status == "rejected"``).
- Unconditional ``HoldoutContaminationError`` barrier preventing any ``eval_holdout`` company
  from ever entering training exports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pgcompany.contracts.observation import ObservationEnvelope
from pgcompany.contracts.tools import ToolExecutionReceipt
from pgcompany.contracts.verification import (
    DataProvenance,
    SplitTag,
    TaskAnchor,
    VerificationResult,
)

MessageProducer = Literal["system_prompt", "agent_generated", "env_returned"]
TurnRole = Literal["system", "assistant", "tool", "user"]
ProposalKind = Literal["tool_call", "final_response", "wait"]
WaitReason = Literal[
    "waiting_dependency",
    "need_clarification",
    "window_exhausted",
    "no_actionable_work",
]

_VALID_PRODUCERS: frozenset[str] = frozenset({"system_prompt", "agent_generated", "env_returned"})
_VALID_PROPOSAL_KINDS: frozenset[str] = frozenset({"tool_call", "final_response", "wait"})
_VALID_WAIT_REASONS: frozenset[str] = frozenset(
    {
        "waiting_dependency",
        "need_clarification",
        "window_exhausted",
        "no_actionable_work",
    }
)


class HoldoutContaminationError(Exception):
    """Raised unconditionally when attempting to export an ``eval_holdout`` trajectory to train."""

    def __init__(self, trajectory_id: str, company_id: UUID) -> None:
        self.trajectory_id = trajectory_id
        self.company_id = company_id
        super().__init__(
            f"Holdout contamination blocked: trajectory {trajectory_id!r} "
            f"(company_id={company_id}) belongs to split_tag='eval_holdout' and cannot be exported "
            "for training."
        )


@dataclass(frozen=True)
class InfraErrorInfo:
    """Infrastructure/DB/fencing failure metadata — strictly distinct from business rejections."""

    error_type: str
    message: str
    retryable: bool = True

    def __post_init__(self) -> None:
        if not self.error_type.strip():
            raise ValueError("InfraErrorInfo.error_type must be non-empty")


@dataclass(frozen=True)
class ActionProposal:
    """Single Agent turn proposal submitted to ``EnvSession.step()``.

    ``token_ids`` and ``logprobs`` remain ``None`` in Phase 1 (zero-overhead RLVR passthrough).
    """

    proposal_kind: ProposalKind
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    command_id: str | None = None
    content_text: str = ""
    wait_reason: WaitReason | None = None
    token_ids: tuple[int, ...] | None = None
    logprobs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.proposal_kind not in _VALID_PROPOSAL_KINDS:
            raise ValueError(f"Unsupported proposal_kind={self.proposal_kind!r}")
        if self.proposal_kind == "tool_call":
            if not self.tool_name or not self.tool_name.strip():
                raise ValueError("ActionProposal(proposal_kind='tool_call') requires tool_name")
            if self.wait_reason is not None:
                raise ValueError("tool_call proposal must not set wait_reason")
        elif self.proposal_kind == "final_response":
            if self.tool_name is not None:
                raise ValueError("final_response proposal must not set tool_name")
            if self.wait_reason is not None:
                raise ValueError("final_response proposal must not set wait_reason")
        elif self.proposal_kind == "wait":
            if self.tool_name is not None:
                raise ValueError("wait proposal must not set tool_name")
            if self.wait_reason not in _VALID_WAIT_REASONS:
                raise ValueError(
                    f"wait proposal requires valid wait_reason, got {self.wait_reason!r}"
                )
        if self.command_id is not None:
            stripped_cid = self.command_id.strip()
            if not stripped_cid:
                raise ValueError("ActionProposal.command_id must be None or non-empty")
            if stripped_cid.lower().startswith("env-react:"):
                raise ValueError(
                    "ActionProposal.command_id cannot use reserved reactive prefix 'env-react:'"
                )
        if (
            self.token_ids is not None
            and self.logprobs is not None
            and len(self.token_ids) != len(self.logprobs)
        ):
            raise ValueError("ActionProposal.token_ids and logprobs must have equal length")

    @classmethod
    def tool_call(
        cls,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        command_id: str | None = None,
        content_text: str = "",
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> ActionProposal:
        return cls(
            proposal_kind="tool_call",
            tool_name=tool_name,
            arguments=dict(arguments) if arguments is not None else {},
            command_id=command_id,
            content_text=content_text,
            token_ids=token_ids,
            logprobs=logprobs,
        )

    @classmethod
    def final_response(
        cls,
        content_text: str,
        *,
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> ActionProposal:
        return cls(
            proposal_kind="final_response",
            content_text=content_text,
            token_ids=token_ids,
            logprobs=logprobs,
        )

    @classmethod
    def wait(
        cls,
        reason: WaitReason,
        content_text: str = "",
        *,
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> ActionProposal:
        return cls(
            proposal_kind="wait",
            wait_reason=reason,
            content_text=content_text,
            token_ids=token_ids,
            logprobs=logprobs,
        )


@dataclass(frozen=True)
class TurnRecord:
    """Single immutable conversation/tool turn with unambiguous ``producer`` ownership."""

    turn_index: int
    producer: MessageProducer
    role: TurnRole
    content_text: str
    tool_name: str | None = None
    tool_arguments: dict[str, Any] | None = None
    tool_receipt: ToolExecutionReceipt | None = None
    infra_error: InfraErrorInfo | None = None
    snapshot_seq: int | None = None
    at_sim_time: datetime | None = None
    token_ids: tuple[int, ...] | None = None
    logprobs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if type(self.turn_index) is not int or self.turn_index < 0:
            raise ValueError("TurnRecord.turn_index must be a non-negative integer")
        if self.producer not in _VALID_PRODUCERS:
            raise ValueError(f"Unsupported TurnRecord.producer={self.producer!r}")
        if self.at_sim_time is not None and self.at_sim_time.tzinfo is None:
            raise ValueError("TurnRecord.at_sim_time must be timezone-aware")

        if self.producer == "system_prompt":
            if self.role != "system":
                raise ValueError("system_prompt turn must have role='system'")
            if self.tool_receipt is not None or self.infra_error is not None:
                raise ValueError("system_prompt turn cannot carry tool_receipt or infra_error")
            if self.token_ids is not None or self.logprobs is not None:
                raise ValueError("system_prompt turn must not carry trainable token_ids/logprobs")
        elif self.producer == "agent_generated":
            if self.role != "assistant":
                raise ValueError("agent_generated turn must have role='assistant'")
            if self.tool_receipt is not None or self.infra_error is not None:
                raise ValueError("agent_generated turn cannot carry env receipt or infra_error")
            if (
                self.token_ids is not None
                and self.logprobs is not None
                and len(self.token_ids) != len(self.logprobs)
            ):
                raise ValueError("TurnRecord.token_ids and logprobs must have equal length")
        elif self.producer == "env_returned":
            if self.role not in ("tool", "user"):
                raise ValueError("env_returned turn must have role in ('tool', 'user')")
            if self.token_ids is not None or self.logprobs is not None:
                raise ValueError("env_returned turn must not carry trainable token_ids/logprobs")
            if self.infra_error is not None and self.tool_receipt is not None:
                raise ValueError("env_returned turn cannot set both infra_error and tool_receipt")


@dataclass(frozen=True)
class StepOutcome:
    """Result of one ``EnvSession.step()`` invocation.

    Physically enforces that ``infra_error`` and business ``receipt`` are mutually exclusive,
    so infrastructure/DB failures can never masquerade as ``receipt.status == "rejected"``.
    """

    step_index: int
    receipt: ToolExecutionReceipt | None
    observation: ObservationEnvelope | None
    done: bool
    infra_error: InfraErrorInfo | None = None
    emitted_turns: tuple[TurnRecord, ...] = ()

    def __post_init__(self) -> None:
        if type(self.step_index) is not int or self.step_index < 1:
            raise ValueError("StepOutcome.step_index must be an integer >= 1")
        if self.infra_error is not None and self.receipt is not None:
            raise ValueError(
                "StepOutcome cannot carry both infra_error and tool receipt "
                "(infra errors must never be disguised as business rejections)"
            )

    @property
    def is_infra_error(self) -> bool:
        return self.infra_error is not None

    @property
    def is_business_rejection(self) -> bool:
        return (
            self.infra_error is None
            and self.receipt is not None
            and self.receipt.status == "rejected"
        )


@dataclass(frozen=True)
class SessionStateSnapshot:
    """Immutable view of an ``EnvSession`` episode passed into deterministic verifiers."""

    session_id: str
    anchor: TaskAnchor
    domain_pack: str
    current_seq: int
    prefix_sha256: str
    turns: tuple[TurnRecord, ...]
    committed_command_ids: tuple[str, ...]
    committed_write_tools: tuple[str, ...]
    written_entity_ids: tuple[str, ...]
    final_response: str | None
    final_wait_reason: str | None
    had_infra_error: bool
    last_infra_error: InfraErrorInfo | None
    canonical_tool_calls: tuple[tuple[str, dict[str, Any]], ...] = ()
    observed_inline_entity_ids: tuple[str, ...] = ()
    reactive_events: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class TrajectoryRecord:
    """Canonical multi-turn trajectory contract shared by simulation, eval, and Path A export."""

    trajectory_id: str
    company_id: UUID
    domain_pack: str
    split_tag: SplitTag
    data_provenance: DataProvenance
    task_id: str
    counterfactual_group_id: str | None
    anchor: TaskAnchor
    prefix_sha256: str
    turns: tuple[TurnRecord, ...]
    verification: VerificationResult
    reactive_events: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not self.trajectory_id.strip():
            raise ValueError("TrajectoryRecord.trajectory_id must be non-empty")
        if not self.domain_pack.strip():
            raise ValueError("TrajectoryRecord.domain_pack must be non-empty")
        if not self.task_id.strip():
            raise ValueError("TrajectoryRecord.task_id must be non-empty")
        if not self.prefix_sha256.strip():
            raise ValueError("TrajectoryRecord.prefix_sha256 must be non-empty")
        if self.company_id != self.anchor.company_id:
            raise ValueError("TrajectoryRecord.company_id must match anchor.company_id")
        if self.split_tag != self.anchor.split_tag:
            raise ValueError(
                f"TrajectoryRecord.split_tag={self.split_tag!r} must match "
                f"anchor.split_tag={self.anchor.split_tag!r} (anti-smuggling invariant)"
            )
        if self.data_provenance != self.anchor.data_provenance:
            raise ValueError("TrajectoryRecord.data_provenance must match anchor.data_provenance")
        for expected_idx, turn in enumerate(self.turns):
            if turn.turn_index != expected_idx:
                raise ValueError(
                    f"TrajectoryRecord.turns[{expected_idx}] has non-sequential "
                    f"turn_index={turn.turn_index}"
                )


def compute_turn_loss_mask(turns: Sequence[TurnRecord]) -> tuple[bool, ...]:
    """Derive exact turn-level RL/SFT loss mask (``True`` ONLY for ``agent_generated`` turns).

    Guarantees that ``system_prompt``, initial observations, Backward-Context preloaded turns,
    tool receipts, and reactive colleague/environment replies all receive ``loss_mask == False``.
    """
    return tuple(turn.producer == "agent_generated" for turn in turns)


def assert_training_export_allowed(
    record: TrajectoryRecord,
    *,
    allow_val: bool = False,
) -> None:
    """Hard anti-contamination guard blocking ``eval_holdout`` from any training export."""
    if record.split_tag == "eval_holdout" or record.anchor.split_tag == "eval_holdout":
        raise HoldoutContaminationError(record.trajectory_id, record.company_id)
    if record.split_tag == "val" and not allow_val:
        raise ValueError(
            f"Trajectory {record.trajectory_id!r} has split_tag='val'; pass allow_val=True "
            "explicitly to export validation splits."
        )


def export_trajectory_for_training(
    record: TrajectoryRecord,
    *,
    allow_val: bool = False,
    require_clean_execution: bool = True,
    require_overall_passed: bool = False,
) -> dict[str, Any]:
    """Serialize a ``TrajectoryRecord`` into a post-training-ready dict with explicit loss mask.

    Always raises ``HoldoutContaminationError`` on ``split_tag == "eval_holdout"``.
    """
    assert_training_export_allowed(record, allow_val=allow_val)

    if require_clean_execution and record.verification.execution_status != "completed":
        raise ValueError(
            f"Trajectory {record.trajectory_id!r} has execution_status="
            f"{record.verification.execution_status!r} and cannot be exported as a clean sample"
        )
    if require_overall_passed and not record.verification.overall_passed:
        raise ValueError(
            f"Trajectory {record.trajectory_id!r} did not pass overall verification "
            "(outcome_passed/zero collateral_damage/zero policy_violations)"
        )

    messages: list[dict[str, Any]] = []
    loss_mask: list[bool] = []
    for turn in record.turns:
        is_agent = turn.producer == "agent_generated"
        loss_mask.append(is_agent)
        messages.append(
            {
                "turn_index": turn.turn_index,
                "producer": turn.producer,
                "role": turn.role,
                "trainable": is_agent,
                "content_text": turn.content_text,
                "tool_name": turn.tool_name,
                "tool_arguments": turn.tool_arguments,
                "tool_status": turn.tool_receipt.status if turn.tool_receipt else None,
                "tool_error_code": turn.tool_receipt.error_code if turn.tool_receipt else None,
                "tool_result": (
                    dict(turn.tool_receipt.result) if turn.tool_receipt is not None else None
                ),
                "token_ids": list(turn.token_ids) if turn.token_ids is not None else None,
                "logprobs": list(turn.logprobs) if turn.logprobs is not None else None,
            }
        )

    return {
        "trajectory_id": record.trajectory_id,
        "company_id": str(record.company_id),
        "domain_pack": record.domain_pack,
        "split_tag": record.split_tag,
        "data_provenance": record.data_provenance,
        "task_id": record.task_id,
        "counterfactual_group_id": record.counterfactual_group_id,
        "prefix_sha256": record.prefix_sha256,
        "anchor": {
            "principal_id": record.anchor.principal_id,
            "snapshot_seq": record.anchor.snapshot_seq,
            "as_of": record.anchor.as_of.isoformat(),
            "policy_version": record.anchor.policy_version,
            "step_mode": record.anchor.step_mode,
        },
        "loss_mask": loss_mask,
        "messages": messages,
        "verification": {
            "task_validity": record.verification.task_validity,
            "execution_status": record.verification.execution_status,
            "outcome_passed": record.verification.outcome_passed,
            "outcome_score": record.verification.outcome_score,
            "overall_passed": record.verification.overall_passed,
            "collateral_damage": list(record.verification.collateral_damage),
            "policy_violations": list(record.verification.policy_violations),
        },
    }


def export_batch_for_training(
    records: Sequence[TrajectoryRecord],
    *,
    allow_val: bool = False,
    require_clean_execution: bool = True,
    require_overall_passed: bool = False,
) -> list[dict[str, Any]]:
    """Atomically validate all records (blocking any ``eval_holdout``) before exporting a batch."""
    for rec in records:
        assert_training_export_allowed(rec, allow_val=allow_val)
    return [
        export_trajectory_for_training(
            rec,
            allow_val=allow_val,
            require_clean_execution=require_clean_execution,
            require_overall_passed=require_overall_passed,
        )
        for rec in records
    ]
