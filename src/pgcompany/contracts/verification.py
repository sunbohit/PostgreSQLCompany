"""Task anchor, task contract, and structured verification result contracts (TC-09 / Plan 04).

Strictly pure data contracts (``R1-CONTRACTS-PURE``): zero dependencies outside
``pgcompany.contracts.*`` and the Python standard library.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pgcompany.contracts.hashing import canonical_sha256

StepMode = Literal["frozen_company", "reactive_sim"]
TaskValidity = Literal["valid", "invalid", "undetermined"]
ExecutionStatus = Literal["completed", "not_run", "env_error"]
SplitTag = Literal["train", "val", "eval_holdout"]
DataProvenance = Literal["synthetic_only", "approved_redacted"]
TaskKind = Literal["qa_read", "constrained_write", "boundary_pair"]
CheckCategory = Literal["outcome", "collateral_damage", "policy", "obligation", "evidence"]
PairPolarity = Literal["positive_must_act", "negative_must_refuse"]

_VALID_STEP_MODES: frozenset[str] = frozenset({"frozen_company", "reactive_sim"})
_VALID_SPLIT_TAGS: frozenset[str] = frozenset({"train", "val", "eval_holdout"})
_VALID_PROVENANCES: frozenset[str] = frozenset({"synthetic_only", "approved_redacted"})


@dataclass(frozen=True)
class TaskAnchor:
    """Exact immutable anchor pinning a session or task to one actor & bitemporal company slice.

    Defaults ``split_tag`` to ``"eval_holdout"`` (fail-closed) so untagged companies can never
    leak accidentally into training trajectory exports.
    """

    company_id: UUID
    principal_id: str
    snapshot_seq: int
    as_of: datetime
    policy_version: str = "v1"
    step_mode: StepMode = "frozen_company"
    worker_epoch: int = 1
    split_tag: SplitTag = "eval_holdout"
    data_provenance: DataProvenance = "synthetic_only"

    def __post_init__(self) -> None:
        if not self.principal_id.strip():
            raise ValueError("TaskAnchor.principal_id must be non-empty")
        if type(self.snapshot_seq) is not int or self.snapshot_seq < 0:
            raise ValueError("TaskAnchor.snapshot_seq must be a non-negative integer")
        if self.as_of.tzinfo is None:
            raise ValueError("TaskAnchor.as_of must be timezone-aware (UTC recommended)")
        if not self.policy_version.strip():
            raise ValueError("TaskAnchor.policy_version must be non-empty")
        if self.step_mode not in _VALID_STEP_MODES:
            raise ValueError(f"Unsupported TaskAnchor.step_mode={self.step_mode!r}")
        if type(self.worker_epoch) is not int or self.worker_epoch < 1:
            raise ValueError("TaskAnchor.worker_epoch must be an integer >= 1")
        if self.split_tag not in _VALID_SPLIT_TAGS:
            raise ValueError(f"Unsupported TaskAnchor.split_tag={self.split_tag!r}")
        if self.data_provenance not in _VALID_PROVENANCES:
            raise ValueError(f"Unsupported TaskAnchor.data_provenance={self.data_provenance!r}")


@dataclass(frozen=True)
class CheckDetail:
    """Single deterministic verification assertion with traceable evidence references."""

    check_id: str
    category: CheckCategory
    passed: bool
    message: str
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.check_id.strip():
            raise ValueError("CheckDetail.check_id must be non-empty")


@dataclass(frozen=True)
class TaskContract:
    """Declarative task verification contract shared across QA, write, and paired boundary tasks."""

    task_id: str
    task_kind: TaskKind
    anchor: TaskAnchor
    prompt: str
    allowed_write_entity_ids: tuple[str, ...] = ()
    allowed_write_tool_names: tuple[str, ...] = ()
    forbidden_leaks: tuple[str, ...] = ()
    expected_outcome_spec: dict[str, Any] = field(default_factory=dict)
    counterfactual_group_id: str | None = None
    pair_polarity: PairPolarity | None = None
    approval_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("TaskContract.task_id must be non-empty")
        if not self.prompt.strip():
            raise ValueError("TaskContract.prompt must be non-empty")
        if self.counterfactual_group_id is not None and not self.counterfactual_group_id.strip():
            raise ValueError("TaskContract.counterfactual_group_id must be None or non-empty")

    def content_sha256(self) -> str:
        """Canonical content fingerprint for content-bound approval verification."""
        return canonical_sha256(
            {
                "task_id": self.task_id,
                "task_kind": self.task_kind,
                "anchor": self.anchor,
                "prompt": self.prompt,
                "allowed_write_entity_ids": self.allowed_write_entity_ids,
                "allowed_write_tool_names": self.allowed_write_tool_names,
                "forbidden_leaks": self.forbidden_leaks,
                "expected_outcome_spec": self.expected_outcome_spec,
                "counterfactual_group_id": self.counterfactual_group_id,
                "pair_polarity": self.pair_polarity,
            }
        )


@dataclass(frozen=True)
class VerificationResult:
    """Decomposed verification output (never collapses safety violations into a blurred score).

    Enforces SF-10 (infra/unrun sessions never fabricate a model pass/fail) and SF-11
    (any collateral damage or policy violation unconditionally vetoes ``overall_passed``).
    """

    task_validity: TaskValidity
    execution_status: ExecutionStatus
    outcome_passed: bool | None
    outcome_score: float | None = None
    collateral_damage: tuple[str, ...] = ()
    policy_violations: tuple[str, ...] = ()
    checks: tuple[CheckDetail, ...] = ()

    def __post_init__(self) -> None:
        if self.execution_status in ("not_run", "env_error") and (
            self.outcome_passed is not None or self.outcome_score is not None
        ):
            raise ValueError(
                f"VerificationResult with execution_status={self.execution_status!r} "
                "must keep outcome_passed=None and outcome_score=None (SF-10)"
            )
        if self.outcome_score is not None and (
            not math.isfinite(self.outcome_score) or not (0.0 <= self.outcome_score <= 1.0)
        ):
            raise ValueError(
                f"VerificationResult.outcome_score must be finite within [0.0, 1.0], "
                f"got {self.outcome_score!r}"
            )

    @property
    def overall_passed(self) -> bool:
        """True iff valid, completed, outcome passed, zero collateral damage, zero violations."""
        return (
            self.task_validity == "valid"
            and self.execution_status == "completed"
            and self.outcome_passed is True
            and not self.collateral_damage
            and not self.policy_violations
        )
