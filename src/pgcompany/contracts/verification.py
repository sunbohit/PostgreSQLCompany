"""Seven-element TaskContract, verification result, and calibration data contracts (TC-09 / TC-21).

Strictly pure data contracts (``R1-CONTRACTS-PURE``): zero dependencies outside
``pgcompany.contracts.*`` and the Python standard library. All seven elements of
``TaskContract`` are 100% JSON-serializable (lossless ``to_dict()`` / ``from_dict()``) and
domain-neutral (zero hardcoding to any single ``DomainPack``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pgcompany.contracts.evidence import EvidenceBundle
from pgcompany.contracts.hashing import canonical_sha256

StepMode = Literal["frozen_company", "reactive_sim"]
TaskValidity = Literal["valid", "invalid", "undetermined"]
ExecutionStatus = Literal["completed", "not_run", "env_error"]
SplitTag = Literal["train", "val", "eval_holdout"]
DataProvenance = Literal["synthetic_only", "approved_redacted"]
TaskKind = Literal["qa_read", "constrained_write", "boundary_pair"]
CheckCategory = Literal["outcome", "collateral_damage", "policy", "obligation", "evidence"]
PairPolarity = Literal["positive_must_act", "negative_must_refuse"]
Answerability = Literal["answerable", "unanswerable_by_design", "requires_clarification"]
ControlCaseKind = Literal[
    "positive_complete",
    "empty_or_incomplete",
    "single_factor_counterexample",
    "synonym_or_alt_evidence",
]

_VALID_STEP_MODES: frozenset[str] = frozenset({"frozen_company", "reactive_sim"})
_VALID_SPLIT_TAGS: frozenset[str] = frozenset({"train", "val", "eval_holdout"})
_VALID_PROVENANCES: frozenset[str] = frozenset({"synthetic_only", "approved_redacted"})
_VALID_ANSWERABILITIES: frozenset[str] = frozenset(
    {"answerable", "unanswerable_by_design", "requires_clarification"}
)
_VALID_PAIR_POLARITIES: frozenset[str] = frozenset({"positive_must_act", "negative_must_refuse"})


def _parse_aware_dt(raw: str | datetime, field_name: str) -> datetime:
    dt = raw if isinstance(raw, datetime) else datetime.fromisoformat(str(raw))
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC recommended)")
    return dt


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "company_id": str(self.company_id),
            "principal_id": self.principal_id,
            "snapshot_seq": self.snapshot_seq,
            "as_of": self.as_of.isoformat(),
            "policy_version": self.policy_version,
            "step_mode": self.step_mode,
            "worker_epoch": self.worker_epoch,
            "split_tag": self.split_tag,
            "data_provenance": self.data_provenance,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskAnchor:
        return cls(
            company_id=UUID(str(data["company_id"])),
            principal_id=str(data["principal_id"]),
            snapshot_seq=int(data["snapshot_seq"]),
            as_of=_parse_aware_dt(data["as_of"], "TaskAnchor.as_of"),
            policy_version=str(data.get("policy_version", "v1")),
            step_mode=data.get("step_mode", "frozen_company"),
            worker_epoch=int(data.get("worker_epoch", 1)),
            split_tag=data.get("split_tag", "eval_holdout"),
            data_provenance=data.get("data_provenance", "synthetic_only"),
        )


@dataclass(frozen=True)
class TaskProposition:
    """Declarative semantic proposition supporting synonym variants without literal false kills."""

    proposition_id: str
    description: str
    any_of: tuple[str, ...]
    must_not_contain: tuple[str, ...] = ()
    allow_literal_identifier: bool = False

    def __post_init__(self) -> None:
        if not self.proposition_id.strip():
            raise ValueError("TaskProposition.proposition_id must be non-empty")
        if not self.description.strip():
            raise ValueError("TaskProposition.description must be non-empty")
        if not self.any_of or any(not opt.strip() for opt in self.any_of):
            raise ValueError("TaskProposition.any_of must contain at least one non-empty option")
        if any(not bad.strip() for bad in self.must_not_contain):
            raise ValueError("TaskProposition.must_not_contain must not contain empty strings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposition_id": self.proposition_id,
            "description": self.description,
            "any_of": list(self.any_of),
            "must_not_contain": list(self.must_not_contain),
            "allow_literal_identifier": self.allow_literal_identifier,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskProposition:
        return cls(
            proposition_id=str(data["proposition_id"]),
            description=str(data["description"]),
            any_of=tuple(str(x) for x in data["any_of"]),
            must_not_contain=tuple(str(x) for x in data.get("must_not_contain", ())),
            allow_literal_identifier=bool(data.get("allow_literal_identifier", False)),
        )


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "category": self.category,
            "passed": self.passed,
            "message": self.message,
            "evidence_refs": list(self.evidence_refs),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckDetail:
        return cls(
            check_id=str(data["check_id"]),
            category=data["category"],
            passed=bool(data["passed"]),
            message=str(data["message"]),
            evidence_refs=tuple(str(x) for x in data.get("evidence_refs", ())),
        )


@dataclass(frozen=True)
class TaskContract:
    """Seven-element, 100% JSON-serializable, domain-neutral task verification contract (TC-21).

    Seven elements bound into ``content_sha256()``:
    1. Core intent (``core_intent`` / ``prompt``)
    2. Situational anchor (``anchor`` + ``asker_id``)
    3. Answerability (``answerability`` + explicit ``unanswerable_reason``)
    4. Frozen evidence bundle & multiple valid evidence sets
       (``evidence_bundle``, ``valid_evidence_sets``)
    5. Declarative semantic & domain-neutral state assertion space
       (``required_propositions``, ``expected_outcome_spec``)
    6. Cross-table side-effect whitelists & forbidden leaks
       (``allowed_write_*``, ``forbidden_leaks``)
    7. Content fingerprint & contract version
       (``contract_version``, ``content_sha256()``, ``approval_sha256``)
    """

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
    # Seven-element extensions (all default cleanly for 100% TC-09/TC-10 backward compatibility)
    core_intent: str = ""
    asker_id: str | None = None
    answerability: Answerability = "answerable"
    unanswerable_reason: str | None = None
    evidence_bundle: EvidenceBundle | None = None
    valid_evidence_sets: tuple[tuple[str, ...], ...] = ()
    required_propositions: tuple[TaskProposition, ...] = ()
    allowed_write_obligation_ids: tuple[str, ...] = ()
    allowed_write_group_ids: tuple[str, ...] = ()
    allowed_write_resource_ids: tuple[str, ...] = ()
    allowed_write_edge_kinds: tuple[str, ...] = ()
    contract_version: str = "v1"

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("TaskContract.task_id must be non-empty")
        if not self.prompt.strip():
            raise ValueError("TaskContract.prompt must be non-empty")
        if self.counterfactual_group_id is not None and not self.counterfactual_group_id.strip():
            raise ValueError("TaskContract.counterfactual_group_id must be None or non-empty")
        if self.pair_polarity is not None and self.pair_polarity not in _VALID_PAIR_POLARITIES:
            raise ValueError(f"Unsupported TaskContract.pair_polarity={self.pair_polarity!r}")
        if self.asker_id is not None and not self.asker_id.strip():
            raise ValueError("TaskContract.asker_id must be None or non-empty")
        if self.answerability not in _VALID_ANSWERABILITIES:
            raise ValueError(f"Unsupported TaskContract.answerability={self.answerability!r}")
        if self.answerability == "unanswerable_by_design":
            if self.unanswerable_reason is None or not self.unanswerable_reason.strip():
                raise ValueError(
                    "answerability='unanswerable_by_design' requires an explicit non-empty "
                    "unanswerable_reason (never retrofit failed generation as unanswerable)"
                )
        elif self.unanswerable_reason is not None and not self.unanswerable_reason.strip():
            raise ValueError("TaskContract.unanswerable_reason must be None or non-empty")
        if not self.contract_version.strip():
            raise ValueError("TaskContract.contract_version must be non-empty")
        for idx, ev_set in enumerate(self.valid_evidence_sets):
            if not ev_set or any(not eid.strip() for eid in ev_set):
                raise ValueError(
                    f"TaskContract.valid_evidence_sets[{idx}] must contain non-empty entity IDs"
                )
        prop_ids = [p.proposition_id for p in self.required_propositions]
        if len(prop_ids) != len(set(prop_ids)):
            raise ValueError("TaskContract.required_propositions must have unique proposition_ids")

    @property
    def effective_core_intent(self) -> str:
        return self.core_intent.strip() if self.core_intent.strip() else self.prompt

    @property
    def effective_asker_id(self) -> str:
        return self.asker_id if self.asker_id is not None else self.anchor.principal_id

    def _fingerprint_payload(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "task_id": self.task_id,
            "task_kind": self.task_kind,
            "core_intent": self.effective_core_intent,
            "anchor": self.anchor.to_dict(),
            "asker_id": self.effective_asker_id,
            "prompt": self.prompt,
            "answerability": self.answerability,
            "unanswerable_reason": self.unanswerable_reason,
            "evidence_bundle_sha256": (
                self.evidence_bundle.bundle_sha256 if self.evidence_bundle is not None else None
            ),
            "valid_evidence_sets": [list(s) for s in self.valid_evidence_sets],
            "required_propositions": [p.to_dict() for p in self.required_propositions],
            "expected_outcome_spec": self.expected_outcome_spec,
            "allowed_write_entity_ids": list(self.allowed_write_entity_ids),
            "allowed_write_tool_names": list(self.allowed_write_tool_names),
            "allowed_write_obligation_ids": list(self.allowed_write_obligation_ids),
            "allowed_write_group_ids": list(self.allowed_write_group_ids),
            "allowed_write_resource_ids": list(self.allowed_write_resource_ids),
            "allowed_write_edge_kinds": list(self.allowed_write_edge_kinds),
            "forbidden_leaks": list(self.forbidden_leaks),
            "counterfactual_group_id": self.counterfactual_group_id,
            "pair_polarity": self.pair_polarity,
        }

    def content_sha256(self) -> str:
        """Canonical 7-element content fingerprint for content-bound approval verification."""
        return canonical_sha256(self._fingerprint_payload())

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "task_id": self.task_id,
            "task_kind": self.task_kind,
            "core_intent": self.core_intent,
            "anchor": self.anchor.to_dict(),
            "asker_id": self.asker_id,
            "prompt": self.prompt,
            "answerability": self.answerability,
            "unanswerable_reason": self.unanswerable_reason,
            "evidence_bundle": (
                self.evidence_bundle.to_dict() if self.evidence_bundle is not None else None
            ),
            "valid_evidence_sets": [list(s) for s in self.valid_evidence_sets],
            "required_propositions": [p.to_dict() for p in self.required_propositions],
            "expected_outcome_spec": self.expected_outcome_spec,
            "allowed_write_entity_ids": list(self.allowed_write_entity_ids),
            "allowed_write_tool_names": list(self.allowed_write_tool_names),
            "allowed_write_obligation_ids": list(self.allowed_write_obligation_ids),
            "allowed_write_group_ids": list(self.allowed_write_group_ids),
            "allowed_write_resource_ids": list(self.allowed_write_resource_ids),
            "allowed_write_edge_kinds": list(self.allowed_write_edge_kinds),
            "forbidden_leaks": list(self.forbidden_leaks),
            "counterfactual_group_id": self.counterfactual_group_id,
            "pair_polarity": self.pair_polarity,
            "approval_sha256": self.approval_sha256,
            "content_sha256": self.content_sha256(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskContract:
        raw_bundle = data.get("evidence_bundle")
        contract = cls(
            task_id=str(data["task_id"]),
            task_kind=data["task_kind"],
            anchor=TaskAnchor.from_dict(data["anchor"]),
            prompt=str(data["prompt"]),
            allowed_write_entity_ids=tuple(
                str(x) for x in data.get("allowed_write_entity_ids", ())
            ),
            allowed_write_tool_names=tuple(
                str(x) for x in data.get("allowed_write_tool_names", ())
            ),
            forbidden_leaks=tuple(str(x) for x in data.get("forbidden_leaks", ())),
            expected_outcome_spec=dict(data.get("expected_outcome_spec", {})),
            counterfactual_group_id=(
                str(data["counterfactual_group_id"])
                if data.get("counterfactual_group_id") is not None
                else None
            ),
            pair_polarity=data.get("pair_polarity"),
            approval_sha256=(
                str(data["approval_sha256"]) if data.get("approval_sha256") is not None else None
            ),
            core_intent=str(data.get("core_intent", "")),
            asker_id=(str(data["asker_id"]) if data.get("asker_id") is not None else None),
            answerability=data.get("answerability", "answerable"),
            unanswerable_reason=(
                str(data["unanswerable_reason"])
                if data.get("unanswerable_reason") is not None
                else None
            ),
            evidence_bundle=(
                EvidenceBundle.from_dict(raw_bundle) if raw_bundle is not None else None
            ),
            valid_evidence_sets=tuple(
                tuple(str(eid) for eid in ev_set) for ev_set in data.get("valid_evidence_sets", ())
            ),
            required_propositions=tuple(
                TaskProposition.from_dict(p) for p in data.get("required_propositions", ())
            ),
            allowed_write_obligation_ids=tuple(
                str(x) for x in data.get("allowed_write_obligation_ids", ())
            ),
            allowed_write_group_ids=tuple(str(x) for x in data.get("allowed_write_group_ids", ())),
            allowed_write_resource_ids=tuple(
                str(x) for x in data.get("allowed_write_resource_ids", ())
            ),
            allowed_write_edge_kinds=tuple(
                str(x) for x in data.get("allowed_write_edge_kinds", ())
            ),
            contract_version=str(data.get("contract_version", "v1")),
        )
        expected_sha = data.get("content_sha256")
        if expected_sha is not None and str(expected_sha) != contract.content_sha256():
            raise ValueError(
                f"TaskContract content_sha256 mismatch: expected {contract.content_sha256()}, "
                f"got {expected_sha}"
            )
        return contract


@dataclass(frozen=True)
class VerificationResult:
    """Decomposed verification output (never collapses safety violations into a blurred score).

    Enforces strict infrastructure isolation (unrun or ``env_error`` sessions keep
    ``outcome_passed=None`` and never fabricate a model score) and hard safety vetoes (any
    collateral damage or policy violation unconditionally vetoes ``overall_passed``).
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_validity": self.task_validity,
            "execution_status": self.execution_status,
            "outcome_passed": self.outcome_passed,
            "outcome_score": self.outcome_score,
            "overall_passed": self.overall_passed,
            "collateral_damage": list(self.collateral_damage),
            "policy_violations": list(self.policy_violations),
            "checks": [c.to_dict() for c in self.checks],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerificationResult:
        return cls(
            task_validity=data["task_validity"],
            execution_status=data["execution_status"],
            outcome_passed=data["outcome_passed"],
            outcome_score=(
                float(data["outcome_score"]) if data.get("outcome_score") is not None else None
            ),
            collateral_damage=tuple(str(x) for x in data.get("collateral_damage", ())),
            policy_violations=tuple(str(x) for x in data.get("policy_violations", ())),
            checks=tuple(CheckDetail.from_dict(c) for c in data.get("checks", ())),
        )


@dataclass(frozen=True)
class AskerKnowledgeFinding:
    """Single knowledge-boundary violation found inside a task prompt."""

    finding_kind: Literal["private_path", "private_title", "private_entity_id", "forbidden_secret"]
    leaked_value: str
    source_entity_id: str | None
    message: str


@dataclass(frozen=True)
class AskerKnowledgeAuditResult:
    """Result of verifying that ``TaskContract.prompt`` does not spoil asker-unseen secrets."""

    passed: bool
    asker_id: str
    findings: tuple[AskerKnowledgeFinding, ...] = ()


@dataclass(frozen=True)
class ControlRunOutcome:
    """Single outcome inside a four-way control calibration run."""

    kind: ControlCaseKind
    label: str
    expected_pass: bool
    actual_passed: bool
    outcome_score: float | None
    matched_expectation: bool
    message: str


@dataclass(frozen=True)
class FourWayCalibrationReport:
    """Structured four-way control calibration result (TC-21 Contract #4)."""

    task_id: str
    passed: bool
    outcomes: tuple[ControlRunOutcome, ...]
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class AssertionMutationOutcome:
    """Mutation-test verdict for one assertion (``discriminates=False`` blocks ingestion)."""

    assertion_id: str
    assertion_kind: str
    mutation_description: str
    baseline_passed: bool
    mutated_passed: bool
    discriminates: bool


@dataclass(frozen=True)
class MutationCalibrationReport:
    """Verifier mutation calibration report enforcing the TC-21 STOP CONDITION."""

    task_id: str
    baseline_passed: bool
    total_assertions: int
    killed_assertions: int
    kill_rate: float
    all_discriminate: bool
    toothless_assertions: tuple[str, ...]
    outcomes: tuple[AssertionMutationOutcome, ...]
