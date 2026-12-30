"""Pure contracts for Dual-Lens Enterprise Inspector & Restricted Director (TC-18 / Plan 11).

Strictly lives in ``pgcompany.contracts`` (zero internal dependencies outside ``contracts``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from pgcompany.contracts.bootstrap import CompanyCapacityReport, SpecValidationResult
from pgcompany.contracts.observation import ObservationEnvelope
from pgcompany.contracts.retrieval import RetrievalResult

# ---------------------------------------------------------------------------
# Director error hierarchy & canonical machine-readable codes
# ---------------------------------------------------------------------------

ERR_DIRECTOR_IMPERSONATION = "DIRECTOR_FORBIDDEN_IMPERSONATION"
ERR_DIRECTOR_HISTORY_MUTATION = "DIRECTOR_FORBIDDEN_HISTORY_MUTATION"
ERR_DIRECTOR_RULE_RELAXATION = "DIRECTOR_FORBIDDEN_RULE_RELAXATION"
ERR_DIRECTOR_TERMINAL_READONLY = "DIRECTOR_TERMINAL_READONLY"
ERR_DIRECTOR_PHASE_MISMATCH = "DIRECTOR_PHASE_MISMATCH"
ERR_DIRECTOR_LAUNCH_GATE_DENIED = "DIRECTOR_LAUNCH_GATE_DENIED"


class DirectorPermissionError(PermissionError):
    """Fail-closed permission error enforcing 3-stage Director boundaries & redlines."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        lifecycle_state: str | None = None,
    ) -> None:
        self.error_code = error_code
        self.lifecycle_state = lifecycle_state
        super().__init__(message)


# ---------------------------------------------------------------------------
# Dual-Lens Enterprise Inspector contracts (Plan 11 Layer 1)
# ---------------------------------------------------------------------------

VisibilityGapReason = Literal[
    "VISIBLE",
    "NOT_FOUND",
    "NOT_YET_COMMITTED",
    "NOT_YET_AVAILABLE",
    "SUPERSEDED_OR_DELETED",
    "ACL_DENIED",
    "BRANCH_TOMBSTONED",
]

RevocationKind = Literal[
    "actor_not_found",
    "actor_departed",
    "group_membership_removed",
    "entity_acl_shrunk",
    "never_authorized",
]

TimelineEntryKind = Literal[
    "entity_version",
    "entity_edge",
    "obligation",
    "resource_reservation",
    "event",
    "control_intervention",
]


@dataclass(frozen=True)
class RevocationEvidence:
    """Deterministic causal explanation for an ``ACL_DENIED`` visibility gap."""

    revocation_kind: RevocationKind
    detail: str
    group_id: str | None = None
    last_visible_version: int | None = None
    revoked_at_seq: int | None = None
    revoked_at_time: datetime | None = None


@dataclass(frozen=True)
class VisibilityGapReport:
    """Deterministic dual-lens diff answering why ``principal_id`` can/cannot see ``entity_id``."""

    company_id: UUID
    principal_id: str
    entity_id: str
    snapshot_seq: int
    as_of: datetime
    reason: VisibilityGapReason
    explanation: str
    effective_version: int | None = None
    effective_commit_seq: int | None = None
    effective_available_at: datetime | None = None
    earliest_commit_seq: int | None = None
    earliest_available_at: datetime | None = None
    seconds_until_available: float | None = None
    is_deleted: bool = False
    superseded_by_version: int | None = None
    superseded_by_visible: bool | None = None
    principal_token_ids: tuple[int, ...] = ()
    entity_acl_token_ids: tuple[int, ...] = ()
    matched_token_ids: tuple[int, ...] = ()
    matched_token_keys: tuple[str, ...] = ()
    revocation_evidence: RevocationEvidence | None = None


@dataclass(frozen=True)
class CausalTimelineEntry:
    """One chronological fact along an entity's or obligation's authoritative causal timeline."""

    entry_kind: TimelineEntryKind
    commit_seq: int
    at_time: datetime
    actor_id: str | None
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CausalTimelineReport:
    """Read-only causal-audit lens timeline for one ``entity_id`` or ``obligation_id``."""

    company_id: UUID
    target_kind: Literal["entity", "obligation"]
    target_id: str
    entries: tuple[CausalTimelineEntry, ...]
    truncated: bool = False
    lens: Literal["causal_audit"] = "causal_audit"


@dataclass(frozen=True)
class PrincipalSliceReport:
    """Read-only principal-slice lens combining ``observe()`` and optional hybrid retrieval."""

    company_id: UUID
    principal_id: str
    snapshot_seq: int
    as_of: datetime
    observation: ObservationEnvelope
    retrieval: RetrievalResult | None = None
    bm25_seq: int = 0
    embed_seq: int = 0
    lens: Literal["principal_slice"] = "principal_slice"


@dataclass(frozen=True)
class ArtifactSlicePreview:
    """Verified byte/character slice preview from authoritative ``entity_versions`` + CAS."""

    company_id: UUID
    entity_id: str
    version: int
    entity_type: str
    title: str
    content_sha256: str
    total_chars: int
    slice_start: int
    slice_end: int
    text_slice: str
    binary_sha256: str | None = None
    blob_byte_size: int | None = None
    blob_mime_type: str | None = None
    blob_storage_uri: str | None = None
    blob_sha256_verified: bool | None = None


@dataclass(frozen=True)
class ControlInterventionRecord:
    """Immutable audit row read from ``control_interventions``."""

    intervention_id: UUID
    company_id: UUID
    operator_or_rule: str
    lifecycle_phase: Literal["design", "running", "repair"]
    observed_seq: int
    at_sim_time: datetime
    reason: str
    target_refs: tuple[str, ...]
    change: dict[str, Any]
    expected_effect: str
    created_at: datetime


# ---------------------------------------------------------------------------
# Restricted Director contracts (3-stage lifecycle + 5-step diagnosis + controls)
# ---------------------------------------------------------------------------

DirectorLifecyclePhase = Literal["design", "running", "terminal"]

BlockageCategory = Literal[
    "healthy",
    "infeasible_constraints",
    "information_or_acl_gap",
    "capacity_or_approval_bottleneck",
    "reasonable_wait",
    "actor_stall_or_model_fault",
]

SuppressionReason = Literal["within_deadband", "cooldown_active"]


class _StrictOpsModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class LaunchGatePolicy(_StrictOpsModel):
    """Design-phase launch gate criteria (Chapter 11: explicit human confirmation + capacity)."""

    require_human_confirmation: bool = True
    max_company_load_ratio: float = Field(default=1.25, gt=0.0, le=10.0)
    max_overloaded_actor_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    allow_overloaded_override: bool = False


class SelectionControlPolicy(_StrictOpsModel):
    """Deadband, cooldown & bounded-step guardrails for selection-weight adjustments."""

    deadband: float = Field(default=0.05, ge=0.0, le=1.0)
    cooldown_minutes: float = Field(default=120.0, ge=0.0, le=43_200.0)
    max_weight_delta: float = Field(default=0.25, gt=0.0, le=1.0)
    min_weight: float = Field(default=0.25, gt=0.0, le=1.0)
    max_weight: float = Field(default=2.0, ge=1.0, le=5.0)


class DiagnosisThresholds(_StrictOpsModel):
    """Deterministic thresholds driving the 5-step blockage diagnostic engine."""

    approval_queue_bottleneck_count: int = Field(default=2, ge=1, le=100)
    overload_ratio_threshold: float = Field(default=1.2, gt=0.0, le=10.0)
    stall_rejection_threshold: int = Field(default=3, ge=1, le=100)
    stall_idle_hours: float = Field(default=4.0, gt=0.0, le=720.0)
    external_wait_grace_hours: float = Field(default=48.0, gt=0.0, le=720.0)


@dataclass(frozen=True)
class LaunchGateReport:
    """Deterministic Design-phase readiness evaluation (ZERO DB mutations)."""

    approved: bool
    human_confirmed: bool
    spec_validation: SpecValidationResult
    capacity_report: CompanyCapacityReport | None
    blocking_reasons: tuple[str, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ObligationDiagnosis:
    """Five-step diagnostic verdict for one open/waiting obligation."""

    obligation_id: str
    owner_id: str
    requester_id: str
    source_entity_id: str
    obligation_kind: str
    state: str
    due_at: datetime | None
    category: BlockageCategory
    matched_step: int | None
    should_intervene: bool
    summary: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FiveStepDiagnosisReport:
    """Complete read-only 5-step blockage diagnosis report for a company at ``(seq, as_of)``."""

    company_id: UUID
    lifecycle_state: str
    director_phase: DirectorLifecyclePhase
    snapshot_seq: int
    sim_clock: datetime
    overall_category: BlockageCategory
    should_intervene: bool
    step_counts: dict[int, int]
    obligation_diagnoses: tuple[ObligationDiagnosis, ...]
    recommended_interventions: tuple[str, ...]


@dataclass(frozen=True)
class InterventionResult:
    """Result of an authorized Director control-plane intervention or deadband/cooldown hold."""

    company_id: UUID
    applied: bool
    intervention_id: UUID | None
    commit_seq: int | None
    command_id: str | None
    replayed: bool = False
    suppression_reason: SuppressionReason | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CounterfactualABPair:
    """Unbiased A/B pair forked from the exact same frozen snapshot (0 B CAS copy)."""

    parent_company_id: UUID
    fork_snapshot_seq: int
    control_company_id: UUID
    treatment_company_id: UUID
    treatment_intervention: InterventionResult | None
    shared_blob_count: int
    shared_blob_bytes: int


def classify_director_phase(lifecycle_state: str) -> DirectorLifecyclePhase:
    """Map ``companies.lifecycle_state`` onto the 3 strict Director lifecycle phases."""
    if lifecycle_state in ("design", "initializing"):
        return "design"
    if lifecycle_state in ("running", "paused"):
        return "running"
    if lifecycle_state in ("stopped", "finished", "archived"):
        return "terminal"
    raise ValueError(f"Unknown company lifecycle_state={lifecycle_state!r}")


__all__ = [
    "ERR_DIRECTOR_HISTORY_MUTATION",
    "ERR_DIRECTOR_IMPERSONATION",
    "ERR_DIRECTOR_LAUNCH_GATE_DENIED",
    "ERR_DIRECTOR_PHASE_MISMATCH",
    "ERR_DIRECTOR_RULE_RELAXATION",
    "ERR_DIRECTOR_TERMINAL_READONLY",
    "ArtifactSlicePreview",
    "BlockageCategory",
    "CausalTimelineEntry",
    "CausalTimelineReport",
    "ControlInterventionRecord",
    "CounterfactualABPair",
    "DiagnosisThresholds",
    "DirectorLifecyclePhase",
    "DirectorPermissionError",
    "FiveStepDiagnosisReport",
    "InterventionResult",
    "LaunchGatePolicy",
    "LaunchGateReport",
    "ObligationDiagnosis",
    "PrincipalSliceReport",
    "RevocationEvidence",
    "RevocationKind",
    "SelectionControlPolicy",
    "SuppressionReason",
    "TimelineEntryKind",
    "VisibilityGapReason",
    "VisibilityGapReport",
    "classify_director_phase",
]
