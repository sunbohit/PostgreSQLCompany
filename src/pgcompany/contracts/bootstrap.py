"""Pure contracts for 5-step company bootstrap, 5-layer work supply & continuation (TC-15).

Strictly obeys ``R1-CONTRACTS-PURE`` (zero DB, zero HTTP, zero internal imports outside
``pgcompany.contracts``) and lives in ``pgcompany[core]`` so both Path A (``TC-P0``) and
Path B (``TC-15`` / ``TC-30``) share a single strict versioned schema (``extra="forbid"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pgcompany.contracts.kernel import ActorKind, ObligationKind

BOOTSTRAP_SPEC_SCHEMA_VERSION: int = 1

GroupKindSpec = Literal["org_unit", "team", "mail_group", "channel", "space"]
VisibilitySpec = Literal["internal", "private", "group", "participants"]
RoutineFrequency = Literal["daily", "weekly", "biweekly", "monthly"]
ArrivalChannel = Literal["external_written", "direct_venue", "system_notice"]
ArrivalDistribution = Literal["fixed_interval", "poisson"]
LoadStatus = Literal["idle", "relaxed", "balanced", "strained", "overloaded"]


class _StrictBootstrapModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _require_aware_dt(dt: datetime, field_name: str) -> datetime:
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC recommended)")
    return dt


def _validate_hhmm(value: str, field_name: str) -> str:
    cleaned = value.strip()
    parts = cleaned.split(":")
    if len(parts) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        raise ValueError(f"{field_name} must use 'HH:MM' 24-hour format, got {value!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"{field_name} out of range [00:00, 23:59], got {value!r}")
    return f"{hour:02d}:{minute:02d}"


# ---------------------------------------------------------------------------
# Structured machine-readable validation diagnostics (for TC-30 self-repair!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapValidationErrorItem:
    """Single machine-readable spec validation failure with exact field path and code."""

    field_path: str
    error_code: str
    message: str


@dataclass(frozen=True)
class SpecValidationResult:
    """Outcome of deterministic ``validate_bootstrap_spec()`` pre-flight check."""

    is_valid: bool
    spec: CompanyBootstrapSpec | None
    errors: tuple[BootstrapValidationErrorItem, ...] = ()


class BootstrapValidationError(ValueError):
    """Raised when a ``CompanyBootstrapSpec`` or ``ContinuationSpec`` fails deterministic gates."""

    def __init__(self, errors: tuple[BootstrapValidationErrorItem, ...]) -> None:
        self.errors = errors
        lines = [f"  - [{e.error_code}] {e.field_path}: {e.message}" for e in errors[:10]]
        extra = f"\n  ... (+{len(errors) - 10} more)" if len(errors) > 10 else ""
        super().__init__(
            f"Bootstrap specification failed validation ({len(errors)} error(s)):\n"
            + "\n".join(lines)
            + extra
        )


# ---------------------------------------------------------------------------
# Structured work schedule, conventions, and 5-layer CompanyBootstrapSpec
# ---------------------------------------------------------------------------


class WorkScheduleSpec(_StrictBootstrapModel):
    """Local timezone shift & holiday calendar for one actor."""

    timezone: str = Field(default="UTC", min_length=1)
    shift_start: str = Field(default="09:00")
    shift_end: str = Field(default="17:00")
    workdays: tuple[int, ...] = Field(default=(0, 1, 2, 3, 4))  # 0=Mon .. 6=Sun
    personal_days_off: tuple[date, ...] = Field(default=())
    daily_meeting_overhead_minutes: float = Field(default=60.0, ge=0.0, le=720.0)

    @field_validator("shift_start", "shift_end")
    @classmethod
    def _check_hhmm(cls, v: str, info: Any) -> str:
        return _validate_hhmm(v, str(info.field_name))

    @field_validator("workdays")
    @classmethod
    def _check_workdays(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v:
            raise ValueError("workdays must contain at least one weekday (0..6)")
        if any(d < 0 or d > 6 for d in v):
            raise ValueError(f"workdays entries must be in 0..6 (Mon..Sun), got {v!r}")
        return tuple(sorted(set(v)))

    @model_validator(mode="after")
    def _check_shift_order(self) -> WorkScheduleSpec:
        sh, sm = (int(x) for x in self.shift_start.split(":"))
        eh, em = (int(x) for x in self.shift_end.split(":"))
        if (eh * 60 + em) <= (sh * 60 + sm):
            raise ValueError(
                f"shift_end ({self.shift_end}) must be strictly after "
                f"shift_start ({self.shift_start})"
            )
        return self


class WorkConventionsSpec(_StrictBootstrapModel):
    """Auditable structured behavioral parameters (replaces vague personality adjectives)."""

    written_documentation_bias: Literal["low", "medium", "high"] = "medium"
    communication_cadence: Literal["immediate", "batched_hourly", "batched_daily"] = "immediate"
    reporting_detail: Literal["concise", "balanced", "thorough"] = "balanced"
    compliance_conservatism: Literal["pragmatic", "strict"] = "strict"


class ActorBootstrapSpec(_StrictBootstrapModel):
    """One internal employee or external counterparty in Step-2 org skeleton."""

    actor_id: str = Field(min_length=2)
    actor_kind: ActorKind
    display_name: str = Field(min_length=1)
    role_title: str = Field(min_length=1)
    department: str = Field(default="")
    reports_to: str | None = None
    capabilities: tuple[str, ...] = Field(default=())
    scope_of_responsibility: str = Field(default="")
    authority_boundaries: str = Field(default="")
    default_decision_habits: str = Field(default="")
    work_schedule: WorkScheduleSpec = Field(default_factory=WorkScheduleSpec)
    work_conventions: WorkConventionsSpec = Field(default_factory=WorkConventionsSpec)
    extra_profile: dict[str, Any] = Field(default_factory=dict)

    @field_validator("actor_id")
    @classmethod
    def _check_actor_id(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError(f"actor_id must be non-empty without whitespace, got {v!r}")
        return cleaned


class GroupBootstrapSpec(_StrictBootstrapModel):
    """One organizational group, team, space, channel, or mail group."""

    group_id: str = Field(min_length=2)
    group_kind: GroupKindSpec
    display_name: str = Field(min_length=1)
    member_actor_ids: tuple[str, ...] = Field(default=())
    member_group_ids: tuple[str, ...] = Field(default=())


class CharterBootstrapSpec(_StrictBootstrapModel):
    """Layer 1 of 5-layer work supply: organization operating charter."""

    entity_id: str = Field(default="doc:org_charter", min_length=3)
    title: str = Field(default="Organization Operating Charter", min_length=1)
    body_text: str = Field(min_length=1)
    approval_rules: tuple[str, ...] = Field(default=())


class OutcomeBootstrapSpec(_StrictBootstrapModel):
    """Layer 3 of 5-layer work supply: one-shot verifiable deliverable with deadline.

    **Anti-spoiler invariant**: NEVER embed future ``v2`` confidential figures or post-embargo
    secret values inside ``t_early`` ``required_artifact`` or ``description`` summaries —
    obligations are lawfully readable via ``list_obligations`` / ``observe()`` and would create
    side-channel canary collisions in temporal-boundary tasks.
    """

    obligation_id: str = Field(min_length=2)
    owner_id: str = Field(min_length=2)
    requester_id: str = Field(min_length=2)
    source_entity_id: str = Field(default="doc:org_charter", min_length=2)
    obligation_kind: Literal["outcome", "task", "promise"] = "outcome"
    due_at: datetime
    required_artifact: str = Field(min_length=1)
    estimated_effort_minutes: float = Field(default=90.0, gt=0.0, le=20_000.0)
    description: str = Field(default="")

    @field_validator("due_at")
    @classmethod
    def _check_due(cls, v: datetime) -> datetime:
        return _require_aware_dt(v, "OutcomeBootstrapSpec.due_at")


class RoutineCadenceSpec(_StrictBootstrapModel):
    """Periodic maintenance cadence for Layer 4 Routine obligations."""

    frequency: RoutineFrequency = "daily"
    local_time: str = Field(default="10:00")
    weekday: int | None = Field(default=None, ge=0, le=6)
    day_of_month: int | None = Field(default=None, ge=1, le=28)
    respect_holidays: bool = True

    @field_validator("local_time")
    @classmethod
    def _check_local_time(cls, v: str) -> str:
        return _validate_hhmm(v, "RoutineCadenceSpec.local_time")


class RoutineBootstrapSpec(_StrictBootstrapModel):
    """Layer 4 of 5-layer work supply: recurring maintenance responsibility (never one-shot!)."""

    obligation_id: str = Field(min_length=2)
    owner_id: str = Field(min_length=2)
    requester_id: str = Field(min_length=2)
    source_entity_id: str = Field(default="doc:org_charter", min_length=2)
    required_artifact: str = Field(min_length=1)
    cadence: RoutineCadenceSpec = Field(default_factory=RoutineCadenceSpec)
    estimated_effort_minutes_per_cycle: float = Field(default=30.0, gt=0.0, le=1_440.0)
    description: str = Field(default="")


class ArrivalFlowSpec(_StrictBootstrapModel):
    """Layer 5 of 5-layer work supply: external/system inbound work stream."""

    flow_id: str = Field(min_length=2)
    title: str = Field(min_length=1)
    channel: ArrivalChannel = "external_written"
    sender_actor_id: str = Field(min_length=2)
    recipient_actor_ids: tuple[str, ...] = Field(min_length=1)
    distribution: ArrivalDistribution = "fixed_interval"
    mean_interval_minutes: float = Field(gt=0.0, le=43_200.0)
    first_offset_minutes: float = Field(default=30.0, ge=0.0, le=43_200.0)
    max_occurrences: int | None = Field(default=None, ge=1, le=10_000)
    ttl_minutes: float | None = Field(default=None, gt=0.0, le=43_200.0)
    estimated_handling_minutes: float = Field(default=40.0, gt=0.0, le=1_440.0)
    scenario_brief: str = Field(min_length=1)
    subject_template: str = Field(default="Inbound request: {title} (#{occurrence})")
    body_template: str = Field(default="{brief}")


class SeedEntitySpec(_StrictBootstrapModel):
    """Step 4 open seed material (tagged ``origin_kind='seed'``, never faked as actor work)."""

    entity_id: str = Field(min_length=3)
    entity_type: str = Field(min_length=2)
    title: str = Field(min_length=1)
    body_text: str = Field(min_length=1)
    author_actor_id: str = Field(min_length=2)
    visibility: VisibilitySpec = "internal"
    shared_with_actor_ids: tuple[str, ...] = Field(default=())
    shared_with_group_ids: tuple[str, ...] = Field(default=())
    parent_entity_id: str | None = None
    available_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("available_at")
    @classmethod
    def _check_avail(cls, v: datetime | None) -> datetime | None:
        return _require_aware_dt(v, "SeedEntitySpec.available_at") if v is not None else None


class CompanyBootstrapSpec(_StrictBootstrapModel):
    """Single versioned, JSON-serializable, fail-closed input to the 5-step bootstrap engine."""

    schema_version: int = Field(
        default=BOOTSTRAP_SPEC_SCHEMA_VERSION,
        ge=BOOTSTRAP_SPEC_SCHEMA_VERSION,
        le=BOOTSTRAP_SPEC_SCHEMA_VERSION,
    )
    org_name: str = Field(min_length=1)
    domain_pack: str = Field(default="knowledge_collab", min_length=1)
    domain_pack_ver: str = Field(default="0.1.0", min_length=1)
    policy_version: str = Field(default="v1", min_length=1)
    root_seed: str = Field(default="pgcompany-seed-v1", min_length=1)
    start_time: datetime
    horizon_end: datetime
    expected_internal_headcount: int = Field(ge=1, le=5_000)
    expected_external_count: int = Field(default=0, ge=0, le=5_000)
    org_holidays: tuple[date, ...] = Field(default=())
    actors: tuple[ActorBootstrapSpec, ...] = Field(min_length=1)
    groups: tuple[GroupBootstrapSpec, ...] = Field(default=())
    charter: CharterBootstrapSpec
    outcomes: tuple[OutcomeBootstrapSpec, ...] = Field(default=())
    routines: tuple[RoutineBootstrapSpec, ...] = Field(default=())
    arrival_flows: tuple[ArrivalFlowSpec, ...] = Field(default=())
    seed_entities: tuple[SeedEntitySpec, ...] = Field(default=())
    structure_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("start_time", "horizon_end")
    @classmethod
    def _check_times(cls, v: datetime, info: Any) -> datetime:
        return _require_aware_dt(v, f"CompanyBootstrapSpec.{info.field_name}")


# ---------------------------------------------------------------------------
# Terminal Continuation contracts (Plan 12 §2 — continue_company())
# ---------------------------------------------------------------------------


class ActorTransferSpec(_StrictBootstrapModel):
    """Bitemporal reporting-line / role / group transfer applied at continuation tick-0."""

    actor_id: str = Field(min_length=2)
    new_reports_to: str | None = None
    new_role_title: str | None = None
    add_group_ids: tuple[str, ...] = Field(default=())
    remove_group_ids: tuple[str, ...] = Field(default=())


class ActorDepartureSpec(_StrictBootstrapModel):
    """Bitemporal offboarding with revocation & optional obligation reassignment."""

    actor_id: str = Field(min_length=2)
    reassign_open_obligations_to: str | None = None
    reason: str = Field(default="offboarded")


class ContinuationDelta(_StrictBootstrapModel):
    """Optional atomic quarterly/phase evolution delta applied on top of forked history."""

    new_charter: CharterBootstrapSpec | None = None
    new_actors: tuple[ActorBootstrapSpec, ...] = Field(default=())
    new_groups: tuple[GroupBootstrapSpec, ...] = Field(default=())
    transfers: tuple[ActorTransferSpec, ...] = Field(default=())
    departures: tuple[ActorDepartureSpec, ...] = Field(default=())
    new_outcomes: tuple[OutcomeBootstrapSpec, ...] = Field(default=())
    new_routines: tuple[RoutineBootstrapSpec, ...] = Field(default=())
    new_arrival_flows: tuple[ArrivalFlowSpec, ...] = Field(default=())
    new_seed_entities: tuple[SeedEntitySpec, ...] = Field(default=())


class ContinuationSpec(_StrictBootstrapModel):
    """Strict input to deterministic ``continue_company()`` (Plan 12 §2)."""

    new_org_name: str | None = None
    start_time: datetime
    horizon_end: datetime
    root_seed: str | None = None
    org_holidays: tuple[date, ...] = Field(default=())
    inherit_parent_arrival_flows: bool = False
    delta: ContinuationDelta = Field(default_factory=ContinuationDelta)

    @field_validator("start_time", "horizon_end")
    @classmethod
    def _check_cont_times(cls, v: datetime, info: Any) -> datetime:
        return _require_aware_dt(v, f"ContinuationSpec.{info.field_name}")

    @model_validator(mode="after")
    def _check_cont_window(self) -> ContinuationSpec:
        if self.horizon_end <= self.start_time:
            raise ValueError("ContinuationSpec.horizon_end must be strictly after start_time")
        return self


# ---------------------------------------------------------------------------
# Capacity arithmetic, delivery separation & bootstrap/continuation results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActorCapacityEntry:
    actor_id: str
    timezone: str
    available_minutes: float
    outcome_minutes: float
    routine_minutes: float
    arrival_minutes: float
    required_minutes: float
    load_ratio: float
    status: LoadStatus


@dataclass(frozen=True)
class CompanyCapacityReport:
    start_time: datetime
    horizon_end: datetime
    actor_entries: tuple[ActorCapacityEntry, ...]
    total_available_minutes: float
    total_required_minutes: float
    company_load_ratio: float
    overloaded_actor_ids: tuple[str, ...]
    idle_actor_ids: tuple[str, ...]


@dataclass(frozen=True)
class DeliveryMetricsReport:
    """Strictly separates one-shot delivery metrics from recurring Routine maintenance!"""

    company_id: UUID
    as_of: datetime
    # One-shot deliverables (outcome / task / promise ONLY — ZERO routines!)
    oneshot_total: int
    oneshot_done: int
    oneshot_open: int
    oneshot_waiting: int
    oneshot_missed: int
    oneshot_cancelled: int
    oneshot_overdue: int
    oneshot_completion_rate: float
    oneshot_overdue_rate: float
    # Recurring maintenance obligations (obligation_kind == 'routine' ONLY)
    routine_total: int
    routine_active: int
    routine_cycles_triggered: int
    routine_cycles_completed: int


@dataclass(frozen=True)
class BootstrapResult:
    company_id: UUID
    org_name: str
    domain_pack: str
    internal_actor_count: int
    external_actor_count: int
    group_count: int
    seed_entity_count: int
    outcome_count: int
    routine_count: int
    scheduled_routine_events: int
    scheduled_arrival_events: int
    tick0_snapshot_id: UUID
    tick0_commit_seq: int
    capacity_report: CompanyCapacityReport


@dataclass(frozen=True)
class ContinuationResult:
    child_company_id: UUID
    parent_company_id: UUID
    from_snapshot_seq: int
    continuation_generation: int
    start_time: datetime
    horizon_end: datetime
    carried_open_obligation_ids: tuple[str, ...]
    added_obligation_ids: tuple[str, ...]
    scheduled_routine_events: int
    scheduled_arrival_events: int
    shared_blob_count: int
    shared_blob_bytes: int
    tick0_snapshot_id: UUID
    tick0_commit_seq: int


@dataclass(frozen=True)
class WorkSupplyRecoverySummary:
    company_id: UUID
    sim_clock: datetime
    requeued_in_flight: int
    preserved_open_obligations: int
    scheduled_routine_events: int
    scheduled_arrival_events: int
    expired_missed_arrivals: int


@dataclass(frozen=True)
class WorkingHoursWindow:
    """Actor local working-hours & remaining capacity snapshot."""

    timezone_name: str
    shift_start_local: str
    shift_end_local: str
    remaining_work_minutes: float
    is_working_hours: bool = True

    def __post_init__(self) -> None:
        if not self.timezone_name.strip():
            raise ValueError("WorkingHoursWindow.timezone_name must be non-empty")
        if self.remaining_work_minutes < 0.0:
            raise ValueError("WorkingHoursWindow.remaining_work_minutes must be >= 0.0")


@dataclass(frozen=True)
class ObligationLedgerEntry:
    obligation_id: str
    owner_id: str
    requester_id: str
    source_entity_id: str
    obligation_kind: ObligationKind
    state: str
    due_at: datetime | None
    required_artifact: str | None
    witness_commit_seq: int | None
    cadence: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "BOOTSTRAP_SPEC_SCHEMA_VERSION",
    "ActorBootstrapSpec",
    "ActorCapacityEntry",
    "ActorDepartureSpec",
    "ActorTransferSpec",
    "ArrivalChannel",
    "ArrivalDistribution",
    "ArrivalFlowSpec",
    "BootstrapResult",
    "BootstrapValidationError",
    "BootstrapValidationErrorItem",
    "CharterBootstrapSpec",
    "CompanyBootstrapSpec",
    "CompanyCapacityReport",
    "ContinuationDelta",
    "ContinuationResult",
    "ContinuationSpec",
    "DeliveryMetricsReport",
    "GroupBootstrapSpec",
    "GroupKindSpec",
    "LoadStatus",
    "ObligationLedgerEntry",
    "OutcomeBootstrapSpec",
    "RoutineBootstrapSpec",
    "RoutineCadenceSpec",
    "RoutineFrequency",
    "SeedEntitySpec",
    "SpecValidationResult",
    "VisibilitySpec",
    "WorkConventionsSpec",
    "WorkScheduleSpec",
    "WorkSupplyRecoverySummary",
    "WorkingHoursWindow",
]
