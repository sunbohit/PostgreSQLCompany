"""Pure contracts for discrete-event virtual scheduling, decision barriers & reservations (TC-14).

Strictly obeys ``R1-CONTRACTS-PURE`` (zero DB, zero HTTP, zero internal imports outside
``pgcompany.contracts``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pgcompany.contracts.observation import ObservationEnvelope, ObservedObligation
from pgcompany.contracts.tools import ActorIdentity, ToolExecutionReceipt, ToolShellSpec
from pgcompany.contracts.trajectory import ActionProposal

PHASE_TABLE_VERSION: str = "v1"
PHASE_DELIVERY: int = 0
PHASE_DECISION: int = 1
PHASE_EXTERNAL: int = 2
VALID_PHASES: tuple[int, ...] = (PHASE_DELIVERY, PHASE_DECISION, PHASE_EXTERNAL)

SimEventStatus = Literal["pending", "in_flight", "done", "missed"]
BarrierTimeoutPolicy = Literal["halt", "skip_with_disclosure"]
BarrierRateLimitPolicy = Literal["retry_then_halt"]
SchedulerStopReason = Literal[
    "queue_empty",
    "horizon_reached",
    "until_reached",
    "max_timestamps_reached",
]


def _require_aware(dt: datetime, field_name: str) -> None:
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC recommended)")


class SimulationSchedulerError(Exception):
    """Base error for discrete-event virtual scheduler and decision barrier violations."""


class SimEventConflictError(SimulationSchedulerError):
    """Raised when an existing ``dedup_token`` is enqueued again with different content."""


class ClockRegressionError(SimulationSchedulerError):
    """Raised when an operation attempts to regress ``companies.sim_clock`` backward."""


class BarrierOrderingError(SimulationSchedulerError):
    """Raised if an operation attempts to skip unresolved earlier events or phases."""


class BarrierTimeoutHaltError(SimulationSchedulerError):
    """Raised under ``barrier_timeout_policy='halt'`` when any in-flight proposal fails/times out.

    Guarantees that ``companies.sim_clock`` remains pinned at ``barrier_time`` with zero partial
    commits so the barrier can be cleanly resumed once infrastructure recovers (OQ-02).
    """

    def __init__(
        self,
        *,
        company_id: UUID,
        barrier_time: datetime,
        failures: tuple[BarrierFailureDisclosure, ...],
    ) -> None:
        self.company_id = company_id
        self.barrier_time = barrier_time
        self.failures = failures
        summary = ", ".join(f"{f.actor_id or f.dedup_token}:{f.error_type}" for f in failures)
        super().__init__(
            f"Decision barrier halted at {barrier_time.isoformat()} for company {company_id} "
            f"(clock pinned, zero partial commits): {summary}"
        )


class MissingRateCircuitBreakerError(SimulationSchedulerError):
    """Raised under ``skip_with_disclosure`` when cumulative missing-proposal rate trips cap."""

    def __init__(
        self,
        *,
        company_id: UUID,
        barrier_time: datetime,
        missing_count: int,
        attempted_count: int,
        max_missing_rate: float,
    ) -> None:
        self.company_id = company_id
        self.barrier_time = barrier_time
        self.missing_count = missing_count
        self.attempted_count = attempted_count
        self.max_missing_rate = max_missing_rate
        rate = missing_count / max(1, attempted_count)
        super().__init__(
            f"Decision barrier missing-rate circuit breaker tripped at {barrier_time.isoformat()} "
            f"for company {company_id}: {missing_count}/{attempted_count} ({rate:.1%}) > "
            f"{max_missing_rate:.1%}"
        )


@dataclass(frozen=True)
class SimEvent:
    """Immutable row view of ``sim_event_queue`` ordered by ``(scheduled_time, phase, seq)``."""

    company_id: UUID
    scheduled_time: datetime
    phase: int
    reserved_seq: int
    event_kind: str
    actor_id: str | None
    dedup_token: str
    payload: dict[str, Any]
    status: SimEventStatus
    created_commit_seq: int = 0
    completed_commit_seq: int | None = None
    replayed: bool = False

    def __post_init__(self) -> None:
        _require_aware(self.scheduled_time, "SimEvent.scheduled_time")
        if self.phase not in VALID_PHASES:
            raise ValueError(f"SimEvent.phase must be in {VALID_PHASES}, got {self.phase!r}")
        if type(self.reserved_seq) is not int or self.reserved_seq < 1:
            raise ValueError(f"SimEvent.reserved_seq must be >= 1, got {self.reserved_seq!r}")
        if not self.event_kind.strip():
            raise ValueError("SimEvent.event_kind must be non-empty")
        if not self.dedup_token.strip():
            raise ValueError("SimEvent.dedup_token must be non-empty")

    def sort_key(self) -> tuple[datetime, int, int]:
        """Total causal ordering key (Chapter 05 / Appendix A Experiment 1)."""
        return (self.scheduled_time, self.phase, self.reserved_seq)


@dataclass(frozen=True)
class ReservationRecord:
    """Authoritative half-open ``[start_at, end_at)`` resource reservation row."""

    reservation_id: UUID
    company_id: UUID
    resource_id: str
    start_at: datetime
    end_at: datetime
    activity_kind: str
    owner_event_id: str
    is_active: bool = True
    created_commit_seq: int = 0
    cancelled_commit_seq: int | None = None

    def __post_init__(self) -> None:
        _require_aware(self.start_at, "ReservationRecord.start_at")
        _require_aware(self.end_at, "ReservationRecord.end_at")
        if not (self.start_at < self.end_at):
            raise ValueError("ReservationRecord requires strict half-open [start_at, end_at)")


@dataclass(frozen=True)
class BarrierDecisionContext:
    """Immutable read-only decision context constructed in Phase 1 (closed before LLM call)."""

    company_id: UUID
    barrier_time: datetime
    snapshot_seq: int
    event: SimEvent
    actor_id: str
    observation: ObservationEnvelope
    active_obligations: tuple[ObservedObligation, ...]
    active_reservations: tuple[ReservationRecord, ...]
    activation_prompt: str
    prompt_sha256: str
    actor: ActorIdentity | None = None
    visible_tools: tuple[ToolShellSpec, ...] = ()
    read_only_tool_names: frozenset[str] = frozenset()
    read_tool_runner: Callable[[str, dict[str, Any]], ToolExecutionReceipt] | None = None


@dataclass(frozen=True)
class BarrierProposal:
    """Structured proposal returned by a ``BarrierDecider`` during Phase 2 (zero DB open)."""

    event: SimEvent
    proposals: tuple[ActionProposal, ...]
    prompt_sha256: str | None = None
    model_calls: int = 0
    raw_text: str = ""
    notes: str = ""
    phase2_read_entities: tuple[tuple[str, int, str], ...] = ()


@dataclass(frozen=True)
class RoleRoutingRule:
    """Declarative rule mapping an actor to a configured LLM role (TC-27).

    Evaluated in declaration order; matches when ANY configured selector matches the actor
    (``actor_ids``, ``capabilities``, ``departments``, or case-insensitive ``role_titles``
    substring/exact match).
    """

    llm_role: str
    actor_ids: tuple[str, ...] = ()
    capabilities: tuple[str, ...] = ()
    departments: tuple[str, ...] = ()
    role_titles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.llm_role, str) or not self.llm_role.strip():
            raise ValueError("RoleRoutingRule.llm_role must be a non-empty string")
        if not (self.actor_ids or self.capabilities or self.departments or self.role_titles):
            raise ValueError(
                "RoleRoutingRule requires at least one selector "
                "(actor_ids, capabilities, departments, or role_titles)"
            )

    def matches(self, actor: ActorIdentity) -> bool:
        if self.actor_ids and actor.actor_id in self.actor_ids:
            return True
        if self.capabilities and (actor.capabilities() & set(self.capabilities)):
            return True
        dept = str(actor.profile.get("department") or "").strip().lower()
        if self.departments and dept and dept in {d.strip().lower() for d in self.departments}:
            return True
        title = actor.role_title.strip().lower()
        return bool(
            self.role_titles
            and title
            and any(t.strip().lower() in title for t in self.role_titles if t.strip())
        )


@dataclass(frozen=True)
class BarrierFailureDisclosure:
    """Explicit infrastructure/timeout disclosure (NEVER disguised as actor personality)."""

    reserved_seq: int
    dedup_token: str
    actor_id: str | None
    error_type: str
    message: str
    retryable: bool
    at_sim_time: datetime
    is_rate_limit: bool = False
    retry_after_seconds: float | None = None


@dataclass(frozen=True)
class BarrierCommitRecord:
    """Auditable outcome of one proposal applied in strict ``reserved_seq`` order."""

    reserved_seq: int
    dedup_token: str
    actor_id: str
    proposal_kind: str
    tool_name: str | None
    status: str
    commit_seq: int | None = None
    error_code: str | None = None
    scheduled_completion_time: datetime | None = None
    replayed: bool = False
    prompt_sha256: str | None = None


@dataclass(frozen=True)
class BarrierOutcome:
    """Summary of one completed ``phase=1`` Decision Barrier at ``barrier_time``."""

    company_id: UUID
    barrier_time: datetime
    observed_seq: int
    committed_records: tuple[BarrierCommitRecord, ...]
    disclosures: tuple[BarrierFailureDisclosure, ...]
    resulting_commit_seq: int
    claimed_event_count: int


@dataclass(frozen=True)
class StepTimestampResult:
    """Result of executing all phases at one earliest discrete virtual timestamp."""

    company_id: UUID
    prev_sim_clock: datetime
    new_sim_clock: datetime
    delivered_events: tuple[SimEvent, ...] = ()
    decision_outcomes: tuple[BarrierOutcome, ...] = ()
    external_events: tuple[SimEvent, ...] = ()
    remaining_pending: int = 0


@dataclass(frozen=True)
class SchedulerRunResult:
    """Aggregate summary of ``DiscreteEventScheduler.run_until()``."""

    company_id: UUID
    start_clock: datetime
    end_clock: datetime
    timestamps_processed: int
    total_events_processed: int
    total_decisions_attempted: int
    total_disclosures: int
    missing_rate: float
    stop_reason: SchedulerStopReason
    steps: tuple[StepTimestampResult, ...] = field(default_factory=tuple)
    barrier_retries: int = 0
    work_bursts_enqueued: int = 0
    window_exhausted_stops: int = 0
    external_callbacks_enqueued: int = 0
    memories_distilled: int = 0


__all__ = [
    "PHASE_DECISION",
    "PHASE_DELIVERY",
    "PHASE_EXTERNAL",
    "PHASE_TABLE_VERSION",
    "VALID_PHASES",
    "BarrierCommitRecord",
    "BarrierDecisionContext",
    "BarrierFailureDisclosure",
    "BarrierOrderingError",
    "BarrierOutcome",
    "BarrierProposal",
    "BarrierRateLimitPolicy",
    "BarrierTimeoutHaltError",
    "BarrierTimeoutPolicy",
    "ClockRegressionError",
    "MissingRateCircuitBreakerError",
    "ReservationRecord",
    "RoleRoutingRule",
    "SchedulerRunResult",
    "SchedulerStopReason",
    "SimEvent",
    "SimEventConflictError",
    "SimEventStatus",
    "SimulationSchedulerError",
    "StepTimestampResult",
]
