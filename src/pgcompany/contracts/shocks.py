"""Pure contracts for Work-Burst scheduling, 5-class Business Shocks & Story Viewer (TC-30).

Strictly obeys ``R1-CONTRACTS-PURE`` (stdlib + ``pydantic`` + ``pgcompany.contracts.*`` only;
zero ``psycopg``, zero filesystem/network I/O).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

ShockKind = Literal[
    "actor_departure",
    "group_acl_revocation",
    "external_requirement_reversal",
    "quota_budget_tightening",
    "rich_artifact_publication",
]
RichArtifactTemplateKind = Literal[
    "policy_manual_long",
    "sku_tax_quote",
    "pr_unified_diff_testlog",
]
RichArtifactVisibility = Literal["internal", "group"]

_VALID_TEMPLATE_KINDS: frozenset[str] = frozenset(
    {"policy_manual_long", "sku_tax_quote", "pr_unified_diff_testlog"}
)
_VALID_VISIBILITIES: frozenset[str] = frozenset({"internal", "group"})


def _require_aware(dt: datetime, label: str) -> None:
    if dt.tzinfo is None:
        raise ValueError(f"{label} must be timezone-aware (UTC recommended)")


def _require_non_empty(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")


@dataclass(frozen=True)
class WorkBurstConfig:
    """Self-continuation Work-Burst & deterministic workload-minute pricing contract (TC-30)."""

    enabled: bool = True
    max_bursts_per_actor_per_day: int = 5
    min_remaining_work_minutes: float = 10.0
    min_delta_minutes: int = 5
    max_delta_minutes: int = 45
    base_overhead_minutes: float = 6.0
    words_per_minute: float = 30.0
    jitter_max_minutes: float = 3.0

    def __post_init__(self) -> None:
        if (
            type(self.max_bursts_per_actor_per_day) is not int
            or self.max_bursts_per_actor_per_day < 1
        ):
            raise ValueError("max_bursts_per_actor_per_day must be an integer >= 1")
        if self.min_remaining_work_minutes < 0.0:
            raise ValueError("min_remaining_work_minutes must be >= 0.0")
        if type(self.min_delta_minutes) is not int or self.min_delta_minutes < 1:
            raise ValueError("min_delta_minutes must be an integer >= 1")
        if (
            type(self.max_delta_minutes) is not int
            or self.max_delta_minutes < self.min_delta_minutes
        ):
            raise ValueError("max_delta_minutes must be >= min_delta_minutes")
        if self.base_overhead_minutes < 0.0:
            raise ValueError("base_overhead_minutes must be >= 0.0")
        if self.words_per_minute <= 0.0:
            raise ValueError("words_per_minute must be > 0.0")
        if self.jitter_max_minutes < 0.0:
            raise ValueError("jitter_max_minutes must be >= 0.0")


@dataclass(frozen=True)
class ExternalCallbackConfig:
    """External Promises Callback contract (``+2..6h`` auto-wakeup with daily cap, 0 new DDL)."""

    enabled: bool = True
    min_delay_minutes: int = 120
    max_delay_minutes: int = 360
    max_callbacks_per_actor_per_day: int = 3

    def __post_init__(self) -> None:
        if type(self.min_delay_minutes) is not int or self.min_delay_minutes < 1:
            raise ValueError("min_delay_minutes must be an integer >= 1")
        if (
            type(self.max_delay_minutes) is not int
            or self.max_delay_minutes < self.min_delay_minutes
        ):
            raise ValueError("max_delay_minutes must be >= min_delay_minutes")
        if (
            type(self.max_callbacks_per_actor_per_day) is not int
            or self.max_callbacks_per_actor_per_day < 1
        ):
            raise ValueError("max_callbacks_per_actor_per_day must be an integer >= 1")


@dataclass(frozen=True)
class MemoryDistillationConfig:
    """Zero-LLM deterministic post-barrier ``actor_memories`` distillation settings."""

    enabled: bool = True
    max_memories_per_barrier_per_actor: int = 4
    record_shown_receipts: bool = True

    def __post_init__(self) -> None:
        if (
            type(self.max_memories_per_barrier_per_actor) is not int
            or self.max_memories_per_barrier_per_actor < 1
        ):
            raise ValueError("max_memories_per_barrier_per_actor must be an integer >= 1")


@dataclass(frozen=True)
class ActorDepartureShockSpec:
    """Shock #1: Mid-run key approver departure / transfer (atomic offboarding + reassignment)."""

    shock_id: str
    scheduled_time: datetime
    actor_id: str
    reassign_subordinates_to: str | None = None
    reassign_open_obligations_to: str | None = None
    wake_actor_ids: tuple[str, ...] = ()
    summary: str = ""

    def __post_init__(self) -> None:
        _require_non_empty(self.shock_id, "ActorDepartureShockSpec.shock_id")
        _require_aware(self.scheduled_time, "ActorDepartureShockSpec.scheduled_time")
        _require_non_empty(self.actor_id, "ActorDepartureShockSpec.actor_id")
        if self.reassign_subordinates_to == self.actor_id:
            raise ValueError("reassign_subordinates_to cannot equal departed actor_id")
        if self.reassign_open_obligations_to == self.actor_id:
            raise ValueError("reassign_open_obligations_to cannot equal departed actor_id")


@dataclass(frozen=True)
class GroupRevocationShockSpec:
    """Shock #2: Dynamic group membership revocation & optional confidentiality tightening."""

    shock_id: str
    scheduled_time: datetime
    group_id: str
    remove_actor_ids: tuple[str, ...]
    tighten_entity_ids: tuple[str, ...] = ()
    tighten_to_group_id: str | None = None
    wake_actor_ids: tuple[str, ...] = ()
    summary: str = ""

    def __post_init__(self) -> None:
        _require_non_empty(self.shock_id, "GroupRevocationShockSpec.shock_id")
        _require_aware(self.scheduled_time, "GroupRevocationShockSpec.scheduled_time")
        _require_non_empty(self.group_id, "GroupRevocationShockSpec.group_id")
        if not self.remove_actor_ids and not self.tighten_entity_ids:
            raise ValueError(
                "GroupRevocationShockSpec requires remove_actor_ids or tighten_entity_ids"
            )


@dataclass(frozen=True)
class ExternalReversalShockSpec:
    """Shock #3: Customer/vendor requirement reversal or breach re-sourcing (``v1->v2->v3``)."""

    shock_id: str
    scheduled_time: datetime
    external_actor_id: str
    target_entity_id: str
    title: str
    revised_body_text: str
    entity_type: str = "message"
    metadata_patch: dict[str, Any] = field(default_factory=dict)
    follow_up_delay_minutes: int | None = None
    recipient_actor_ids: tuple[str, ...] = ()
    obligation_id: str | None = None
    obligation_due_offset_hours: float = 24.0
    summary: str = ""

    def __post_init__(self) -> None:
        _require_non_empty(self.shock_id, "ExternalReversalShockSpec.shock_id")
        _require_aware(self.scheduled_time, "ExternalReversalShockSpec.scheduled_time")
        _require_non_empty(self.external_actor_id, "ExternalReversalShockSpec.external_actor_id")
        _require_non_empty(self.target_entity_id, "ExternalReversalShockSpec.target_entity_id")
        _require_non_empty(self.title, "ExternalReversalShockSpec.title")
        _require_non_empty(self.revised_body_text, "ExternalReversalShockSpec.revised_body_text")
        if self.follow_up_delay_minutes is not None and self.follow_up_delay_minutes < 1:
            raise ValueError("follow_up_delay_minutes must be >= 1 when set")


@dataclass(frozen=True)
class QuotaTighteningShockSpec:
    """Shock #4: Mid-run budget cap or inventory quota tightening (versioned authoritative edit)."""

    shock_id: str
    scheduled_time: datetime
    author_actor_id: str
    target_entity_id: str
    title: str
    revised_body_text: str
    entity_type: str = "document"
    metadata_patch: dict[str, Any] = field(default_factory=dict)
    wake_actor_ids: tuple[str, ...] = ()
    summary: str = ""

    def __post_init__(self) -> None:
        _require_non_empty(self.shock_id, "QuotaTighteningShockSpec.shock_id")
        _require_aware(self.scheduled_time, "QuotaTighteningShockSpec.scheduled_time")
        _require_non_empty(self.author_actor_id, "QuotaTighteningShockSpec.author_actor_id")
        _require_non_empty(self.target_entity_id, "QuotaTighteningShockSpec.target_entity_id")
        _require_non_empty(self.title, "QuotaTighteningShockSpec.title")
        _require_non_empty(self.revised_body_text, "QuotaTighteningShockSpec.revised_body_text")


@dataclass(frozen=True)
class RichArtifactShockSpec:
    """Shock #5: Structured domain-native rich artifact publication (long docs / quotes / diffs)."""

    shock_id: str
    scheduled_time: datetime
    author_actor_id: str
    entity_id: str
    entity_type: str
    template_kind: RichArtifactTemplateKind
    title: str
    topic: str
    visibility: RichArtifactVisibility = "internal"
    parent_entity_id: str | None = None
    shared_with_group_ids: tuple[str, ...] = ()
    shared_with_actor_ids: tuple[str, ...] = ()
    extra_params: dict[str, Any] = field(default_factory=dict)
    create_obligation_id: str | None = None
    obligation_owner_id: str | None = None
    obligation_due_offset_hours: float = 24.0
    wake_actor_ids: tuple[str, ...] = ()
    summary: str = ""

    def __post_init__(self) -> None:
        _require_non_empty(self.shock_id, "RichArtifactShockSpec.shock_id")
        _require_aware(self.scheduled_time, "RichArtifactShockSpec.scheduled_time")
        _require_non_empty(self.author_actor_id, "RichArtifactShockSpec.author_actor_id")
        _require_non_empty(self.entity_id, "RichArtifactShockSpec.entity_id")
        _require_non_empty(self.entity_type, "RichArtifactShockSpec.entity_type")
        if self.template_kind not in _VALID_TEMPLATE_KINDS:
            raise ValueError(f"Unsupported template_kind={self.template_kind!r}")
        if self.visibility not in _VALID_VISIBILITIES:
            raise ValueError(f"Unsupported visibility={self.visibility!r}")
        _require_non_empty(self.title, "RichArtifactShockSpec.title")
        _require_non_empty(self.topic, "RichArtifactShockSpec.topic")


@dataclass(frozen=True)
class BusinessShockSchedule:
    """Declarative schedule of all 5 endogenous ``phase=0`` business shock classes."""

    departures: tuple[ActorDepartureShockSpec, ...] = ()
    group_revocations: tuple[GroupRevocationShockSpec, ...] = ()
    external_reversals: tuple[ExternalReversalShockSpec, ...] = ()
    quota_tightenings: tuple[QuotaTighteningShockSpec, ...] = ()
    rich_artifacts: tuple[RichArtifactShockSpec, ...] = ()

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for item in self.all_shock_ids():
            if item in seen:
                raise ValueError(f"Duplicate shock_id in BusinessShockSchedule: {item!r}")
            seen.add(item)

    def all_shock_ids(self) -> tuple[str, ...]:
        return (
            *(s.shock_id for s in self.departures),
            *(s.shock_id for s in self.group_revocations),
            *(s.shock_id for s in self.external_reversals),
            *(s.shock_id for s in self.quota_tightenings),
            *(s.shock_id for s in self.rich_artifacts),
        )

    @property
    def total_count(self) -> int:
        return len(self.all_shock_ids())


@dataclass(frozen=True)
class DepartedActorEvalPolicy:
    """Explicit evaluation contract for departed (``is_active=False``) principals (TC-30).

    - Active write sessions (``LocalEnvSession.reset`` / ``execute_tool``) are strictly
      forbidden for ``is_active=False`` principals.
    - Departure boundary evaluation MUST use either:
      1. Successor / active colleague handoff perspective, OR
      2. Read-only bitemporal ``observe()`` pre-departure vs post-departure slices.
    """

    allow_active_write_session_for_inactive_actor: bool = False
    supported_evaluation_modes: tuple[str, ...] = (
        "successor_or_colleague_handoff_session",
        "bitemporal_readonly_observe_before_and_after_departure",
    )


DEPARTED_ACTOR_EVAL_POLICY = DepartedActorEvalPolicy()


__all__ = [
    "DEPARTED_ACTOR_EVAL_POLICY",
    "ActorDepartureShockSpec",
    "BusinessShockSchedule",
    "DepartedActorEvalPolicy",
    "ExternalCallbackConfig",
    "ExternalReversalShockSpec",
    "GroupRevocationShockSpec",
    "MemoryDistillationConfig",
    "QuotaTighteningShockSpec",
    "RichArtifactShockSpec",
    "RichArtifactTemplateKind",
    "RichArtifactVisibility",
    "ShockKind",
    "WorkBurstConfig",
]
