"""Domain-agnostic Company Kernel command, receipt, and error contracts (TC-06)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pgcompany.contracts.hashing import canonical_sha256

OriginKind = Literal["seed", "actor", "external_arrival", "system", "control_plane", "import"]
ActorKind = Literal["internal", "external", "system"]
ReceiptStatus = Literal["committed", "scheduled", "rejected"]
ObligationKind = Literal["outcome", "routine", "promise", "task"]
ObligationState = Literal["open", "waiting", "done", "missed", "cancelled"]

INTERNAL_TOKEN_KEY: str = "@internal"  # noqa: S105
INTERNAL_TOKEN_ID: int = 1


class KernelError(Exception):
    """Base error for deterministic Company Kernel commit rejections."""


class StaleEpochError(KernelError):
    """Raised when ``worker_epoch != companies.current_epoch`` (storage-level fencing rejection)."""

    def __init__(self, company_id: UUID, worker_epoch: int, current_epoch: int) -> None:
        self.company_id = company_id
        self.worker_epoch = worker_epoch
        self.current_epoch = current_epoch
        super().__init__(
            f"Stale fencing epoch for company {company_id}: worker={worker_epoch} != "
            f"current={current_epoch}"
        )


class CompanyNotWritableError(KernelError):
    """Raised when the target company does not exist or is not in a writable lifecycle state."""


class CommandConflictError(KernelError):
    """Raised when an existing ``command_id`` is reused with a different canonical payload."""


class VersionConflictError(KernelError):
    """Raised when multi-entity optimistic locking detects an ``expected_versions`` mismatch."""

    def __init__(self, entity_id: str, expected_version: int, actual_version: int) -> None:
        self.entity_id = entity_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on entity {entity_id!r}: "
            f"expected version {expected_version}, actual version {actual_version}"
        )


class ReservationConflictError(KernelError):
    """Raised when a half-open ``[start_at, end_at)`` resource reservation overlaps."""


class PathConflictError(KernelError):
    """Raised when concurrent commits collide on the scoped live case-insensitive path index."""


class UnsupportedBranchError(KernelError):
    """Raised when a non-None ``branch_id`` is supplied before Overlay support (TC-P1) is wired."""


def _require_aware(dt: datetime, field_name: str) -> None:
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC recommended)")


@dataclass(frozen=True)
class EntityWrite:
    entity_id: str
    entity_type: str
    title: str
    body_text: str
    acl_tokens: tuple[int, ...]
    available_at: datetime
    parent_entity_id: str | None = None
    parent_title: str = ""
    effective_time: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    binary_sha256: str | None = None
    is_deleted: bool = False
    chunk_size_chars: int = 2_000

    def __post_init__(self) -> None:
        if not self.entity_id.strip():
            raise ValueError("entity_id must be non-empty")
        if not self.entity_type.strip():
            raise ValueError("entity_type must be non-empty")
        _require_aware(self.available_at, "EntityWrite.available_at")
        if self.effective_time is not None:
            _require_aware(self.effective_time, "EntityWrite.effective_time")
        if self.chunk_size_chars < 64:
            raise ValueError("chunk_size_chars must be >= 64")

    def content_sha256(self) -> str:
        return canonical_sha256(
            {
                "entity_type": self.entity_type,
                "parent_entity_id": self.parent_entity_id,
                "title": self.title,
                "body_text": self.body_text,
                "metadata": self.metadata,
                "binary_sha256": self.binary_sha256,
                "is_deleted": self.is_deleted,
            }
        )


@dataclass(frozen=True)
class EdgeWrite:
    src_entity_id: str
    edge_kind: str
    dst_entity_id: str
    available_at: datetime
    is_active: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    supersede_prior: bool = False
    supersede_by_src_kind: bool = False

    def __post_init__(self) -> None:
        _require_aware(self.available_at, "EdgeWrite.available_at")


@dataclass(frozen=True)
class ObligationWrite:
    obligation_id: str
    owner_id: str
    requester_id: str
    source_entity_id: str
    obligation_kind: ObligationKind
    state: ObligationState
    due_at: datetime | None = None
    required_artifact: str | None = None
    cadence: dict[str, Any] | None = None
    close_with_witness: bool = False

    def __post_init__(self) -> None:
        if self.due_at is not None:
            _require_aware(self.due_at, "ObligationWrite.due_at")
        if self.state == "done" and not self.close_with_witness:
            raise ValueError(
                "Closing an obligation with state='done' requires close_with_witness=True"
            )


@dataclass(frozen=True)
class OutboxWrite:
    topic: str
    dedup_key: str
    payload: dict[str, Any] = field(default_factory=dict)
    available_after: datetime | None = None

    def __post_init__(self) -> None:
        if not self.topic.strip() or not self.dedup_key.strip():
            raise ValueError("OutboxWrite requires non-empty topic and dedup_key")
        if self.available_after is not None:
            _require_aware(self.available_after, "OutboxWrite.available_after")


@dataclass(frozen=True)
class EventSpec:
    event_type: str
    entity_refs: tuple[str, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_type.strip():
            raise ValueError("EventSpec.event_type must be non-empty")


@dataclass(frozen=True)
class ReservationSpec:
    reservation_id: UUID
    resource_id: str
    start_at: datetime
    end_at: datetime
    activity_kind: str
    owner_event_id: str

    def __post_init__(self) -> None:
        _require_aware(self.start_at, "ReservationSpec.start_at")
        _require_aware(self.end_at, "ReservationSpec.end_at")
        if not (self.start_at < self.end_at):
            raise ValueError(
                "ReservationSpec requires strict positive half-open [start_at, end_at)"
            )


@dataclass(frozen=True)
class GroupMembershipWrite:
    """Bitemporal group/container membership transition executed inside ``commit_command``."""

    group_id: str
    member_id: str
    member_kind: Literal["actor", "group"]
    is_active: bool
    available_at: datetime
    role_in_group: str = "member"

    def __post_init__(self) -> None:
        if not self.group_id.strip():
            raise ValueError("GroupMembershipWrite.group_id must be non-empty")
        if not self.member_id.strip():
            raise ValueError("GroupMembershipWrite.member_id must be non-empty")
        _require_aware(self.available_at, "GroupMembershipWrite.available_at")


@dataclass(frozen=True)
class ScheduledEventWrite:
    """Future discrete-event entry enqueued atomically in ``sim_event_queue``."""

    scheduled_time: datetime
    phase: int
    event_kind: str
    dedup_token: str
    payload: dict[str, Any] = field(default_factory=dict)
    actor_id: str | None = None

    def __post_init__(self) -> None:
        _require_aware(self.scheduled_time, "ScheduledEventWrite.scheduled_time")
        if type(self.phase) is not int or self.phase < 0:
            raise ValueError("ScheduledEventWrite.phase must be a non-negative integer")
        if not self.event_kind.strip():
            raise ValueError("ScheduledEventWrite.event_kind must be non-empty")
        if not self.dedup_token.strip():
            raise ValueError("ScheduledEventWrite.dedup_token must be non-empty")


@dataclass(frozen=True)
class ControlInterventionWrite:
    """Immutable control-plane audit row committed atomically with a Director command."""

    intervention_id: UUID
    operator_or_rule: str
    lifecycle_phase: Literal["design", "running", "repair"]
    reason: str
    target_refs: tuple[str, ...] = ()
    change: dict[str, Any] = field(default_factory=dict)
    expected_effect: str = ""

    def __post_init__(self) -> None:
        if not self.operator_or_rule.strip():
            raise ValueError("ControlInterventionWrite.operator_or_rule must be non-empty")
        if not self.reason.strip():
            raise ValueError("ControlInterventionWrite.reason must be non-empty")
        if self.lifecycle_phase not in ("design", "running", "repair"):
            raise ValueError(
                f"Invalid ControlInterventionWrite.lifecycle_phase={self.lifecycle_phase!r}"
            )


@dataclass(frozen=True)
class KernelCommand:
    """Canonical domain-agnostic command submitted to ``kernel.commit_command``."""

    company_id: UUID
    command_id: str
    worker_epoch: int
    actor_id: str
    actor_kind: ActorKind
    origin_kind: OriginKind
    observed_seq: int
    occurred_at: datetime
    tool_name: str
    expected_versions: dict[str, int] = field(default_factory=dict)
    entity_writes: tuple[EntityWrite, ...] = ()
    edge_writes: tuple[EdgeWrite, ...] = ()
    obligation_writes: tuple[ObligationWrite, ...] = ()
    outbox_writes: tuple[OutboxWrite, ...] = ()
    events: tuple[EventSpec, ...] = ()
    reservations: tuple[ReservationSpec, ...] = ()
    cancel_reservation_ids: tuple[UUID, ...] = ()
    group_membership_writes: tuple[GroupMembershipWrite, ...] = ()
    revoked_actor_ids: tuple[str, ...] = ()
    scheduled_events: tuple[ScheduledEventWrite, ...] = ()
    complete_scheduled_dedup_tokens: tuple[str, ...] = ()
    intervention_write: ControlInterventionWrite | None = None
    config_patch: dict[str, Any] | None = None
    sim_cost_minutes: float = 0.0
    is_measurable_act: bool = True
    status: Literal["committed", "scheduled"] = "committed"

    def __post_init__(self) -> None:
        if not self.command_id.strip():
            raise ValueError("command_id must be non-empty")
        if self.worker_epoch < 1:
            raise ValueError("worker_epoch must be >= 1")
        if self.observed_seq < 0:
            raise ValueError("observed_seq must be >= 0")
        _require_aware(self.occurred_at, "KernelCommand.occurred_at")
        if not self.events:
            raise ValueError("KernelCommand must declare at least one EventSpec")
        for aid in self.revoked_actor_ids:
            if not aid.strip():
                raise ValueError("KernelCommand.revoked_actor_ids must contain non-empty strings")

        # Domain-agnostic fail-closed kernel lock for TC-18 control-plane commands:
        # Control plane may ONLY record intervention_write, config_patch, scheduled_events,
        # outbox_writes, and events — NEVER fabricate any DomainPack entity, edge, obligation,
        # group membership, reservation, or actor revocation!
        if self.intervention_write is not None and self.origin_kind != "control_plane":
            raise ValueError(
                "KernelCommand with intervention_write requires origin_kind='control_plane'"
            )
        if self.origin_kind == "control_plane":
            if self.actor_kind != "system":
                raise ValueError(
                    "origin_kind='control_plane' requires actor_kind='system' (no impersonation)"
                )
            if self.is_measurable_act:
                raise ValueError("origin_kind='control_plane' must set is_measurable_act=False")
            if self.entity_writes:
                raise ValueError(
                    "origin_kind='control_plane' cannot write business entities for any DomainPack"
                )
            if self.edge_writes:
                raise ValueError("origin_kind='control_plane' cannot mutate entity_edges")
            if self.obligation_writes:
                raise ValueError(
                    "origin_kind='control_plane' cannot mutate or close employee obligations"
                )
            if self.group_membership_writes:
                raise ValueError("origin_kind='control_plane' cannot mutate group_memberships")
            if self.reservations or self.cancel_reservation_ids:
                raise ValueError("origin_kind='control_plane' cannot mutate resource_reservations")
            if self.revoked_actor_ids:
                raise ValueError("origin_kind='control_plane' cannot revoke actor ACLs directly")

        seen_ids: set[str] = set()
        for ew in self.entity_writes:
            if ew.entity_id in seen_ids:
                raise ValueError(f"Duplicate EntityWrite for entity_id={ew.entity_id!r}")
            seen_ids.add(ew.entity_id)
            if ew.entity_id not in self.expected_versions:
                raise ValueError(
                    f"EntityWrite {ew.entity_id!r} must declare its version in expected_versions"
                )
        for ent_id, ver in self.expected_versions.items():
            if type(ver) is not int or ver < 0:
                raise ValueError(f"Invalid expected version for {ent_id!r}: {ver!r}")

    def payload_sha256(self) -> str:
        """Canonical business-payload digest for idempotency (excludes transient worker_epoch)."""
        return canonical_sha256(
            {
                "company_id": self.company_id,
                "actor_id": self.actor_id,
                "actor_kind": self.actor_kind,
                "origin_kind": self.origin_kind,
                "observed_seq": self.observed_seq,
                "occurred_at": self.occurred_at,
                "tool_name": self.tool_name,
                "expected_versions": self.expected_versions,
                "entity_writes": self.entity_writes,
                "edge_writes": self.edge_writes,
                "obligation_writes": self.obligation_writes,
                "outbox_writes": self.outbox_writes,
                "events": self.events,
                "reservations": self.reservations,
                "cancel_reservation_ids": self.cancel_reservation_ids,
                "group_membership_writes": self.group_membership_writes,
                "revoked_actor_ids": self.revoked_actor_ids,
                "scheduled_events": self.scheduled_events,
                "complete_scheduled_dedup_tokens": self.complete_scheduled_dedup_tokens,
                "intervention_write": self.intervention_write,
                "config_patch": self.config_patch,
                "sim_cost_minutes": self.sim_cost_minutes,
                "is_measurable_act": self.is_measurable_act,
                "status": self.status,
            }
        )


@dataclass(frozen=True)
class CommandReceipt:
    company_id: UUID
    command_id: str
    payload_sha256: str
    status: ReceiptStatus
    commit_seq: int | None
    error_code: str | None
    event_ordinals: tuple[int, ...]
    written_versions: dict[str, int]
    result: dict[str, Any]
    replayed: bool = False
