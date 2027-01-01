"""Read-only row and terminal-state snapshot models for TC-21 SQL verification."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID


@dataclass(frozen=True)
class CommittedEntityWriteRow:
    """Single immutable ``entity_versions`` row written by a session command (anti-erasure)."""

    entity_id: str
    version: int
    entity_type: str
    title: str
    body_text: str
    metadata: dict[str, Any]
    is_deleted: bool
    commit_seq: int
    command_id: str


@dataclass(frozen=True)
class TerminalEntityRow:
    """Terminal state of an entity evaluated by Leg 1 assertions."""

    entity_id: str
    version: int
    entity_type: str
    title: str
    body_text: str
    metadata: dict[str, Any]
    is_deleted: bool
    commit_seq: int
    available_at: datetime


@dataclass(frozen=True)
class TerminalObligationRow:
    obligation_id: str
    owner_id: str
    requester_id: str | None
    source_entity_id: str | None
    obligation_kind: str
    state: str
    witness_commit_seq: int | None


@dataclass(frozen=True)
class TerminalEdgeRow:
    src_entity_id: str
    edge_kind: str
    dst_entity_id: str
    commit_seq: int
    available_at: datetime
    is_active: bool


@dataclass(frozen=True)
class TerminalReservationRow:
    reservation_id: UUID
    resource_id: str
    activity_kind: str
    owner_event_id: str
    is_active: bool
    created_commit_seq: int
    cancelled_commit_seq: int | None


@dataclass(frozen=True)
class MutatedObligationRef:
    obligation_id: str
    source_entity_id: str | None
    state: str


@dataclass(frozen=True)
class MutatedEdgeRef:
    src_entity_id: str
    edge_kind: str
    dst_entity_id: str
    is_active: bool


@dataclass(frozen=True)
class MutatedReservationRef:
    resource_id: str
    activity_kind: str
    owner_event_id: str
    is_active: bool


@dataclass(frozen=True)
class MutatedGroupRef:
    group_id: str
    member_id: str
    member_kind: str
    is_active: bool


@dataclass(frozen=True)
class ObservedTerminalState:
    """Complete immutable DB snapshot captured in ONE ``REPEATABLE READ READ ONLY`` txn."""

    db_committed_command_ids: tuple[str, ...] = ()
    session_commit_seqs: tuple[int, ...] = ()
    committed_entity_writes: tuple[CommittedEntityWriteRow, ...] = ()
    committed_write_tools: tuple[str, ...] = ()
    rejected_actions: tuple[tuple[str, str], ...] = ()  # (command_id, tool_name)
    mutated_obligations: tuple[MutatedObligationRef, ...] = ()
    mutated_edges: tuple[MutatedEdgeRef, ...] = ()
    mutated_reservations: tuple[MutatedReservationRef, ...] = ()
    mutated_groups: tuple[MutatedGroupRef, ...] = ()
    terminal_entities: dict[str, TerminalEntityRow] = field(default_factory=dict)
    terminal_obligations: dict[str, TerminalObligationRow] = field(default_factory=dict)
    terminal_edges: tuple[TerminalEdgeRow, ...] = ()
    terminal_reservations: tuple[TerminalReservationRow, ...] = ()
    shown_entity_ids: frozenset[str] = field(default_factory=frozenset)
    authorized_entity_ids: frozenset[str] = field(default_factory=frozenset)
    future_only_entity_ids: frozenset[str] = field(default_factory=frozenset)
    unauthorized_existing_entity_ids: frozenset[str] = field(default_factory=frozenset)
    existing_non_agent_created_entity_ids: frozenset[str] = field(default_factory=frozenset)
    authorized_entity_ids_by_seq: Mapping[int, frozenset[str]] = field(default_factory=dict)
    unauthorized_shown_entity_ids: frozenset[str] | None = None
