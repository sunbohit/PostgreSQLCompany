"""Pure reactive multi-turn simulation & recording contracts (TC-31 / R1-CONTRACTS-PURE).

Defines the minimal ``ReactiveResponder`` Protocol and deterministic recording dataclasses
injected into ``LocalEnvSession`` (``pgcompany[core]``) without importing any non-core
implementation (preserving ``R6-PACKAGE-DECOUPLING``).

Command-ID namespace invariant:
- Agent commands inside an episode always use ``<session_id>:...`` and enter
  ``SessionStateSnapshot.committed_command_ids``.
- Reactive colleague/environment branch writes ALWAYS use ``env-react:<session_id>:t<n>``
  (never starting with ``<session_id>:`` and never entering Agent ``committed_command_ids``),
  enabling exact Leg-1 (branch head) vs Leg-2 (Agent-only collateral) verification attribution.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol
from uuid import UUID

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.tools import ToolExecutionReceipt
from pgcompany.contracts.trajectory import ActionProposal, TurnRecord

REACTIVE_COMMAND_ID_PREFIX = "env-react:"
MAX_PRELOADED_CONTEXT_TURNS = 16
MAX_PRELOADED_TURN_CHARS = 4_000


def is_reserved_reactive_command_id(command_id: str) -> bool:
    """Return True if ``command_id`` uses the reserved ``env-react:`` environment namespace."""
    return command_id.strip().lower().startswith(REACTIVE_COMMAND_ID_PREFIX)


def make_reactive_command_id(session_id: str, step_index: int, action_index: int = 0) -> str:
    """Build an isolated ``env-react:<session_id>:t<n>`` command_id for environment writes."""
    if not session_id.strip():
        raise ValueError("session_id must be a non-empty string")
    if type(step_index) is not int or step_index < 1:
        raise ValueError("step_index must be an integer >= 1")
    if type(action_index) is not int or action_index < 0:
        raise ValueError("action_index must be an integer >= 0")
    base = f"{REACTIVE_COMMAND_ID_PREFIX}{session_id}:t{step_index}"
    return base if action_index == 0 else f"{base}:a{action_index}"


@dataclass(frozen=True)
class PreloadedContextTurn:
    """One certified prior multi-turn Q&A exchange for Backward-Context ``reset()`` (TC-31).

    Emitted into the episode trajectory as ``producer='env_returned'`` (``loss_mask=0``) so
    multi-turn pronoun-resolution and condition-reversal prompts never inflate trainable tokens.
    """

    user_message: str
    assistant_reply: str
    turn_label: str = ""

    def __post_init__(self) -> None:
        if not self.user_message.strip():
            raise ValueError("PreloadedContextTurn.user_message must be non-empty")
        if not self.assistant_reply.strip():
            raise ValueError("PreloadedContextTurn.assistant_reply must be non-empty")
        if len(self.user_message) > MAX_PRELOADED_TURN_CHARS:
            raise ValueError(
                f"PreloadedContextTurn.user_message exceeds max length {MAX_PRELOADED_TURN_CHARS}"
            )
        if len(self.assistant_reply) > MAX_PRELOADED_TURN_CHARS:
            raise ValueError(
                "PreloadedContextTurn.assistant_reply exceeds max length "
                f"{MAX_PRELOADED_TURN_CHARS}"
            )
        if len(self.turn_label) > 200:
            raise ValueError("PreloadedContextTurn.turn_label exceeds max length 200")

    def format_content(self, index: int) -> str:
        header = self.turn_label.strip() or f"Prior Context Turn {index}"
        return (
            f"[{header}]\n"
            f"User: {self.user_message.strip()}\n"
            f"Assistant: {self.assistant_reply.strip()}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_message": self.user_message,
            "assistant_reply": self.assistant_reply,
            "turn_label": self.turn_label,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreloadedContextTurn:
        return cls(
            user_message=str(data["user_message"]),
            assistant_reply=str(data["assistant_reply"]),
            turn_label=str(data.get("turn_label", "")),
        )


@dataclass(frozen=True)
class ReactiveBranchToolWrite:
    """One domain-tool write submitted by a colleague/env actor inside an isolated branch."""

    actor_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.actor_id.strip():
            raise ValueError("ReactiveBranchToolWrite.actor_id must be non-empty")
        if not self.tool_name.strip():
            raise ValueError("ReactiveBranchToolWrite.tool_name must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReactiveBranchToolWrite:
        raw_args = data.get("arguments")
        args_dict = dict(raw_args) if isinstance(raw_args, Mapping) else {}
        return cls(
            actor_id=str(data["actor_id"]),
            tool_name=str(data["tool_name"]),
            arguments=args_dict,
        )


@dataclass(frozen=True)
class ReactiveStepContext:
    """Read-only context passed to ``ReactiveResponder.respond()`` after a closed Agent step."""

    session_id: str
    company_id: UUID
    principal_id: str
    domain_pack: str
    step_index: int
    current_seq: int
    as_of: datetime
    proposal: ActionProposal
    receipt: ToolExecutionReceipt | None
    branch: BranchScope | None
    turns: tuple[TurnRecord, ...]


@dataclass(frozen=True)
class ReactiveResponse:
    """Colleague/environment reaction emitted after an Agent step in ``reactive_sim`` mode."""

    reply_text: str | None = None
    responder_actor_id: str | None = None
    branch_writes: tuple[ReactiveBranchToolWrite, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    recorded_from_replay: bool = False

    def __post_init__(self) -> None:
        if self.reply_text is not None and not self.reply_text.strip():
            raise ValueError("ReactiveResponse.reply_text must be None or non-empty")


@dataclass(frozen=True)
class RecordedReactiveEvent:
    """Immutable audit & Prefix-Replay record of one executed ``ReactiveResponse``."""

    step_index: int
    responder_actor_id: str | None
    reply_text: str | None
    branch_writes: tuple[ReactiveBranchToolWrite, ...] = ()
    committed_command_ids: tuple[str, ...] = ()
    resulting_seq: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "responder_actor_id": self.responder_actor_id,
            "reply_text": self.reply_text,
            "branch_writes": [w.to_dict() for w in self.branch_writes],
            "committed_command_ids": list(self.committed_command_ids),
            "resulting_seq": self.resulting_seq,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecordedReactiveEvent:
        raw_writes = data.get("branch_writes") or ()
        writes = tuple(
            ReactiveBranchToolWrite.from_dict(w) for w in raw_writes if isinstance(w, Mapping)
        )
        raw_cids = data.get("committed_command_ids") or ()
        raw_meta = data.get("metadata")
        return cls(
            step_index=int(data["step_index"]),
            responder_actor_id=(
                str(data["responder_actor_id"])
                if data.get("responder_actor_id") is not None
                else None
            ),
            reply_text=str(data["reply_text"]) if data.get("reply_text") is not None else None,
            branch_writes=writes,
            committed_command_ids=tuple(str(c) for c in raw_cids),
            resulting_seq=int(data.get("resulting_seq", 0)),
            metadata=dict(raw_meta) if isinstance(raw_meta, Mapping) else {},
        )


class ReactiveResponder(Protocol):
    """Minimal async Protocol for reactive colleague/user simulation injected into ``EnvSession``.

    Implementations live outside ``pgcompany[core]`` (in ``pgcompany.env_adapters``), preserving
    strict ``R6-PACKAGE-DECOUPLING``.
    """

    async def respond(self, ctx: ReactiveStepContext) -> ReactiveResponse | None: ...


__all__ = [
    "MAX_PRELOADED_CONTEXT_TURNS",
    "MAX_PRELOADED_TURN_CHARS",
    "REACTIVE_COMMAND_ID_PREFIX",
    "PreloadedContextTurn",
    "ReactiveBranchToolWrite",
    "ReactiveResponder",
    "ReactiveResponse",
    "ReactiveStepContext",
    "RecordedReactiveEvent",
    "is_reserved_reactive_command_id",
    "make_reactive_command_id",
]
