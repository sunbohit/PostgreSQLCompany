"""Domain-agnostic tool shell, compile context, and execution receipt contracts (TC-08).

Enforces:
- Strict separation between canonical tool semantics and Agent-exposed ``ToolShellSpec``
  (ready for ``ToolShellRandomizer`` in TC-P3 without changing DomainPack business logic).
- Hard static/runtime ban on exposing raw CRUD / SQL tools to simulated actors.
- Deterministic stripping of spoofed system fields (``sender``, ``actor_id``, ``occurred_at``,
  ``origin_kind``, ``version``, ``worker_epoch``, etc.) so only kernel-trusted identity and
  simulation clock ever reach ``KernelCommand``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, Protocol
from uuid import UUID

from pgcompany.contracts.kernel import (
    ActorKind,
    KernelCommand,
    ObligationKind,
    ObligationState,
    OriginKind,
    ReceiptStatus,
)
from pgcompany.contracts.observation import ObservedRecord

ToolKind = Literal["read", "write", "long_action"]
GroupKind = Literal["org_unit", "team", "mail_group", "channel", "space"]
RecipientStatus = Literal["resolved", "not_found", "ambiguous"]
CompiledActionKind = Literal["command", "read_result", "rejected"]

# Canonical machine-readable error codes (extensible by DomainPacks via str).
ERR_FORBIDDEN_CRUD_TOOL = "FORBIDDEN_CRUD_TOOL"
ERR_UNKNOWN_TOOL = "UNKNOWN_TOOL"
ERR_UNAUTHORIZED_TOOL = "UNAUTHORIZED_TOOL"
ERR_UNAUTHORIZED_ACTION = "UNAUTHORIZED_ACTION"
ERR_INVALID_ARGUMENTS = "INVALID_ARGUMENTS"
ERR_AMBIGUOUS_RECIPIENT = "AMBIGUOUS_RECIPIENT"
ERR_RECIPIENT_NOT_FOUND = "RECIPIENT_NOT_FOUND"
ERR_ATTACHMENT_UNAVAILABLE = "ATTACHMENT_UNAVAILABLE"
ERR_RESOURCE_UNAVAILABLE = "RESOURCE_UNAVAILABLE"
ERR_EMPTY_EDIT_REFUSED = "EMPTY_EDIT_REFUSED"
ERR_NO_ACL_CHANGE = "NO_ACL_CHANGE"
ERR_PATH_CASE_CONFLICT = "PATH_CASE_CONFLICT"
ERR_IMMUTABLE_ENTITY = "IMMUTABLE_ENTITY"
ERR_VERSION_CONFLICT = "VERSION_CONFLICT"
ERR_RESERVATION_CONFLICT = "RESERVATION_CONFLICT"

# Untrusted model argument keys that MUST NEVER be accepted as authoritative identity/clock.
SPOOFABLE_SYSTEM_ARG_KEYS: frozenset[str] = frozenset(
    {
        "actor_id",
        "actor_kind",
        "sender",
        "sender_id",
        "from_actor",
        "from_actor_id",
        "author_id",
        "approver_id",
        "decided_by",
        "occurred_at",
        "committed_at",
        "commit_seq",
        "version",
        "origin_kind",
        "worker_epoch",
    }
)

_FORBIDDEN_CRUD_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(raw_)?sql$", re.IGNORECASE),
    re.compile(r"^(execute|run|query)_sql$", re.IGNORECASE),
    re.compile(r"^db_(insert|update|delete|upsert|write|query|exec|select)$", re.IGNORECASE),
    re.compile(r"^(insert|update|delete|upsert|patch)_(row|record|table|entity)$", re.IGNORECASE),
    re.compile(r"^raw_(create|read|update|delete|insert|upsert|write|patch)$", re.IGNORECASE),
    re.compile(r"^crud_[a-z0-9_]+$", re.IGNORECASE),
    re.compile(r"^table_(insert|update|delete|upsert|write|patch)$", re.IGNORECASE),
    re.compile(r"^write_entity_version$", re.IGNORECASE),
)


_CAMEL_TO_SNAKE_RE = re.compile(r"(?<=[a-z0-9])([A-Z])")
_STRICT_INT_STR_RE = re.compile(r"^[+-]?[0-9]+$")
_STRICT_DECIMAL_STR_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]+|\.[0-9]+)$")


def parse_lossless_int(raw_value: Any) -> tuple[bool, int | None]:
    """Losslessly accept native ``int`` (excluding ``bool``) or exact base-10 integer strings.

    Rejects floats (``10.0``, ``"10.0"``), scientific notation, booleans, currency/units,
    empty strings, and literal null sentinels (``"none"``, ``"null"``, ``"n/a"``, ``"nil"``).
    """
    if type(raw_value) is int:
        return True, raw_value
    if isinstance(raw_value, str):
        s = raw_value.strip()
        if _STRICT_INT_STR_RE.fullmatch(s):
            return True, int(s)
    return False, None


def parse_lossless_number(raw_value: Any) -> tuple[bool, int | float | None]:
    """Losslessly accept native finite ``int``/``float`` (excluding ``bool``) or exact decimal str.

    Rejects ``NaN``/``Infinity``, booleans, currency/units, and literal null sentinels.
    """
    if type(raw_value) is int:
        return True, raw_value
    if type(raw_value) is float:
        return (True, raw_value) if math.isfinite(raw_value) else (False, None)
    if isinstance(raw_value, str):
        s = raw_value.strip()
        if _STRICT_INT_STR_RE.fullmatch(s):
            return True, int(s)
        if _STRICT_DECIMAL_STR_RE.fullmatch(s):
            parsed = float(s)
            if math.isfinite(parsed):
                return True, parsed
    return False, None


def parse_lossless_bool(raw_value: Any) -> tuple[bool, bool | None]:
    """Losslessly accept native ``bool`` or exact ``"true"``/``"false"`` strings (case-folded).

    Rejects ``"1"``/``"0"``, ``"yes"``/``"no"``, ``"none"``/``"null"``, ints, and dirty text.
    """
    if type(raw_value) is bool:
        return True, raw_value
    if isinstance(raw_value, str):
        s = raw_value.strip().lower()
        if s == "true":
            return True, True
        if s == "false":
            return True, False
    return False, None


def _camel_to_snake(name: str) -> str:
    return _CAMEL_TO_SNAKE_RE.sub(r"_\1", name.replace("-", "_")).lower()


def is_forbidden_crud_tool_name(name: str) -> bool:
    """Return True if ``name`` looks like a forbidden raw CRUD or direct SQL tool."""
    cleaned = name.strip()
    if not cleaned:
        return True
    return any(pat.match(cleaned) is not None for pat in _FORBIDDEN_CRUD_PATTERNS)


def _schema_declared_properties(parameters_schema: dict[str, Any]) -> set[str]:
    props = parameters_schema.get("properties")
    if not isinstance(props, dict):
        return set()
    return {str(k).lower() for k in props}


@dataclass(frozen=True)
class ActorIdentity:
    """Kernel-trusted actor row fetched from ``actors`` inside the pre-check transaction."""

    company_id: UUID
    actor_id: str
    actor_kind: ActorKind
    display_name: str
    role_title: str
    timezone: str
    profile: dict[str, Any] = field(default_factory=dict)
    is_active: bool = True

    def capabilities(self) -> frozenset[str]:
        raw = self.profile.get("capabilities", ())
        if isinstance(raw, (list, tuple, set, frozenset)):
            return frozenset(str(item) for item in raw)
        return frozenset()


@dataclass(frozen=True)
class GroupInfo:
    company_id: UUID
    group_id: str
    group_kind: GroupKind
    display_name: str
    acl_token_id: int | None
    rules: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RecipientCandidate:
    target_id: str
    target_kind: Literal["actor", "org_unit", "team", "mail_group", "channel", "space"]
    display_name: str
    actor_kind: ActorKind | None = None


@dataclass(frozen=True)
class RecipientResolution:
    status: RecipientStatus
    query: str
    candidate: RecipientCandidate | None = None
    ambiguous_count: int = 0


@dataclass(frozen=True)
class AuthorizedEntityHead:
    """Authorized entity version at ``(observed_seq, as_of)`` (never peeks ahead at live head)."""

    entity_id: str
    version: int
    entity_type: str
    parent_entity_id: str | None
    parent_title: str
    title: str
    body_text: str
    metadata: dict[str, Any]
    acl_tokens: tuple[int, ...]
    content_sha256: str
    available_at: datetime
    binary_sha256: str | None
    actor_id: str


@dataclass(frozen=True)
class ObligationSnapshot:
    obligation_id: str
    owner_id: str
    requester_id: str
    source_entity_id: str
    obligation_kind: ObligationKind
    state: ObligationState
    due_at: datetime | None
    required_artifact: str | None
    witness_commit_seq: int | None
    cadence: dict[str, Any] | None


@dataclass(frozen=True)
class ToolShellSpec:
    """Agent-facing tool shell decoupled from the underlying canonical command semantics."""

    canonical_name: str
    exposed_name: str
    description: str
    parameters_schema: dict[str, Any]
    arg_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.canonical_name.strip():
            raise ValueError("ToolShellSpec.canonical_name must be non-empty")
        if is_forbidden_crud_tool_name(self.canonical_name):
            raise ValueError(f"Forbidden raw CRUD canonical tool name: {self.canonical_name!r}")
        if is_forbidden_crud_tool_name(self.exposed_name):
            raise ValueError(f"Forbidden raw CRUD exposed tool name: {self.exposed_name!r}")
        bad_props = _schema_declared_properties(self.parameters_schema) & SPOOFABLE_SYSTEM_ARG_KEYS
        if bad_props:
            raise ValueError(
                f"ToolShellSpec {self.exposed_name!r} must not declare spoofable system "
                f"parameters: {sorted(bad_props)}"
            )
        for exposed_key, canonical_key in self.arg_map.items():
            if exposed_key.lower() in SPOOFABLE_SYSTEM_ARG_KEYS:
                raise ValueError(f"arg_map must not expose spoofable key {exposed_key!r}")
            if canonical_key.lower() in SPOOFABLE_SYSTEM_ARG_KEYS:
                raise ValueError(f"arg_map must not map to spoofable key {canonical_key!r}")


@dataclass(frozen=True)
class CanonicalToolSpec:
    """DomainPack declaration of one canonical business tool + its default shell."""

    canonical_name: str
    kind: ToolKind
    default_shell: ToolShellSpec
    allowed_actor_kinds: tuple[ActorKind, ...] = ("internal",)
    required_capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if is_forbidden_crud_tool_name(self.canonical_name):
            raise ValueError(f"Forbidden raw CRUD tool: {self.canonical_name!r}")
        if self.default_shell.canonical_name != self.canonical_name:
            raise ValueError(
                f"default_shell.canonical_name={self.default_shell.canonical_name!r} "
                f"must equal {self.canonical_name!r}"
            )


@dataclass(frozen=True)
class ToolShellProfile:
    """Optional shell overlay (enables TC-P3 ``ToolShellRandomizer`` with zero pack changes)."""

    profile_id: str = "default"
    overrides: dict[str, ToolShellSpec] = field(default_factory=dict)

    def resolve_shell(self, spec: CanonicalToolSpec) -> ToolShellSpec:
        override = self.overrides.get(spec.canonical_name)
        if override is None:
            return spec.default_shell
        if override.canonical_name != spec.canonical_name:
            raise ValueError(
                f"Override shell canonical_name={override.canonical_name!r} does not match "
                f"{spec.canonical_name!r}"
            )
        return override

    def resolve_exposed_call(
        self,
        exposed_name: str,
        canonical_specs: tuple[CanonicalToolSpec, ...],
    ) -> tuple[CanonicalToolSpec, ToolShellSpec] | None:
        for spec in canonical_specs:
            shell = self.resolve_shell(spec)
            if shell.exposed_name == exposed_name:
                return spec, shell
        return None

    @staticmethod
    def translate_arguments(
        shell: ToolShellSpec,
        raw_arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Translate shell aliases to canonical keys, rejecting dual-key alias/canonical hijacks."""
        canonical_args: dict[str, Any] = {}
        ignored_spoofed: list[str] = []
        seen_source_key: dict[str, str] = {}
        for raw_key, value in raw_arguments.items():
            key_str = str(raw_key)
            norm_raw = _camel_to_snake(key_str)
            if (
                key_str.lower() in SPOOFABLE_SYSTEM_ARG_KEYS
                or norm_raw in SPOOFABLE_SYSTEM_ARG_KEYS
            ):
                ignored_spoofed.append(key_str)
                continue
            mapped_key = shell.arg_map.get(key_str, key_str)
            norm_mapped = _camel_to_snake(mapped_key)
            if (
                mapped_key.lower() in SPOOFABLE_SYSTEM_ARG_KEYS
                or norm_mapped in SPOOFABLE_SYSTEM_ARG_KEYS
            ):
                ignored_spoofed.append(key_str)
                continue
            if mapped_key in seen_source_key:
                prev_key = seen_source_key[mapped_key]
                raise ValueError(
                    f"Conflicting duplicate argument for canonical parameter {mapped_key!r}: "
                    f"both {prev_key!r} and {key_str!r} were supplied"
                )
            seen_source_key[mapped_key] = key_str
            canonical_args[mapped_key] = value
        return canonical_args, tuple(sorted(ignored_spoofed))


@dataclass(frozen=True)
class ToolCallRequest:
    """Trusted runtime invocation envelope passed to ``execute_tool``."""

    company_id: UUID
    command_id: str
    worker_epoch: int
    actor_id: str
    observed_seq: int
    as_of: datetime
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    origin_kind: OriginKind = "actor"

    def __post_init__(self) -> None:
        if not self.command_id.strip():
            raise ValueError("ToolCallRequest.command_id must be non-empty")
        if self.worker_epoch < 1:
            raise ValueError("ToolCallRequest.worker_epoch must be >= 1")
        if not self.actor_id.strip():
            raise ValueError("ToolCallRequest.actor_id must be non-empty")
        if self.observed_seq < 0:
            raise ValueError("ToolCallRequest.observed_seq must be >= 0")
        if self.as_of.tzinfo is None:
            raise ValueError("ToolCallRequest.as_of must be timezone-aware")


@dataclass(frozen=True)
class CompiledToolAction:
    """Deterministic output of ``DomainPack.compile_tool`` (read, write command, or rejection)."""

    kind: CompiledActionKind
    command: KernelCommand | None = None
    read_result: dict[str, Any] | None = None
    extra_result: dict[str, Any] = field(default_factory=dict)
    error_code: str | None = None
    error_message: str = ""
    is_measurable_act: bool = True

    def __post_init__(self) -> None:
        if self.kind == "command" and self.command is None:
            raise ValueError("CompiledToolAction(kind='command') requires command")
        if self.kind == "read_result" and self.read_result is None:
            raise ValueError("CompiledToolAction(kind='read_result') requires read_result")
        if self.kind == "rejected" and not self.error_code:
            raise ValueError("CompiledToolAction(kind='rejected') requires error_code")

    @classmethod
    def reject(
        cls,
        error_code: str,
        message: str,
        *,
        is_measurable_act: bool = True,
    ) -> CompiledToolAction:
        return cls(
            kind="rejected",
            error_code=error_code,
            error_message=message,
            is_measurable_act=is_measurable_act,
        )

    @classmethod
    def read(cls, payload: dict[str, Any]) -> CompiledToolAction:
        return cls(kind="read_result", read_result=payload, is_measurable_act=False)

    @classmethod
    def commit(
        cls,
        command: KernelCommand,
        *,
        extra_result: dict[str, Any] | None = None,
    ) -> CompiledToolAction:
        return cls(
            kind="command",
            command=command,
            extra_result=extra_result or {},
            is_measurable_act=command.is_measurable_act,
        )


@dataclass(frozen=True)
class ToolExecutionReceipt:
    """Structured machine-readable receipt returned by ``execute_tool``."""

    company_id: UUID
    command_id: str
    canonical_tool_name: str
    exposed_tool_name: str
    status: ReceiptStatus
    commit_seq: int | None
    error_code: str | None
    message: str
    result: dict[str, Any] = field(default_factory=dict)
    replayed: bool = False


class ToolCompileContext(Protocol):
    """Read-only, kernel-trusted context injected into ``DomainPack.compile_tool``.

    DomainPacks depend solely on this Protocol (zero ``store/`` or ``simulation/`` imports).
    """

    @property
    def company_id(self) -> UUID: ...

    @property
    def command_id(self) -> str: ...

    @property
    def worker_epoch(self) -> int: ...

    @property
    def actor(self) -> ActorIdentity: ...

    @property
    def observed_seq(self) -> int: ...

    @property
    def as_of(self) -> datetime: ...

    @property
    def origin_kind(self) -> OriginKind: ...

    def resolve_recipient(self, ref: str) -> RecipientResolution: ...

    def read_authorized_entity(self, entity_id: str) -> ObservedRecord | None: ...

    def fetch_authorized_entity_head(self, entity_id: str) -> AuthorizedEntityHead | None: ...

    def entity_exists_any_version(self, entity_id: str) -> bool: ...

    def has_case_insensitive_path_conflict(
        self,
        path: str,
        *,
        exclude_entity_id: str | None = None,
        parent_entity_id: str | None = None,
    ) -> bool: ...

    def get_group_info(self, group_id: str) -> GroupInfo | None: ...

    def is_actor_in_group(self, actor_id: str, group_id: str) -> bool: ...

    def get_actor_token(self, actor_id: str) -> int | None: ...

    def get_internal_token(self) -> int | None: ...

    def freeze_mail_group_tokens(self, group_id: str) -> tuple[int, ...]: ...

    def fetch_obligation(self, obligation_id: str) -> ObligationSnapshot | None: ...

    def blob_exists(self, binary_sha256: str) -> bool: ...

    def fetch_actor_identity(self, actor_id: str) -> ActorIdentity | None: ...

    def list_child_entity_heads(
        self,
        parent_entity_id: str,
        *,
        entity_types: Sequence[str] | None = None,
    ) -> tuple[AuthorizedEntityHead, ...]: ...
