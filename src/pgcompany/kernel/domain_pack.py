"""Domain-agnostic ``DomainPack`` plugin protocol and validated registry (TC-08).

Enforces:
- Zero domain-specific hardcoding inside ``kernel/`` (no ``if domain == ...``).
- Hard registration-time rejection of any pack declaring forbidden raw CRUD tools or
  spoofable system parameters in JSON schemas.
- Deterministic, stably-ordered visible tool listings per actor (Prefix-Cache friendly for
  TC-12) with layered ``ToolShellProfile`` overrides (ready for ``ToolShellRandomizer``).
"""

from __future__ import annotations

from typing import Any, Protocol

from pgcompany.contracts.tools import (
    ActorIdentity,
    CanonicalToolSpec,
    CompiledToolAction,
    ToolCompileContext,
    ToolShellProfile,
    ToolShellSpec,
    is_forbidden_crud_tool_name,
)


class DomainPackError(Exception):
    """Base error for ``DomainPack`` registration and lookup failures."""


class DomainPackRegistrationError(DomainPackError):
    """Raised when a ``DomainPack`` violates kernel safety or uniqueness contracts."""


class DomainPackNotFoundError(DomainPackError):
    """Raised when a company's ``domain_pack`` is not registered."""


class DomainPack(Protocol):
    """Declarative industry/collaboration plugin mounted onto the universal Company Kernel."""

    @property
    def pack_id(self) -> str: ...

    @property
    def pack_version(self) -> str: ...

    @property
    def entity_types(self) -> tuple[str, ...]: ...

    @property
    def edge_kinds(self) -> tuple[str, ...]: ...

    def canonical_tools(self) -> tuple[CanonicalToolSpec, ...]: ...

    def is_tool_authorized(self, actor: ActorIdentity, tool: CanonicalToolSpec) -> bool: ...

    def compile_tool(
        self,
        ctx: ToolCompileContext,
        canonical_tool_name: str,
        canonical_args: dict[str, Any],
    ) -> CompiledToolAction: ...


def default_is_tool_authorized(actor: ActorIdentity, tool: CanonicalToolSpec) -> bool:
    """Standard role/capability authorization predicate reusable by DomainPacks."""
    if not actor.is_active:
        return False
    if actor.actor_kind not in tool.allowed_actor_kinds:
        return False
    if not tool.required_capabilities:
        return True
    actor_caps = actor.capabilities()
    return all(req in actor_caps for req in tool.required_capabilities)


class DomainPackRegistry:
    """Validated in-process registry mapping ``pack_id -> DomainPack``."""

    def __init__(self) -> None:
        self._packs: dict[str, DomainPack] = {}

    def register(self, pack: DomainPack) -> None:
        pack_id = pack.pack_id.strip()
        if not pack_id:
            raise DomainPackRegistrationError("DomainPack.pack_id must be non-empty")
        if pack_id in self._packs:
            raise DomainPackRegistrationError(f"DomainPack {pack_id!r} is already registered")

        tools = pack.canonical_tools()
        if not tools:
            raise DomainPackRegistrationError(
                f"DomainPack {pack_id!r} must declare at least one canonical tool"
            )

        seen_canonical: set[str] = set()
        seen_exposed: set[str] = set()
        for spec in tools:
            if is_forbidden_crud_tool_name(spec.canonical_name):
                raise DomainPackRegistrationError(
                    f"DomainPack {pack_id!r} attempted to register forbidden CRUD tool "
                    f"{spec.canonical_name!r}"
                )
            if is_forbidden_crud_tool_name(spec.default_shell.exposed_name):
                raise DomainPackRegistrationError(
                    f"DomainPack {pack_id!r} attempted to expose forbidden CRUD tool "
                    f"{spec.default_shell.exposed_name!r}"
                )
            if spec.canonical_name in seen_canonical:
                raise DomainPackRegistrationError(
                    f"Duplicate canonical tool {spec.canonical_name!r} in pack {pack_id!r}"
                )
            if spec.default_shell.exposed_name in seen_exposed:
                raise DomainPackRegistrationError(
                    f"Duplicate exposed tool {spec.default_shell.exposed_name!r} in pack "
                    f"{pack_id!r}"
                )
            seen_canonical.add(spec.canonical_name)
            seen_exposed.add(spec.default_shell.exposed_name)

        self._packs[pack_id] = pack

    def get(self, pack_id: str) -> DomainPack:
        pack = self._packs.get(pack_id)
        if pack is None:
            raise DomainPackNotFoundError(
                f"DomainPack {pack_id!r} is not registered (available: {sorted(self._packs)})"
            )
        return pack

    def list_packs(self) -> tuple[str, ...]:
        return tuple(sorted(self._packs))

    def list_visible_tools(
        self,
        pack_id: str,
        actor: ActorIdentity,
        *,
        shell_profile: ToolShellProfile | None = None,
    ) -> tuple[ToolShellSpec, ...]:
        """Return deterministically ordered ``ToolShellSpec`` items authorized for ``actor``."""
        pack = self.get(pack_id)
        profile = shell_profile or ToolShellProfile()
        visible: list[ToolShellSpec] = []
        seen_exposed: set[str] = set()

        for spec in sorted(pack.canonical_tools(), key=lambda s: s.canonical_name):
            if not pack.is_tool_authorized(actor, spec):
                continue
            shell = profile.resolve_shell(spec)
            if is_forbidden_crud_tool_name(shell.exposed_name):
                raise DomainPackRegistrationError(
                    f"Shell profile {profile.profile_id!r} attempted to expose forbidden "
                    f"CRUD tool {shell.exposed_name!r}"
                )
            if shell.exposed_name in seen_exposed:
                raise DomainPackRegistrationError(
                    f"Shell profile {profile.profile_id!r} produced duplicate exposed tool "
                    f"{shell.exposed_name!r}"
                )
            seen_exposed.add(shell.exposed_name)
            visible.append(shell)

        return tuple(visible)
