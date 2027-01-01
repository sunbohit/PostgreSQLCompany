"""Built-in ``software_eng`` DomainPack facade (TC-17).

Proves genuine kernel domain neutrality: plugs declaratively into ``DomainPackRegistry`` with
ZERO changes to ``kernel/``, existing ``store/``, ``simulation/``, or ``agents/``.
Strictly adheres to ``R5-DOMAINS-ISOLATED`` (zero ``store/``, ``simulation/``, or sibling pack
imports).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pgcompany.contracts.tools import (
    ERR_UNKNOWN_TOOL,
    ActorIdentity,
    CanonicalToolSpec,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains._common import normalize_optional_arguments
from pgcompany.domains.software_eng._issues import (
    compile_create_issue,
    compile_disclose_issue,
    compile_read_record,
)
from pgcompany.domains.software_eng._prs import (
    compile_merge_pull_request,
    compile_open_pull_request,
    compile_submit_code_review,
)
from pgcompany.domains.software_eng._releases_oncall import (
    compile_cancel_oncall_shift,
    compile_create_release,
    compile_schedule_oncall_shift,
)
from pgcompany.domains.software_eng.shells import CANONICAL_TOOLS
from pgcompany.kernel.domain_pack import default_is_tool_authorized

_ToolHandler = Callable[[ToolCompileContext, dict[str, Any]], CompiledToolAction]

_TOOL_HANDLERS: dict[str, _ToolHandler] = {
    "read_record": compile_read_record,
    "create_issue": compile_create_issue,
    "disclose_issue": compile_disclose_issue,
    "open_pull_request": compile_open_pull_request,
    "submit_code_review": compile_submit_code_review,
    "merge_pull_request": compile_merge_pull_request,
    "create_release": compile_create_release,
    "schedule_oncall_shift": compile_schedule_oncall_shift,
    "cancel_oncall_shift": compile_cancel_oncall_shift,
}


_TOOL_REQUIRED_FIELDS: dict[str, frozenset[str]] = {
    spec.canonical_name: frozenset(spec.default_shell.parameters_schema.get("required") or ())
    for spec in CANONICAL_TOOLS
}
_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    spec.canonical_name: spec.default_shell.parameters_schema for spec in CANONICAL_TOOLS
}


class SoftwareEngPack:
    """Built-in software engineering (Issues / PRs / Reviews / Releases / On-call) DomainPack."""

    @property
    def pack_id(self) -> str:
        return "software_eng"

    @property
    def pack_version(self) -> str:
        return "0.1.0"

    @property
    def entity_types(self) -> tuple[str, ...]:
        return ("issue", "pull_request", "code_review", "release", "oncall_shift")

    @property
    def edge_kinds(self) -> tuple[str, ...]:
        return ("fixes", "reviews", "depends_on", "assigned_to", "reports_to")

    def canonical_tools(self) -> tuple[CanonicalToolSpec, ...]:
        return CANONICAL_TOOLS

    def is_tool_authorized(self, actor: ActorIdentity, tool: CanonicalToolSpec) -> bool:
        return default_is_tool_authorized(actor, tool)

    def compile_tool(
        self,
        ctx: ToolCompileContext,
        canonical_tool_name: str,
        canonical_args: dict[str, Any],
    ) -> CompiledToolAction:
        handler = _TOOL_HANDLERS.get(canonical_tool_name)
        if handler is None:
            return CompiledToolAction.reject(
                ERR_UNKNOWN_TOOL, f"Unsupported tool {canonical_tool_name!r}"
            )
        clean_args, norm_err = normalize_optional_arguments(
            canonical_args,
            required_fields=_TOOL_REQUIRED_FIELDS.get(canonical_tool_name, frozenset()),
            parameters_schema=_TOOL_SCHEMAS.get(canonical_tool_name),
        )
        if norm_err is not None:
            return norm_err
        return handler(ctx, clean_args)
