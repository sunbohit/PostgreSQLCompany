"""Built-in ``knowledge_collab`` DomainPack facade (TC-08).

Strictly adheres to ``R5-DOMAINS-ISOLATED``: depends ONLY on ``pgcompany.contracts.*``,
``pgcompany.kernel.domain_pack``, and its own subpack — zero ``store/`` or ``simulation/``
imports.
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
from pgcompany.domains.knowledge_collab._documents import (
    compile_publish_document,
    compile_update_document_acl,
)
from pgcompany.domains.knowledge_collab._governance import (
    compile_approve_request,
    compile_complete_meeting,
    compile_manage_group_membership,
    compile_schedule_meeting,
)
from pgcompany.domains.knowledge_collab._messaging import (
    compile_read_record,
    compile_send_message,
)
from pgcompany.domains.knowledge_collab.shells import CANONICAL_TOOLS
from pgcompany.kernel.domain_pack import default_is_tool_authorized

_ToolHandler = Callable[[ToolCompileContext, dict[str, Any]], CompiledToolAction]

_TOOL_HANDLERS: dict[str, _ToolHandler] = {
    "read_record": compile_read_record,
    "send_message": compile_send_message,
    "publish_document": compile_publish_document,
    "update_document_acl": compile_update_document_acl,
    "schedule_meeting": compile_schedule_meeting,
    "complete_meeting": compile_complete_meeting,
    "approve_request": compile_approve_request,
    "manage_group_membership": compile_manage_group_membership,
}


class KnowledgeCollabPack:
    """Built-in general knowledge collaboration ``DomainPack``."""

    @property
    def pack_id(self) -> str:
        return "knowledge_collab"

    @property
    def pack_version(self) -> str:
        return "0.1.0"

    @property
    def entity_types(self) -> tuple[str, ...]:
        return ("message", "document", "meeting", "meeting_minutes", "approval_request")

    @property
    def edge_kinds(self) -> tuple[str, ...]:
        return ("attaches", "replies_to", "mentions", "reports_to", "minutes_of")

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
        return handler(ctx, canonical_args)
