"""Built-in ``knowledge_collab`` DomainPack facade (TC-08 / TC-16).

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
from pgcompany.domains._common import normalize_optional_arguments
from pgcompany.domains.knowledge_collab._comments import (
    compile_comment_on_document,
    compile_delete_document_comment,
)
from pgcompany.domains.knowledge_collab._documents import (
    compile_publish_document,
    compile_rename_document,
    compile_update_document_acl,
)
from pgcompany.domains.knowledge_collab._governance import (
    compile_approve_request,
    compile_manage_group_membership,
)
from pgcompany.domains.knowledge_collab._meetings import (
    compile_cancel_meeting,
    compile_complete_meeting,
    compile_publish_meeting_transcript,
    compile_schedule_meeting,
)
from pgcompany.domains.knowledge_collab._messaging import (
    compile_read_record,
    compile_send_message,
)
from pgcompany.domains.knowledge_collab.entities import (
    KNOWLEDGE_COLLAB_EDGE_KINDS,
    KNOWLEDGE_COLLAB_ENTITY_TYPES,
)
from pgcompany.domains.knowledge_collab.rules import SemanticWriteChecker
from pgcompany.domains.knowledge_collab.shells import CANONICAL_TOOLS
from pgcompany.domains.knowledge_collab.venues import compile_record_venue_action
from pgcompany.kernel.domain_pack import default_is_tool_authorized

_ToolHandler = Callable[[ToolCompileContext, dict[str, Any]], CompiledToolAction]

_PLAIN_HANDLERS: dict[str, _ToolHandler] = {
    "read_record": compile_read_record,
    "update_document_acl": compile_update_document_acl,
    "rename_document": compile_rename_document,
    "comment_on_document": compile_comment_on_document,
    "delete_document_comment": compile_delete_document_comment,
    "schedule_meeting": compile_schedule_meeting,
    "cancel_meeting": compile_cancel_meeting,
    "complete_meeting": compile_complete_meeting,
    "approve_request": compile_approve_request,
    "manage_group_membership": compile_manage_group_membership,
}


_TOOL_REQUIRED_FIELDS: dict[str, frozenset[str]] = {
    spec.canonical_name: frozenset(spec.default_shell.parameters_schema.get("required") or ())
    for spec in CANONICAL_TOOLS
}
_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    spec.canonical_name: spec.default_shell.parameters_schema for spec in CANONICAL_TOOLS
}


class KnowledgeCollabPack:
    """Built-in general knowledge collaboration ``DomainPack``."""

    def __init__(self, *, semantic_checker: SemanticWriteChecker | None = None) -> None:
        self._semantic_checker = semantic_checker

    @property
    def pack_id(self) -> str:
        return "knowledge_collab"

    @property
    def pack_version(self) -> str:
        return "0.1.0"

    @property
    def entity_types(self) -> tuple[str, ...]:
        return KNOWLEDGE_COLLAB_ENTITY_TYPES

    @property
    def edge_kinds(self) -> tuple[str, ...]:
        return KNOWLEDGE_COLLAB_EDGE_KINDS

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
        req_fields = _TOOL_REQUIRED_FIELDS.get(canonical_tool_name)
        if req_fields is not None:
            clean_args, norm_err = normalize_optional_arguments(
                canonical_args,
                required_fields=req_fields,
                parameters_schema=_TOOL_SCHEMAS.get(canonical_tool_name),
            )
            if norm_err is not None:
                return norm_err
        else:
            clean_args = canonical_args

        if canonical_tool_name == "send_message":
            return compile_send_message(ctx, clean_args, semantic_checker=self._semantic_checker)
        if canonical_tool_name == "publish_document":
            return compile_publish_document(
                ctx, clean_args, semantic_checker=self._semantic_checker
            )
        if canonical_tool_name == "publish_meeting_transcript":
            return compile_publish_meeting_transcript(
                ctx, clean_args, semantic_checker=self._semantic_checker
            )
        if canonical_tool_name == "record_venue_action":
            return compile_record_venue_action(
                ctx, clean_args, semantic_checker=self._semantic_checker
            )
        handler = _PLAIN_HANDLERS.get(canonical_tool_name)
        if handler is None:
            return CompiledToolAction.reject(
                ERR_UNKNOWN_TOOL, f"Unsupported tool {canonical_tool_name!r}"
            )
        return handler(ctx, clean_args)
