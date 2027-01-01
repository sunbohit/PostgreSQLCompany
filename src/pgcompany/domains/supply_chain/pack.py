"""Built-in ``supply_chain`` DomainPack facade (TC-P0).

Third heterogeneous DomainPack (procurement / vendor quotes / PO approvals / inventory / docks),
strictly adhering to ``R5-DOMAINS-ISOLATED`` (depends only on ``contracts/``, ``kernel/``, and its
own subpack).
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
from pgcompany.domains.supply_chain._logistics import (
    compile_allocate_inventory_lot,
    compile_cancel_warehouse_dock,
    compile_reserve_warehouse_dock,
)
from pgcompany.domains.supply_chain._procurement import (
    compile_approve_purchase_order,
    compile_issue_rfq,
    compile_read_record,
    compile_submit_vendor_quote,
)
from pgcompany.domains.supply_chain.shells import CANONICAL_TOOLS
from pgcompany.kernel.domain_pack import default_is_tool_authorized

_ToolHandler = Callable[[ToolCompileContext, dict[str, Any]], CompiledToolAction]

_TOOL_HANDLERS: dict[str, _ToolHandler] = {
    "read_record": compile_read_record,
    "issue_rfq": compile_issue_rfq,
    "submit_vendor_quote": compile_submit_vendor_quote,
    "approve_purchase_order": compile_approve_purchase_order,
    "allocate_inventory_lot": compile_allocate_inventory_lot,
    "reserve_warehouse_dock": compile_reserve_warehouse_dock,
    "cancel_warehouse_dock": compile_cancel_warehouse_dock,
}


_TOOL_REQUIRED_FIELDS: dict[str, frozenset[str]] = {
    spec.canonical_name: frozenset(spec.default_shell.parameters_schema.get("required") or ())
    for spec in CANONICAL_TOOLS
}
_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    spec.canonical_name: spec.default_shell.parameters_schema for spec in CANONICAL_TOOLS
}


class SupplyChainPack:
    """Built-in procurement, inventory, and warehouse logistics DomainPack."""

    @property
    def pack_id(self) -> str:
        return "supply_chain"

    @property
    def pack_version(self) -> str:
        return "0.1.0"

    @property
    def entity_types(self) -> tuple[str, ...]:
        return ("rfq", "vendor_quote", "purchase_order", "inventory_lot", "shipment_slot")

    @property
    def edge_kinds(self) -> tuple[str, ...]:
        return ("quotes_for", "awards_to", "fulfills", "allocated_from", "reports_to")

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
