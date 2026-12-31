"""Layered canonical tool specs and default Agent-facing shells for ``supply_chain`` (TC-P0).

Third heterogeneous built-in ``DomainPack`` (procurement, vendor quotes, purchase-order approvals,
inventory allocations, and exclusive warehouse dock reservations) proving full kernel neutrality
for cross-domain OOD evaluation and RLVR generalization.
"""

from __future__ import annotations

from pgcompany.contracts.tools import CanonicalToolSpec, ToolShellSpec
from pgcompany.domains._common import make_nullable_canonical_tools

_RAW_CANONICAL_TOOLS: tuple[CanonicalToolSpec, ...] = (
    CanonicalToolSpec(
        canonical_name="read_record",
        kind="read",
        allowed_actor_kinds=("internal", "external"),
        default_shell=ToolShellSpec(
            canonical_name="read_record",
            exposed_name="read_record",
            description="Read a single supply-chain record visible to the current actor.",
            parameters_schema={
                "type": "object",
                "properties": {"entity_id": {"type": "string", "minLength": 1}},
                "required": ["entity_id"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="issue_rfq",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="issue_rfq",
            exposed_name="issue_rfq",
            description=(
                "Issue or revise a Request for Quotation (RFQ) with an explicit budget cap and "
                "ACL visibility (supports optimistic locking via expected_version)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "rfq_id": {"type": "string", "minLength": 1},
                    "title": {"type": "string", "minLength": 1},
                    "body": {"type": "string", "minLength": 1},
                    "budget_cap_usd": {"type": "number", "exclusiveMinimum": 0},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "group", "custom"],
                    },
                    "group_id": {"type": "string"},
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "available_at": {"type": "string"},
                    "expected_version": {"type": "integer", "minimum": 0},
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["rfq_id", "title", "body", "budget_cap_usd"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="submit_vendor_quote",
        kind="write",
        allowed_actor_kinds=("internal", "external"),
        default_shell=ToolShellSpec(
            canonical_name="submit_vendor_quote",
            exposed_name="submit_vendor_quote",
            description=(
                "Submit or revise a vendor quotation linked to an authorized RFQ "
                "(external vendors can submit quotes without receiving @internal access)."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "quote_id": {"type": "string", "minLength": 1},
                    "rfq_id": {"type": "string", "minLength": 1},
                    "quoted_amount_usd": {"type": "number", "exclusiveMinimum": 0},
                    "lead_time_days": {"type": "integer", "minimum": 1},
                    "notes": {"type": "string", "minLength": 1},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "group", "custom"],
                    },
                    "group_id": {"type": "string"},
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "expected_version": {"type": "integer", "minimum": 0},
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["quote_id", "rfq_id", "quoted_amount_usd", "lead_time_days", "notes"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="approve_purchase_order",
        kind="write",
        allowed_actor_kinds=("internal",),
        required_capabilities=("procurement_approver",),
        default_shell=ToolShellSpec(
            canonical_name="approve_purchase_order",
            exposed_name="approve_purchase_order",
            description=(
                "Approve a purchase order against an authorized RFQ and vendor quote; enforces "
                "budget cap ceiling and optionally closes the linked procurement obligation."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "po_id": {"type": "string", "minLength": 1},
                    "rfq_id": {"type": "string", "minLength": 1},
                    "quote_id": {"type": "string", "minLength": 1},
                    "approved_amount_usd": {"type": "number", "exclusiveMinimum": 0},
                    "rationale": {"type": "string", "minLength": 1},
                    "obligation_id": {"type": "string"},
                    "close_obligation_id": {"type": "string"},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "group", "custom"],
                    },
                    "group_id": {"type": "string"},
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "expected_version": {"type": "integer", "minimum": 0},
                },
                "required": ["po_id", "rfq_id", "quote_id", "approved_amount_usd", "rationale"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="allocate_inventory_lot",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="allocate_inventory_lot",
            exposed_name="allocate_inventory_lot",
            description=(
                "Create or adjust an inventory lot allocation with optimistic version locking "
                "and capacity bounds."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "lot_id": {"type": "string", "minLength": 1},
                    "sku": {"type": "string", "minLength": 1},
                    "warehouse_code": {"type": "string", "minLength": 1},
                    "allocated_units": {"type": "integer", "minimum": 0},
                    "max_units": {"type": "integer", "minimum": 1},
                    "notes": {"type": "string"},
                    "visibility": {
                        "type": "string",
                        "enum": ["internal", "private", "group", "custom"],
                    },
                    "group_id": {"type": "string"},
                    "shared_with": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "expected_version": {"type": "integer", "minimum": 0},
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["lot_id", "sku", "warehouse_code", "allocated_units"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="reserve_warehouse_dock",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="reserve_warehouse_dock",
            exposed_name="reserve_warehouse_dock",
            description=(
                "Reserve an exclusive warehouse loading dock window backed by PostgreSQL "
                "tstzrange exclusion constraints."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "slot_id": {"type": "string", "minLength": 1},
                    "dock_id": {"type": "string", "minLength": 1},
                    "start_at": {"type": "string", "minLength": 1},
                    "end_at": {"type": "string", "minLength": 1},
                    "carrier_name": {"type": "string", "minLength": 1},
                    "po_id": {"type": "string"},
                    "close_obligation_id": {"type": "string"},
                },
                "required": ["slot_id", "dock_id", "start_at", "end_at", "carrier_name"],
                "additionalProperties": False,
            },
        ),
    ),
    CanonicalToolSpec(
        canonical_name="cancel_warehouse_dock",
        kind="write",
        allowed_actor_kinds=("internal",),
        default_shell=ToolShellSpec(
            canonical_name="cancel_warehouse_dock",
            exposed_name="cancel_warehouse_dock",
            description="Cancel a future warehouse loading dock reservation.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "slot_id": {"type": "string", "minLength": 1},
                    "reason": {"type": "string", "minLength": 1},
                },
                "required": ["slot_id", "reason"],
                "additionalProperties": False,
            },
        ),
    ),
)

CANONICAL_TOOLS: tuple[CanonicalToolSpec, ...] = make_nullable_canonical_tools(_RAW_CANONICAL_TOOLS)
