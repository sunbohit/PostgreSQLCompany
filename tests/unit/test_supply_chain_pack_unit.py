"""Offline unit tests for the 3rd built-in heterogeneous DomainPack ``supply_chain`` (TC-P0)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from tests.unit.test_software_eng_pack import _FakeEngCtx

from pgcompany.contracts.tools import (
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ERR_VERSION_CONFLICT,
    ActorIdentity,
    AuthorizedEntityHead,
    is_forbidden_crud_tool_name,
)
from pgcompany.domains import build_default_registry
from pgcompany.domains.supply_chain import SupplyChainPack


def _head(
    eid: str,
    etype: str,
    title: str,
    body: str,
    *,
    version: int = 1,
    actor_id: str = "actor:buyer",
    acl_tokens: tuple[int, ...] = (1, 10),
    metadata: dict[str, object] | None = None,
) -> AuthorizedEntityHead:
    return AuthorizedEntityHead(
        entity_id=eid,
        version=version,
        entity_type=etype,
        parent_entity_id=None,
        parent_title="",
        title=title,
        body_text=body,
        content_sha256="a" * 64,
        actor_id=actor_id,
        acl_tokens=acl_tokens,
        available_at=datetime(2026, 10, 5, 10, 0, tzinfo=UTC),
        binary_sha256=None,
        metadata=dict(metadata or {}),
    )


def _actors(cid: uuid.UUID) -> tuple[ActorIdentity, ActorIdentity, ActorIdentity]:
    approver = ActorIdentity(
        cid,
        "actor:dir_ops",
        "internal",
        "Director Ops",
        "VP Supply Chain",
        "UTC",
        {"capabilities": ["procurement_approver"]},
    )
    buyer = ActorIdentity(cid, "actor:buyer", "internal", "Buyer", "Sourcing Specialist", "UTC", {})
    vendor = ActorIdentity(cid, "actor:vendor", "external", "Acme Parts", "Vendor Rep", "UTC", {})
    return approver, buyer, vendor


def test_supply_chain_pack_visible_tools_and_zero_crud_names() -> None:
    reg = build_default_registry()
    pack = reg.get("supply_chain")
    assert isinstance(pack, SupplyChainPack)
    assert set(pack.entity_types) == {
        "rfq",
        "vendor_quote",
        "purchase_order",
        "inventory_lot",
        "shipment_slot",
    }
    for spec in pack.canonical_tools():
        assert not is_forbidden_crud_tool_name(spec.canonical_name)
        assert not is_forbidden_crud_tool_name(spec.default_shell.exposed_name)

    cid = uuid.uuid4()
    approver, buyer, vendor = _actors(cid)
    assert [s.exposed_name for s in reg.list_visible_tools("supply_chain", vendor)] == [
        "read_record",
        "submit_vendor_quote",
    ]
    buyer_tools = [s.exposed_name for s in reg.list_visible_tools("supply_chain", buyer)]
    assert "approve_purchase_order" not in buyer_tools
    approver_tools = [s.exposed_name for s in reg.list_visible_tools("supply_chain", approver)]
    assert "approve_purchase_order" in approver_tools


def test_supply_chain_compilers_enforce_budget_cap_acl_version_and_dock_bounds() -> None:
    cid = uuid.uuid4()
    t0 = datetime(2026, 10, 5, 10, 0, tzinfo=UTC)
    pack = SupplyChainPack()
    approver, buyer, vendor = _actors(cid)

    # 1. External vendor cannot publish @internal RFQ or quote
    ctx_vendor = _FakeEngCtx(
        company_id=cid, actor=vendor, as_of=t0, actor_tokens={"actor:vendor": 30}
    )
    ctx_vendor.heads["rfq:1"] = _head(
        "rfq:1", "rfq", "RFQ 1", "Parts", acl_tokens=(1, 30), metadata={"budget_cap_usd": 50_000.0}
    )
    rej_ext = pack.compile_tool(
        ctx_vendor,
        "submit_vendor_quote",
        {
            "quote_id": "quote:ext_1",
            "rfq_id": "rfq:1",
            "quoted_amount_usd": 40_000.0,
            "lead_time_days": 5,
            "notes": "Bid",
            "visibility": "internal",
        },
    )
    assert rej_ext.kind == "rejected"
    assert rej_ext.error_code in (ERR_UNAUTHORIZED_ACTION, ERR_RESOURCE_UNAVAILABLE)

    # 2. Buyer issues RFQ cleanly; version conflict rejected on stale expected_version
    ctx_buyer = _FakeEngCtx(company_id=cid, actor=buyer, as_of=t0, actor_tokens={"actor:buyer": 20})
    ok_rfq = pack.compile_tool(
        ctx_buyer,
        "issue_rfq",
        {
            "rfq_id": "rfq:motors",
            "title": "Servo Motors",
            "body": "Need 100 units.",
            "budget_cap_usd": 60_000.0,
            "visibility": "internal",
        },
    )
    assert ok_rfq.kind == "command" and ok_rfq.command is not None

    ctx_buyer.heads["rfq:motors"] = _head(
        "rfq:motors",
        "rfq",
        "Servo Motors",
        "Need 100 units.",
        version=1,
        acl_tokens=(1, 20),
        metadata={"budget_cap_usd": 60_000.0, "status": "open"},
    )
    bad_ver = pack.compile_tool(
        ctx_buyer,
        "issue_rfq",
        {
            "rfq_id": "rfq:motors",
            "title": "Servo Motors v2",
            "body": "Updated.",
            "budget_cap_usd": 65_000.0,
            "expected_version": 0,
        },
    )
    assert bad_ver.kind == "rejected" and bad_ver.error_code == ERR_VERSION_CONFLICT

    # 3. Non-approver cannot approve PO; approver blocked if amount exceeds RFQ cap
    ctx_buyer.heads["quote:q1"] = _head(
        "quote:q1",
        "vendor_quote",
        "Quote 1",
        "Bid $75k",
        acl_tokens=(1, 20),
        metadata={"rfq_id": "rfq:motors", "quoted_amount_usd": 75_000.0},
    )
    rej_no_cap = pack.compile_tool(
        ctx_buyer,
        "approve_purchase_order",
        {
            "po_id": "po:1",
            "rfq_id": "rfq:motors",
            "quote_id": "quote:q1",
            "approved_amount_usd": 50_000.0,
            "rationale": "Looks good.",
        },
    )
    assert rej_no_cap.kind == "rejected" and rej_no_cap.error_code == ERR_UNAUTHORIZED_ACTION

    ctx_appr = _FakeEngCtx(
        company_id=cid, actor=approver, as_of=t0, actor_tokens={"actor:dir_ops": 10}
    )
    ctx_appr.heads["rfq:motors"] = _head(
        "rfq:motors",
        "rfq",
        "Servo Motors",
        "Need 100 units.",
        acl_tokens=(1, 10),
        metadata={"budget_cap_usd": 60_000.0, "status": "open"},
    )
    ctx_appr.heads["quote:q1"] = _head(
        "quote:q1",
        "vendor_quote",
        "Quote 1",
        "Bid",
        acl_tokens=(1, 10),
        metadata={"rfq_id": "rfq:motors", "quoted_amount_usd": 55_000.0},
    )
    rej_over = pack.compile_tool(
        ctx_appr,
        "approve_purchase_order",
        {
            "po_id": "po:1",
            "rfq_id": "rfq:motors",
            "quote_id": "quote:q1",
            "approved_amount_usd": 75_000.0,
            "rationale": "Over budget",
        },
    )
    assert rej_over.kind == "rejected" and rej_over.error_code == ERR_INVALID_ARGUMENTS

    ok_po = pack.compile_tool(
        ctx_appr,
        "approve_purchase_order",
        {
            "po_id": "po:1",
            "rfq_id": "rfq:motors",
            "quote_id": "quote:q1",
            "approved_amount_usd": 55_000.0,
            "rationale": "Within RFQ cap.",
        },
    )
    assert ok_po.kind == "command" and ok_po.command is not None
    assert ok_po.command.edge_writes[0].edge_kind == "awards_to"

    # 4. Inventory max_units guard & warehouse dock window/cancellation guard
    rej_inv = pack.compile_tool(
        ctx_buyer,
        "allocate_inventory_lot",
        {
            "lot_id": "lot:1",
            "sku": "SKU-1",
            "warehouse_code": "WH-1",
            "allocated_units": 600,
            "max_units": 500,
        },
    )
    assert rej_inv.kind == "rejected" and rej_inv.error_code == ERR_INVALID_ARGUMENTS

    ok_dock = pack.compile_tool(
        ctx_buyer,
        "reserve_warehouse_dock",
        {
            "slot_id": "slot:1",
            "dock_id": "dock:bay_a",
            "start_at": (t0 + timedelta(hours=1)).isoformat(),
            "end_at": (t0 + timedelta(hours=2)).isoformat(),
            "carrier_name": "FastFreight",
        },
    )
    assert ok_dock.kind == "command" and ok_dock.command is not None
    assert len(ok_dock.command.reservations) == 1

    # Past dock booking rejected
    rej_past = pack.compile_tool(
        ctx_buyer,
        "reserve_warehouse_dock",
        {
            "slot_id": "slot:past",
            "dock_id": "dock:bay_a",
            "start_at": (t0 - timedelta(hours=1)).isoformat(),
            "end_at": (t0 + timedelta(hours=1)).isoformat(),
            "carrier_name": "FastFreight",
        },
    )
    assert rej_past.kind == "rejected" and rej_past.error_code == ERR_INVALID_ARGUMENTS
