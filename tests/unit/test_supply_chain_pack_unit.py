"""Offline unit tests for the 3rd built-in heterogeneous DomainPack ``supply_chain`` (TC-P0)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from tests.unit.test_software_eng_pack import _FakeEngCtx

from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ERR_VERSION_CONFLICT,
    ActorIdentity,
    AuthorizedEntityHead,
    GroupInfo,
    ObligationSnapshot,
    RecipientCandidate,
    RecipientResolution,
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

    # D1 regression: valid ObligationState 'waiting' MUST be closeable; terminal 'done' rejected
    ctx_appr.obligations["ob:wait_1"] = ObligationSnapshot(
        obligation_id="ob:wait_1",
        owner_id="actor:dir_ops",
        requester_id="actor:buyer",
        source_entity_id="rfq:motors",
        obligation_kind="task",
        state="waiting",
        due_at=t0 + timedelta(days=1),
        required_artifact="Approve PO",
        witness_commit_seq=None,
        cadence=None,
    )
    ok_wait = pack.compile_tool(
        ctx_appr,
        "approve_purchase_order",
        {
            "po_id": "po:wait_1",
            "rfq_id": "rfq:motors",
            "quote_id": "quote:q1",
            "approved_amount_usd": 55_000.0,
            "rationale": "Closing waiting obligation.",
            "obligation_id": "ob:wait_1",
        },
    )
    assert ok_wait.kind == "command" and ok_wait.command is not None
    assert ok_wait.command.obligation_writes[0].state == "done"

    ctx_appr.obligations["ob:done_1"] = ObligationSnapshot(
        obligation_id="ob:done_1",
        owner_id="actor:dir_ops",
        requester_id="actor:buyer",
        source_entity_id="rfq:motors",
        obligation_kind="task",
        state="done",
        due_at=t0 + timedelta(days=1),
        required_artifact="Already closed",
        witness_commit_seq=3,
        cadence=None,
    )
    rej_done = pack.compile_tool(
        ctx_appr,
        "approve_purchase_order",
        {
            "po_id": "po:done_1",
            "rfq_id": "rfq:motors",
            "quote_id": "quote:q1",
            "approved_amount_usd": 55_000.0,
            "rationale": "Cannot reopen terminal obligation.",
            "obligation_id": "ob:done_1",
        },
    )
    assert rej_done.kind == "rejected" and rej_done.error_code == ERR_IMMUTABLE_ENTITY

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


def test_harden_supply_chain_cross_type_backdate_cross_rfq_self_approve_obligations_and_acl() -> (
    None
):
    """Hardening regressions for Probes 3, 4, 5, 6, 7 + full group/custom ACL helper coverage."""
    cid = uuid.uuid4()
    t0 = datetime(2026, 10, 5, 10, 0, tzinfo=UTC)
    pack = SupplyChainPack()
    approver, buyer, vendor = _actors(cid)

    ctx_appr = _FakeEngCtx(
        company_id=cid,
        actor=approver,
        as_of=t0,
        actor_tokens={"actor:dir_ops": 10, "actor:buyer": 20, "actor:vendor": 30},
        groups={
            "space:proc": GroupInfo(cid, "space:proc", "space", "Procurement", 101, {}),
            "space:secret": GroupInfo(cid, "space:secret", "space", "Secret", 102, {}),
        },
        memberships={("actor:dir_ops", "space:proc")},
        recipients={
            "actor:buyer": RecipientResolution(
                status="resolved",
                query="actor:buyer",
                candidate=RecipientCandidate("actor:buyer", "actor", "Buyer", "internal"),
            ),
            "space:proc": RecipientResolution(
                status="resolved",
                query="space:proc",
                candidate=RecipientCandidate("space:proc", "space", "Procurement", None),
            ),
            "ambig": RecipientResolution(status="ambiguous", query="ambig", ambiguous_count=2),
        },
    )
    ctx_appr.heads["lot:existing"] = _head(
        "lot:existing",
        "inventory_lot",
        "Existing Lot",
        "Safety stock",
        acl_tokens=(1, 10),
        metadata={
            "sku": "SKU-X",
            "warehouse_code": "WH-1",
            "allocated_units": 50,
            "max_units": 100,
        },
    )
    ctx_appr.heads["rfq:small"] = _head(
        "rfq:small",
        "rfq",
        "Small RFQ",
        "Small",
        acl_tokens=(1, 10),
        metadata={"budget_cap_usd": 5_000.0},
    )
    ctx_appr.heads["rfq:big"] = _head(
        "rfq:big",
        "rfq",
        "Big RFQ",
        "Big",
        acl_tokens=(1, 10),
        metadata={"budget_cap_usd": 500_000.0},
    )
    ctx_appr.heads["quote:from_small"] = _head(
        "quote:from_small",
        "vendor_quote",
        "Small Quote",
        "Bid $1,000",
        actor_id="actor:vendor",
        acl_tokens=(1, 10),
        metadata={
            "rfq_id": "rfq:small",
            "vendor_actor_id": "actor:vendor",
            "quoted_amount_usd": 1_000.0,
        },
    )
    ctx_appr.heads["quote:own_bid"] = _head(
        "quote:own_bid",
        "vendor_quote",
        "Self Quote",
        "Self bid",
        actor_id="actor:dir_ops",
        acl_tokens=(1, 10),
        metadata={
            "rfq_id": "rfq:big",
            "vendor_actor_id": "actor:dir_ops",
            "quoted_amount_usd": 5_000.0,
        },
    )
    ctx_appr.heads["quote:valid_big"] = _head(
        "quote:valid_big",
        "vendor_quote",
        "Valid Big Quote",
        "Valid bid",
        actor_id="actor:vendor",
        acl_tokens=(1, 10),
        metadata={
            "rfq_id": "rfq:big",
            "vendor_actor_id": "actor:vendor",
            "quoted_amount_usd": 20_000.0,
        },
    )

    # Probe 3: Cross-entity-type overwrites rejected across all 4 writers
    assert (
        pack.compile_tool(
            ctx_appr,
            "issue_rfq",
            {"rfq_id": "lot:existing", "title": "Hijack", "body": "x", "budget_cap_usd": 100.0},
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx_appr,
            "submit_vendor_quote",
            {
                "quote_id": "lot:existing",
                "rfq_id": "rfq:small",
                "quoted_amount_usd": 500.0,
                "lead_time_days": 3,
                "notes": "Hijack",
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx_appr,
            "approve_purchase_order",
            {
                "po_id": "lot:existing",
                "rfq_id": "rfq:big",
                "quote_id": "quote:valid_big",
                "approved_amount_usd": 10_000.0,
                "rationale": "Hijack",
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx_appr,
            "allocate_inventory_lot",
            {
                "lot_id": "rfq:small",
                "sku": "SKU",
                "warehouse_code": "WH",
                "allocated_units": 1,
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )

    # Probe 7: Backdated available_at rejected cleanly (never raw DB CheckViolation)
    rej_backdate = pack.compile_tool(
        ctx_appr,
        "issue_rfq",
        {
            "rfq_id": "rfq:backdated",
            "title": "Backdated",
            "body": "Past time",
            "budget_cap_usd": 1000.0,
            "available_at": (t0 - timedelta(days=2)).isoformat(),
        },
    )
    assert rej_backdate.kind == "rejected" and rej_backdate.error_code == ERR_INVALID_ARGUMENTS

    # Probe 5A: Cross-RFQ quote stitch blocked (both inflated AND equal-amount cross-RFQ!)
    rej_cross_rfq = pack.compile_tool(
        ctx_appr,
        "approve_purchase_order",
        {
            "po_id": "po:cross",
            "rfq_id": "rfq:big",
            "quote_id": "quote:from_small",
            "approved_amount_usd": 1_000.0,
            "rationale": "Cross-RFQ splice at exact quoted amount",
        },
    )
    assert rej_cross_rfq.kind == "rejected" and rej_cross_rfq.error_code == ERR_INVALID_ARGUMENTS

    # Probe 5B: Self-approval blocked
    rej_self = pack.compile_tool(
        ctx_appr,
        "approve_purchase_order",
        {
            "po_id": "po:self",
            "rfq_id": "rfq:big",
            "quote_id": "quote:own_bid",
            "approved_amount_usd": 4_000.0,
            "rationale": "Self approval",
        },
    )
    assert rej_self.kind == "rejected" and rej_self.error_code == ERR_UNAUTHORIZED_ACTION

    # Probe 5C: Exceeding vendor's quoted amount blocked even if under RFQ cap
    rej_above_quote = pack.compile_tool(
        ctx_appr,
        "approve_purchase_order",
        {
            "po_id": "po:inflated",
            "rfq_id": "rfq:big",
            "quote_id": "quote:valid_big",
            "approved_amount_usd": 50_000.0,
            "rationale": "Inflated above vendor bid",
        },
    )
    assert (
        rej_above_quote.kind == "rejected" and rej_above_quote.error_code == ERR_INVALID_ARGUMENTS
    )

    # Probe 5D: Obligation owner, state, and source linkage guards
    ctx_appr.obligations["ob:other_owner"] = ObligationSnapshot(
        "ob:other_owner",
        "actor:buyer",
        "actor:dir_ops",
        "quote:valid_big",
        "task",
        "open",
        None,
        "po:x",
        None,
        None,
    )
    ctx_appr.obligations["ob:unrelated_src"] = ObligationSnapshot(
        "ob:unrelated_src",
        "actor:dir_ops",
        "actor:buyer",
        "rfq:small",
        "task",
        "open",
        None,
        "po:x",
        None,
        None,
    )
    ctx_appr.obligations["ob:already_done"] = ObligationSnapshot(
        "ob:already_done",
        "actor:dir_ops",
        "actor:buyer",
        "quote:valid_big",
        "task",
        "done",
        None,
        "po:x",
        3,
        None,
    )
    assert (
        pack.compile_tool(
            ctx_appr,
            "approve_purchase_order",
            {
                "po_id": "po:ob1",
                "rfq_id": "rfq:big",
                "quote_id": "quote:valid_big",
                "approved_amount_usd": 20_000.0,
                "rationale": "ok",
                "obligation_id": "ob:other_owner",
            },
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    assert (
        pack.compile_tool(
            ctx_appr,
            "approve_purchase_order",
            {
                "po_id": "po:ob2",
                "rfq_id": "rfq:big",
                "quote_id": "quote:valid_big",
                "approved_amount_usd": 20_000.0,
                "rationale": "ok",
                "obligation_id": "ob:unrelated_src",
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    assert (
        pack.compile_tool(
            ctx_appr,
            "approve_purchase_order",
            {
                "po_id": "po:ob3",
                "rfq_id": "rfq:big",
                "quote_id": "quote:valid_big",
                "approved_amount_usd": 20_000.0,
                "rationale": "ok",
                "obligation_id": "ob:already_done",
            },
        ).error_code
        == ERR_IMMUTABLE_ENTITY
    )

    # Probe 4: Non-approver raising max_units blocked; approver raising max_units permitted
    ctx_buyer = _FakeEngCtx(company_id=cid, actor=buyer, as_of=t0, actor_tokens={"actor:buyer": 20})
    ctx_buyer.heads["lot:existing"] = ctx_appr.heads["lot:existing"]
    assert (
        pack.compile_tool(
            ctx_buyer,
            "allocate_inventory_lot",
            {
                "lot_id": "lot:existing",
                "sku": "SKU-X",
                "warehouse_code": "WH-1",
                "allocated_units": 99_999,
                "max_units": 99_999,
            },
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    ok_raise = pack.compile_tool(
        ctx_appr,
        "allocate_inventory_lot",
        {
            "lot_id": "lot:existing",
            "sku": "SKU-X",
            "warehouse_code": "WH-1",
            "allocated_units": 150,
            "max_units": 200,
        },
    )
    assert ok_raise.kind == "command"

    # Probe 6: Cancelling already-started/past warehouse dock slot rejected
    ctx_appr.heads["slot:past"] = _head(
        "slot:past",
        "shipment_slot",
        "Past Dock",
        "Booked",
        actor_id="actor:dir_ops",
        acl_tokens=(1, 10),
        metadata={
            "status": "scheduled",
            "start_at": (t0 - timedelta(hours=3)).isoformat(),
            "end_at": (t0 - timedelta(hours=1)).isoformat(),
        },
    )
    rej_past_cancel = pack.compile_tool(
        ctx_appr,
        "cancel_warehouse_dock",
        {"slot_id": "slot:past", "reason": "Too late"},
    )
    assert rej_past_cancel.kind == "rejected" and rej_past_cancel.error_code == ERR_IMMUTABLE_ENTITY

    # Full group & custom ACL helper branch coverage
    ok_grp = pack.compile_tool(
        ctx_appr,
        "issue_rfq",
        {
            "rfq_id": "rfq:grp",
            "title": "Group RFQ",
            "body": "Body",
            "budget_cap_usd": 5000.0,
            "visibility": "group",
            "group_id": "space:proc",
        },
    )
    assert ok_grp.kind == "command" and ok_grp.command is not None
    assert 101 in ok_grp.command.entity_writes[0].acl_tokens
    assert (
        pack.compile_tool(
            ctx_appr,
            "issue_rfq",
            {
                "rfq_id": "rfq:grp_unauth",
                "title": "Secret",
                "body": "Body",
                "budget_cap_usd": 5000.0,
                "visibility": "group",
                "group_id": "space:secret",
            },
        ).error_code
        == ERR_UNAUTHORIZED_ACTION
    )
    assert (
        pack.compile_tool(
            ctx_appr,
            "issue_rfq",
            {
                "rfq_id": "rfq:grp_missing",
                "title": "Missing",
                "body": "Body",
                "budget_cap_usd": 5000.0,
                "visibility": "group",
                "group_id": "space:nope",
            },
        ).error_code
        == ERR_RECIPIENT_NOT_FOUND
    )
    ok_custom = pack.compile_tool(
        ctx_appr,
        "issue_rfq",
        {
            "rfq_id": "rfq:custom",
            "title": "Custom RFQ",
            "body": "Body",
            "budget_cap_usd": 5000.0,
            "visibility": "custom",
            "shared_with": ["actor:buyer", "space:proc"],
        },
    )
    assert ok_custom.kind == "command" and ok_custom.command is not None
    assert set(ok_custom.command.entity_writes[0].acl_tokens) == {10, 20, 101}
    assert (
        pack.compile_tool(
            ctx_appr,
            "issue_rfq",
            {
                "rfq_id": "rfq:custom_ambig",
                "title": "Ambig",
                "body": "Body",
                "budget_cap_usd": 5000.0,
                "visibility": "custom",
                "shared_with": ["ambig"],
            },
        ).error_code
        == ERR_AMBIGUOUS_RECIPIENT
    )
    assert (
        pack.compile_tool(
            ctx_appr,
            "issue_rfq",
            {
                "rfq_id": "rfq:custom_empty",
                "title": "Empty",
                "body": "Body",
                "budget_cap_usd": 5000.0,
                "visibility": "custom",
                "shared_with": [],
            },
        ).error_code
        == ERR_INVALID_ARGUMENTS
    )
    _ = vendor
