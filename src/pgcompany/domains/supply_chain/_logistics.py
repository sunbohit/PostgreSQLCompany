"""Inventory allocation and exclusive warehouse dock compilers for ``supply_chain`` (TC-P0)."""

from __future__ import annotations

import uuid
from typing import Any

from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    KernelCommand,
    ReservationSpec,
)
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ERR_VERSION_CONFLICT,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains._common import compile_optional_obligation_closure
from pgcompany.domains.supply_chain._helpers import (
    extract_str_list,
    non_empty_str,
    non_neg_int,
    parse_aware_iso,
    resolve_supply_acl,
)


def compile_allocate_inventory_lot(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    lot_id = non_empty_str(args.get("lot_id"))
    sku = non_empty_str(args.get("sku"))
    wh = non_empty_str(args.get("warehouse_code"))
    units = non_neg_int(args.get("allocated_units"))
    visibility = non_empty_str(args.get("visibility")) or "internal"
    group_id = non_empty_str(args.get("group_id"))
    shared_with = extract_str_list(args.get("shared_with"))
    if lot_id is None or sku is None or wh is None or units is None or shared_with is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "allocate_inventory_lot requires lot_id, sku, warehouse_code, and allocated_units >= 0",
        )

    head = ctx.fetch_authorized_entity_head(lot_id)
    if head is None and ctx.entity_exists_any_version(lot_id):
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head is not None and head.entity_type != "inventory_lot":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            f"Entity {lot_id!r} is a {head.entity_type!r}, not an 'inventory_lot'",
        )

    raw_max = args.get("max_units")
    existing_max = head.metadata.get("max_units") if head is not None else None
    max_units: int | None = None
    if raw_max is not None:
        if type(raw_max) is not int or raw_max < 1:
            return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "max_units must be >= 1")
        if (
            head is not None
            and type(existing_max) is int
            and existing_max >= 1
            and raw_max > existing_max
            and "procurement_approver" not in ctx.actor.capabilities()
        ):
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION,
                f"Cannot raise max_units from {existing_max} to {raw_max} without "
                "'procurement_approver' capability",
            )
        max_units = raw_max
    elif type(existing_max) is int and existing_max >= 1:
        max_units = existing_max
    if max_units is not None and units > max_units:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"allocated_units={units} exceeds max_units={max_units}"
        )

    cur_ver = head.version if head is not None else 0
    raw_exp = args.get("expected_version")
    if raw_exp is not None:
        exp = non_neg_int(raw_exp)
        if exp is None or exp != cur_ver:
            return CompiledToolAction.reject(
                ERR_VERSION_CONFLICT,
                f"Version conflict on {lot_id!r}: expected v{raw_exp}, head is v{cur_ver}",
            )

    acl_tokens, parent_id, parent_title, rej = resolve_supply_acl(
        ctx, visibility=visibility, group_id=group_id, shared_with=shared_with
    )
    if rej is not None:
        return rej

    notes = str(args.get("notes") or f"Allocated {units} units of {sku} at {wh}.")
    next_ver = cur_ver + 1
    meta: dict[str, Any] = {
        "sku": sku,
        "warehouse_code": wh,
        "allocated_units": units,
        "visibility": visibility,
    }
    if max_units is not None:
        meta["max_units"] = max_units
    title = f"Inventory Lot {lot_id} ({sku} @ {wh})"
    ew = EntityWrite(
        entity_id=lot_id,
        entity_type="inventory_lot",
        title=title,
        body_text=notes,
        acl_tokens=acl_tokens,
        parent_entity_id=parent_id,
        parent_title=parent_title,
        available_at=ctx.as_of,
        metadata=meta,
    )
    ob_write, ob_err = compile_optional_obligation_closure(ctx, args.get("close_obligation_id"))
    if ob_err is not None:
        return ob_err

    cmd = KernelCommand(
        company_id=ctx.company_id,
        command_id=ctx.command_id,
        worker_epoch=ctx.worker_epoch,
        actor_id=ctx.actor.actor_id,
        actor_kind=ctx.actor.actor_kind,
        origin_kind=ctx.origin_kind,
        observed_seq=ctx.observed_seq,
        occurred_at=ctx.as_of,
        tool_name="allocate_inventory_lot",
        is_measurable_act=True,
        expected_versions={lot_id: cur_ver},
        entity_writes=(ew,),
        obligation_writes=(ob_write,) if ob_write is not None else (),
        events=(
            EventSpec(
                event_type="inventory_lot_allocated",
                entity_refs=(lot_id,),
                payload={"lot_id": lot_id, "sku": sku, "allocated_units": units},
            ),
        ),
    )
    extra_lot: dict[str, Any] = {"entity_id": lot_id, "lot_id": lot_id, "version": next_ver}
    if ob_write is not None:
        extra_lot["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_lot)


def compile_reserve_warehouse_dock(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    slot_id = non_empty_str(args.get("slot_id"))
    dock_id = non_empty_str(args.get("dock_id"))
    carrier = non_empty_str(args.get("carrier_name"))
    start_at = parse_aware_iso(args.get("start_at"))
    end_at = parse_aware_iso(args.get("end_at"))
    po_id = non_empty_str(args.get("po_id"))
    if (
        slot_id is None
        or dock_id is None
        or carrier is None
        or start_at is None
        or end_at is None
        or not (start_at < end_at)
        or start_at < ctx.as_of
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "reserve_warehouse_dock requires slot_id, dock_id, carrier_name, and "
            "as_of <= start_at < end_at",
        )

    if ctx.entity_exists_any_version(slot_id):
        if ctx.read_authorized_entity(slot_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Shipment slot {slot_id!r} already exists"
        )

    edges: tuple[EdgeWrite, ...] = ()
    if po_id is not None:
        po_head = ctx.fetch_authorized_entity_head(po_id)
        if po_head is None or po_head.entity_type != "purchase_order":
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        edges = (
            EdgeWrite(
                src_entity_id=slot_id,
                edge_kind="fulfills",
                dst_entity_id=po_id,
                available_at=ctx.as_of,
            ),
        )

    actor_tok = ctx.get_actor_token(ctx.actor.actor_id)
    internal_tok = ctx.get_internal_token()
    if actor_tok is None or internal_tok is None:
        return CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE)

    res_id = uuid.uuid5(ctx.company_id, f"{ctx.command_id}:dock:{dock_id}")
    meta = {
        "status": "scheduled",
        "dock_id": dock_id,
        "carrier_name": carrier,
        "start_at": start_at.isoformat(),
        "end_at": end_at.isoformat(),
        "reservation_id": str(res_id),
        "po_id": po_id,
    }
    title = f"Dock Slot {slot_id} ({dock_id})"
    body = (
        f"Carrier {carrier} booked {dock_id} from {start_at.isoformat()} to {end_at.isoformat()}."
    )
    ew = EntityWrite(
        entity_id=slot_id,
        entity_type="shipment_slot",
        title=title,
        body_text=body,
        acl_tokens=tuple(sorted({internal_tok, actor_tok})),
        available_at=ctx.as_of,
        metadata=meta,
    )
    ob_write, ob_err = compile_optional_obligation_closure(ctx, args.get("close_obligation_id"))
    if ob_err is not None:
        return ob_err

    cmd = KernelCommand(
        company_id=ctx.company_id,
        command_id=ctx.command_id,
        worker_epoch=ctx.worker_epoch,
        actor_id=ctx.actor.actor_id,
        actor_kind=ctx.actor.actor_kind,
        origin_kind=ctx.origin_kind,
        observed_seq=ctx.observed_seq,
        occurred_at=ctx.as_of,
        tool_name="reserve_warehouse_dock",
        is_measurable_act=True,
        expected_versions={slot_id: 0},
        entity_writes=(ew,),
        edge_writes=edges,
        obligation_writes=(ob_write,) if ob_write is not None else (),
        reservations=(
            ReservationSpec(
                reservation_id=res_id,
                resource_id=dock_id,
                start_at=start_at,
                end_at=end_at,
                activity_kind="warehouse_dock",
                owner_event_id=f"shipment_slot:{slot_id}",
            ),
        ),
        events=(
            EventSpec(
                event_type="warehouse_dock_reserved",
                entity_refs=(slot_id,),
                payload={"slot_id": slot_id, "dock_id": dock_id, "reservation_id": str(res_id)},
            ),
        ),
    )
    extra_dock: dict[str, Any] = {
        "entity_id": slot_id,
        "slot_id": slot_id,
        "reservation_id": str(res_id),
    }
    if ob_write is not None:
        extra_dock["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_dock)


def compile_cancel_warehouse_dock(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    slot_id = non_empty_str(args.get("slot_id"))
    reason = non_empty_str(args.get("reason"))
    if slot_id is None or reason is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "cancel_warehouse_dock requires slot_id and reason"
        )
    head = ctx.fetch_authorized_entity_head(slot_id)
    if head is None or head.entity_type != "shipment_slot":
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.metadata.get("status") == "cancelled":
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Shipment slot {slot_id!r} is already cancelled"
        )
    if (
        ctx.actor.actor_id != head.actor_id
        and "procurement_approver" not in ctx.actor.capabilities()
    ):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            "Only the booking creator or a procurement_approver can cancel a dock slot",
        )

    booked_start = parse_aware_iso(head.metadata.get("start_at"))
    if booked_start is not None and booked_start <= ctx.as_of:
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY,
            f"Cannot cancel dock slot {slot_id!r} that already started at "
            f"{booked_start.isoformat()}",
        )

    raw_rid = head.metadata.get("reservation_id")
    cancel_ids: tuple[uuid.UUID, ...] = ()
    if isinstance(raw_rid, str):
        try:
            cancel_ids = (uuid.UUID(raw_rid),)
        except ValueError:
            cancel_ids = ()

    next_ver = head.version + 1
    meta = dict(head.metadata)
    meta["status"] = "cancelled"
    meta["cancel_reason"] = reason
    body = f"{head.body_text}\nCancelled: {reason}"
    ew = EntityWrite(
        entity_id=slot_id,
        entity_type="shipment_slot",
        title=head.title,
        body_text=body,
        acl_tokens=head.acl_tokens,
        parent_entity_id=head.parent_entity_id,
        parent_title=head.parent_title,
        available_at=ctx.as_of,
        metadata=meta,
    )
    cmd = KernelCommand(
        company_id=ctx.company_id,
        command_id=ctx.command_id,
        worker_epoch=ctx.worker_epoch,
        actor_id=ctx.actor.actor_id,
        actor_kind=ctx.actor.actor_kind,
        origin_kind=ctx.origin_kind,
        observed_seq=ctx.observed_seq,
        occurred_at=ctx.as_of,
        tool_name="cancel_warehouse_dock",
        is_measurable_act=True,
        expected_versions={slot_id: head.version},
        entity_writes=(ew,),
        cancel_reservation_ids=cancel_ids,
        events=(
            EventSpec(
                event_type="warehouse_dock_cancelled",
                entity_refs=(slot_id,),
                payload={"slot_id": slot_id, "reason": reason},
            ),
        ),
    )
    return CompiledToolAction.commit(
        cmd,
        extra_result={
            "entity_id": slot_id,
            "slot_id": slot_id,
            "version": next_ver,
            "status": "cancelled",
        },
    )
