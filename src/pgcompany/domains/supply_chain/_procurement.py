"""Deterministic procurement compilers (read, RFQ, quote, PO approval) for ``supply_chain``."""

from __future__ import annotations

from typing import Any

from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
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
    positive_finite_float,
    resolve_supply_acl,
)


def compile_read_record(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    entity_id = non_empty_str(args.get("entity_id"))
    if entity_id is None:
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "read_record requires entity_id")
    rec = ctx.read_authorized_entity(entity_id)
    if rec is None:
        return CompiledToolAction.reject(
            ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE, is_measurable_act=False
        )
    return CompiledToolAction.read(
        {
            "entity_id": rec.entity_id,
            "version": rec.version,
            "entity_type": rec.entity_type,
            "title": rec.title,
            "body_text": rec.body_text,
            "summary_snippet": rec.summary_snippet,
            "parent_entity_id": rec.parent_entity_id,
            "parent_title": rec.parent_title,
            "occurred_at": rec.occurred_at.isoformat(),
            "available_at": rec.available_at.isoformat(),
            "effective_time": rec.effective_time.isoformat() if rec.effective_time else None,
            "commit_seq": rec.commit_seq,
            "actor_id": rec.actor_id,
            "metadata": rec.metadata,
            "attachments": [
                {
                    "entity_id": att.entity_id,
                    "version": att.version,
                    "entity_type": att.entity_type,
                    "title": att.title,
                    "binary_sha256": att.binary_sha256,
                }
                for att in rec.attachments
            ],
        }
    )


def compile_issue_rfq(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    rfq_id = non_empty_str(args.get("rfq_id"))
    title = non_empty_str(args.get("title"))
    body = non_empty_str(args.get("body"))
    budget_cap = positive_finite_float(args.get("budget_cap_usd"))
    visibility = non_empty_str(args.get("visibility")) or "internal"
    group_id = non_empty_str(args.get("group_id"))
    shared_with = extract_str_list(args.get("shared_with"))
    if rfq_id is None or title is None or body is None or budget_cap is None or shared_with is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "issue_rfq requires rfq_id, title, body, and positive budget_cap_usd",
        )

    avail_at = ctx.as_of
    if args.get("available_at") is not None:
        parsed = parse_aware_iso(args.get("available_at"))
        if parsed is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "available_at must be a timezone-aware ISO-8601 timestamp"
            )
        avail_at = parsed

    head = ctx.fetch_authorized_entity_head(rfq_id)
    if head is None and ctx.entity_exists_any_version(rfq_id):
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head is not None and head.entity_type != "rfq":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {rfq_id!r} is a {head.entity_type!r}, not an 'rfq'"
        )
    if avail_at < ctx.as_of:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "available_at cannot be earlier than current as_of time"
        )
    if head is not None and avail_at < head.available_at:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "available_at cannot precede the prior version's available_at timestamp",
        )

    cur_ver = head.version if head is not None else 0
    raw_exp = args.get("expected_version")
    if raw_exp is not None:
        exp = non_neg_int(raw_exp)
        if exp is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "expected_version must be a non-negative integer"
            )
        if exp != cur_ver:
            return CompiledToolAction.reject(
                ERR_VERSION_CONFLICT,
                f"Version conflict on {rfq_id!r}: expected v{exp}, head is v{cur_ver}",
            )

    acl_tokens, parent_id, parent_title, rej = resolve_supply_acl(
        ctx, visibility=visibility, group_id=group_id, shared_with=shared_with
    )
    if rej is not None:
        return rej

    next_ver = cur_ver + 1
    meta = {
        "status": "open",
        "budget_cap_usd": budget_cap,
        "visibility": visibility,
        "issuer_id": ctx.actor.actor_id,
    }
    ew = EntityWrite(
        entity_id=rfq_id,
        entity_type="rfq",
        title=title,
        body_text=body,
        acl_tokens=acl_tokens,
        parent_entity_id=parent_id,
        parent_title=parent_title,
        available_at=avail_at,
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
        tool_name="issue_rfq",
        is_measurable_act=True,
        expected_versions={rfq_id: cur_ver},
        entity_writes=(ew,),
        obligation_writes=(ob_write,) if ob_write is not None else (),
        events=(
            EventSpec(
                event_type="rfq_issued",
                entity_refs=(rfq_id,),
                payload={"rfq_id": rfq_id, "version": next_ver, "budget_cap_usd": budget_cap},
            ),
        ),
    )
    extra_rfq: dict[str, Any] = {"entity_id": rfq_id, "rfq_id": rfq_id, "version": next_ver}
    if ob_write is not None:
        extra_rfq["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_rfq)


def compile_submit_vendor_quote(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    quote_id = non_empty_str(args.get("quote_id"))
    rfq_id = non_empty_str(args.get("rfq_id"))
    quoted_usd = positive_finite_float(args.get("quoted_amount_usd"))
    lead_days = args.get("lead_time_days")
    notes = non_empty_str(args.get("notes"))
    shared_with = extract_str_list(args.get("shared_with"))
    if (
        quote_id is None
        or rfq_id is None
        or quoted_usd is None
        or type(lead_days) is not int
        or lead_days < 1
        or notes is None
        or shared_with is None
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "submit_vendor_quote requires quote_id, rfq_id, positive quoted_amount_usd, "
            "lead_time_days >= 1, and notes",
        )

    rfq_head = ctx.fetch_authorized_entity_head(rfq_id)
    if rfq_head is None or rfq_head.entity_type != "rfq":
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)

    head = ctx.fetch_authorized_entity_head(quote_id)
    if head is None and ctx.entity_exists_any_version(quote_id):
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head is not None and head.entity_type != "vendor_quote":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            f"Entity {quote_id!r} is a {head.entity_type!r}, not a 'vendor_quote'",
        )
    if head is not None and head.metadata.get("rfq_id") not in (None, rfq_id):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            f"Vendor quote {quote_id!r} is bound to RFQ {head.metadata.get('rfq_id')!r}, "
            f"cannot reassign to {rfq_id!r}",
        )

    cur_ver = head.version if head is not None else 0
    raw_exp = args.get("expected_version")
    if raw_exp is not None:
        exp = non_neg_int(raw_exp)
        if exp is None or exp != cur_ver:
            return CompiledToolAction.reject(
                ERR_VERSION_CONFLICT,
                f"Version conflict on {quote_id!r}: expected v{raw_exp}, head is v{cur_ver}",
            )

    default_vis = "custom" if ctx.actor.actor_kind == "external" else "internal"
    visibility = non_empty_str(args.get("visibility")) or default_vis
    group_id = non_empty_str(args.get("group_id"))
    if visibility == "custom" and not shared_with:
        shared_with = [rfq_head.actor_id]

    acl_tokens, parent_id, parent_title, rej = resolve_supply_acl(
        ctx, visibility=visibility, group_id=group_id, shared_with=shared_with
    )
    if rej is not None:
        return rej

    next_ver = cur_ver + 1
    title = f"Vendor Quote {quote_id} for {rfq_id}"
    meta = {
        "rfq_id": rfq_id,
        "vendor_actor_id": ctx.actor.actor_id,
        "quoted_amount_usd": quoted_usd,
        "lead_time_days": lead_days,
        "status": "submitted",
        "visibility": visibility,
    }
    ew = EntityWrite(
        entity_id=quote_id,
        entity_type="vendor_quote",
        title=title,
        body_text=notes,
        acl_tokens=acl_tokens,
        parent_entity_id=parent_id or rfq_id,
        parent_title=parent_title or rfq_head.title,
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
        tool_name="submit_vendor_quote",
        is_measurable_act=True,
        expected_versions={quote_id: cur_ver},
        entity_writes=(ew,),
        edge_writes=(
            EdgeWrite(
                src_entity_id=quote_id,
                edge_kind="quotes_for",
                dst_entity_id=rfq_id,
                available_at=ctx.as_of,
            ),
        ),
        obligation_writes=(ob_write,) if ob_write is not None else (),
        events=(
            EventSpec(
                event_type="vendor_quote_submitted",
                entity_refs=(quote_id, rfq_id),
                payload={
                    "quote_id": quote_id,
                    "rfq_id": rfq_id,
                    "quoted_amount_usd": quoted_usd,
                    "version": next_ver,
                },
            ),
        ),
    )
    extra_q: dict[str, Any] = {"entity_id": quote_id, "quote_id": quote_id, "version": next_ver}
    if ob_write is not None:
        extra_q["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_q)


def compile_approve_purchase_order(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    if "procurement_approver" not in ctx.actor.capabilities():
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            "approve_purchase_order requires 'procurement_approver' capability",
        )

    po_id = non_empty_str(args.get("po_id"))
    rfq_id = non_empty_str(args.get("rfq_id"))
    quote_id = non_empty_str(args.get("quote_id"))
    approved_usd = positive_finite_float(args.get("approved_amount_usd"))
    rationale = non_empty_str(args.get("rationale"))
    visibility = non_empty_str(args.get("visibility")) or "internal"
    group_id = non_empty_str(args.get("group_id"))
    shared_with = extract_str_list(args.get("shared_with"))
    if (
        po_id is None
        or rfq_id is None
        or quote_id is None
        or approved_usd is None
        or rationale is None
        or shared_with is None
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "approve_purchase_order requires po_id, rfq_id, quote_id, positive "
            "approved_amount_usd, and rationale",
        )

    rfq_head = ctx.fetch_authorized_entity_head(rfq_id)
    quote_head = ctx.fetch_authorized_entity_head(quote_id)
    if (
        rfq_head is None
        or rfq_head.entity_type != "rfq"
        or quote_head is None
        or quote_head.entity_type != "vendor_quote"
    ):
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)

    quote_rfq_id = quote_head.metadata.get("rfq_id")
    if quote_rfq_id != rfq_id:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            f"Vendor quote {quote_id!r} belongs to RFQ {quote_rfq_id!r}, not {rfq_id!r}",
        )

    vendor_actor = quote_head.metadata.get("vendor_actor_id")
    if ctx.actor.actor_id == quote_head.actor_id or (
        vendor_actor is not None and str(vendor_actor) == ctx.actor.actor_id
    ):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Self-approval of own vendor quote is forbidden"
        )

    raw_cap = rfq_head.metadata.get("budget_cap_usd")
    if (
        isinstance(raw_cap, (int, float))
        and not isinstance(raw_cap, bool)
        and approved_usd > float(raw_cap)
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            f"approved_amount_usd={approved_usd} exceeds RFQ budget_cap_usd={raw_cap}",
        )

    raw_quoted = quote_head.metadata.get("quoted_amount_usd")
    if (
        isinstance(raw_quoted, (int, float))
        and not isinstance(raw_quoted, bool)
        and approved_usd > float(raw_quoted)
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            f"approved_amount_usd={approved_usd} exceeds quoted_amount_usd={raw_quoted}",
        )

    po_head = ctx.fetch_authorized_entity_head(po_id)
    if po_head is None and ctx.entity_exists_any_version(po_id):
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if po_head is not None and po_head.entity_type != "purchase_order":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            f"Entity {po_id!r} is a {po_head.entity_type!r}, not a 'purchase_order'",
        )
    if po_head is not None and po_head.metadata.get("status") == "approved":
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Purchase order {po_id!r} is already approved"
        )

    cur_ver = po_head.version if po_head is not None else 0
    raw_exp = args.get("expected_version")
    if raw_exp is not None:
        exp = non_neg_int(raw_exp)
        if exp is None or exp != cur_ver:
            return CompiledToolAction.reject(
                ERR_VERSION_CONFLICT,
                f"Version conflict on {po_id!r}: expected v{raw_exp}, head is v{cur_ver}",
            )

    acl_tokens, parent_id, parent_title, rej = resolve_supply_acl(
        ctx, visibility=visibility, group_id=group_id, shared_with=shared_with
    )
    if rej is not None:
        return rej

    raw_ob_id = args.get("obligation_id")
    raw_close_ob_id = args.get("close_obligation_id")
    if (
        raw_ob_id is not None
        and raw_close_ob_id is not None
        and str(raw_ob_id).strip() != str(raw_close_ob_id).strip()
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "Specify either obligation_id or close_obligation_id (or identical values), not two "
            "different obligation IDs",
        )
    eff_raw_ob = raw_close_ob_id if raw_close_ob_id is not None else raw_ob_id
    eff_ob_field = "close_obligation_id" if raw_close_ob_id is not None else "obligation_id"
    ob_write, ob_err = compile_optional_obligation_closure(
        ctx,
        eff_raw_ob,
        expected_entity_ids=(rfq_id, quote_id, po_id),
        allow_org_outcome=True,
        missing_error_code=ERR_RESOURCE_UNAVAILABLE,
        terminal_error_code=ERR_IMMUTABLE_ENTITY,
        field_name=eff_ob_field,
    )
    if ob_err is not None:
        return ob_err
    ob_writes: tuple[ObligationWrite, ...] = (ob_write,) if ob_write is not None else ()

    next_ver = cur_ver + 1
    title = po_head.title if po_head is not None else f"Purchase Order {po_id}"
    meta = {
        "status": "approved",
        "rfq_id": rfq_id,
        "quote_id": quote_id,
        "approved_amount_usd": approved_usd,
        "approver_id": ctx.actor.actor_id,
        "vendor_actor_id": str(quote_head.metadata.get("vendor_actor_id", quote_head.actor_id)),
        "visibility": visibility,
    }
    ew = EntityWrite(
        entity_id=po_id,
        entity_type="purchase_order",
        title=title,
        body_text=rationale,
        acl_tokens=acl_tokens,
        parent_entity_id=parent_id or rfq_id,
        parent_title=parent_title or rfq_head.title,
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
        tool_name="approve_purchase_order",
        is_measurable_act=True,
        expected_versions={po_id: cur_ver},
        entity_writes=(ew,),
        edge_writes=(
            EdgeWrite(
                src_entity_id=po_id,
                edge_kind="awards_to",
                dst_entity_id=quote_id,
                available_at=ctx.as_of,
            ),
        ),
        obligation_writes=ob_writes,
        events=(
            EventSpec(
                event_type="purchase_order_approved",
                entity_refs=(po_id, rfq_id, quote_id),
                payload={
                    "po_id": po_id,
                    "rfq_id": rfq_id,
                    "quote_id": quote_id,
                    "approved_amount_usd": approved_usd,
                    "version": next_ver,
                },
            ),
        ),
    )
    extra_po: dict[str, Any] = {
        "entity_id": po_id,
        "po_id": po_id,
        "version": next_ver,
        "status": "approved",
    }
    if ob_write is not None:
        extra_po["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_po)
