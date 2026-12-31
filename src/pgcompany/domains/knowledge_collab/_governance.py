"""Approval workflow and group membership governance compilers for ``knowledge_collab``."""

from __future__ import annotations

from typing import Any, Literal

from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
)
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains._common import compile_optional_obligation_closure
from pgcompany.domains.knowledge_collab._helpers import non_empty_str


def compile_approve_request(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    req_id = non_empty_str(args.get("request_entity_id"))
    decision = non_empty_str(args.get("decision"))
    if req_id is None or decision not in ("approved", "rejected"):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "approve_request requires request_entity_id and decision ('approved'|'rejected')",
        )
    note = args.get("note", "")
    if not isinstance(note, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "note must be a string")

    head = ctx.fetch_authorized_entity_head(req_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "approval_request":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {req_id!r} is not an approval_request"
        )
    if head.metadata.get("status") != "pending":
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Approval request {req_id!r} is already decided"
        )
    requester_id = head.metadata.get("requester_id")
    if head.actor_id == ctx.actor.actor_id or (
        requester_id is not None and str(requester_id) == ctx.actor.actor_id
    ):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Self-approval of own request is forbidden"
        )
    required_approver = head.metadata.get("required_approver_id")
    if required_approver is not None and str(required_approver) != ctx.actor.actor_id:
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Actor is not the designated approver for this request"
        )

    raw_exp = args.get("expected_version")
    if raw_exp is not None and (type(raw_exp) is not int or raw_exp < 1):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "expected_version must be an integer >= 1"
        )
    expected_ver = raw_exp if raw_exp is not None else head.version

    new_meta = dict(head.metadata)
    new_meta["status"] = decision
    new_meta["decided_by"] = ctx.actor.actor_id
    new_meta["decided_at"] = ctx.as_of.isoformat()
    new_meta["decision_note"] = note

    ob_write, ob_err = compile_optional_obligation_closure(ctx, args.get("close_obligation_id"))
    if ob_err is not None:
        return ob_err

    ew = EntityWrite(
        entity_id=req_id,
        entity_type="approval_request",
        parent_entity_id=head.parent_entity_id,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        metadata=new_meta,
        binary_sha256=head.binary_sha256,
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
        tool_name="approve_request",
        expected_versions={req_id: expected_ver},
        entity_writes=(ew,),
        obligation_writes=(ob_write,) if ob_write is not None else (),
        events=(
            EventSpec(
                event_type="request_decided",
                entity_refs=(req_id,),
                payload={
                    "request_entity_id": req_id,
                    "decision": decision,
                    "decided_by": ctx.actor.actor_id,
                },
            ),
        ),
        sim_cost_minutes=2.0,
    )
    extra: dict[str, Any] = {"request_entity_id": req_id, "decision": decision}
    if ob_write is not None:
        extra["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra)


def compile_manage_group_membership(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    group_id = non_empty_str(args.get("group_id"))
    member_ref = non_empty_str(args.get("member"))
    action = non_empty_str(args.get("action"))
    role_in_group = non_empty_str(args.get("role_in_group")) or "member"
    if group_id is None or member_ref is None or action not in ("add", "remove"):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "manage_group_membership requires group_id, member, and action ('add'|'remove')",
        )

    group = ctx.get_group_info(group_id)
    if group is None:
        return CompiledToolAction.reject(ERR_RECIPIENT_NOT_FOUND, f"Group {group_id!r} not found")

    res = ctx.resolve_recipient(member_ref)
    if res.status == "ambiguous":
        return CompiledToolAction.reject(
            ERR_AMBIGUOUS_RECIPIENT,
            f"Member {member_ref!r} matches {res.ambiguous_count} principals; use explicit ID",
        )
    if res.status != "resolved" or res.candidate is None:
        return CompiledToolAction.reject(
            ERR_RECIPIENT_NOT_FOUND, f"Member {member_ref!r} not found"
        )

    cand = res.candidate
    if cand.target_id == group_id:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "A group cannot be added as a member of itself"
        )
    if (
        action == "add"
        and cand.target_kind == "actor"
        and cand.actor_kind == "external"
        and group.rules.get("allow_external") is not True
    ):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            "External principals cannot be added to internal-only groups",
        )

    ob_write, ob_err = compile_optional_obligation_closure(ctx, args.get("close_obligation_id"))
    if ob_err is not None:
        return ob_err

    member_kind: Literal["actor", "group"] = "actor" if cand.target_kind == "actor" else "group"
    gmw = GroupMembershipWrite(
        group_id=group_id,
        member_id=cand.target_id,
        member_kind=member_kind,
        is_active=(action == "add"),
        available_at=ctx.as_of,
        role_in_group=role_in_group,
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
        tool_name="manage_group_membership",
        group_membership_writes=(gmw,),
        obligation_writes=(ob_write,) if ob_write is not None else (),
        events=(
            EventSpec(
                event_type="group_membership_changed",
                entity_refs=(group_id, cand.target_id),
                payload={
                    "group_id": group_id,
                    "member_id": cand.target_id,
                    "member_kind": member_kind,
                    "action": action,
                },
            ),
        ),
        sim_cost_minutes=1.0,
    )
    extra: dict[str, Any] = {
        "group_id": group_id,
        "member_id": cand.target_id,
        "action": action,
    }
    if ob_write is not None:
        extra["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra)
