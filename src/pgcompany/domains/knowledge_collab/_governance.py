"""Meeting scheduling, approval workflow, and group membership compilers."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    ReservationSpec,
    ScheduledEventWrite,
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
from pgcompany.domains.knowledge_collab._helpers import (
    extract_str_list,
    non_empty_str,
    parse_aware_iso,
)


def compile_schedule_meeting(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    title = non_empty_str(args.get("title"))
    attendee_refs = extract_str_list(args.get("attendees"))
    start_at = parse_aware_iso(args.get("start_at"))
    end_at = parse_aware_iso(args.get("end_at"))
    if (
        title is None
        or not attendee_refs
        or start_at is None
        or end_at is None
        or not (start_at < end_at)
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "schedule_meeting requires title, non-empty attendees, and start_at < end_at",
        )
    if start_at < ctx.as_of:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "Cannot schedule a meeting in the past"
        )

    agenda = args.get("agenda", "")
    if not isinstance(agenda, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "agenda must be a string")
    room_id = non_empty_str(args.get("room_id"))

    raw_mtg_id = args.get("meeting_id")
    if raw_mtg_id is not None:
        meeting_id = non_empty_str(raw_mtg_id)
        if meeting_id is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "meeting_id must be a non-empty string"
            )
    else:
        meeting_id = f"mtg:{canonical_sha256({'cmd': ctx.command_id})[:16]}"

    if ctx.entity_exists_any_version(meeting_id):
        if ctx.read_authorized_entity(meeting_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Meeting {meeting_id!r} already exists"
        )

    organizer_tok = ctx.get_actor_token(ctx.actor.actor_id)
    if organizer_tok is None:
        return CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE)

    acl_tokens: set[int] = {organizer_tok}
    attendee_ids: set[str] = set()
    for ref in attendee_refs:
        res = ctx.resolve_recipient(ref)
        if res.status == "ambiguous":
            return CompiledToolAction.reject(
                ERR_AMBIGUOUS_RECIPIENT,
                f"Attendee {ref!r} matches {res.ambiguous_count} principals; use explicit ID",
            )
        if (
            res.status != "resolved"
            or res.candidate is None
            or res.candidate.target_kind != "actor"
        ):
            return CompiledToolAction.reject(ERR_RECIPIENT_NOT_FOUND, f"Attendee {ref!r} not found")
        tok = ctx.get_actor_token(res.candidate.target_id)
        if tok is None:
            return CompiledToolAction.reject(
                ERR_RECIPIENT_NOT_FOUND, f"Attendee {ref!r} has no ACL token"
            )
        acl_tokens.add(tok)
        attendee_ids.add(res.candidate.target_id)

    sorted_attendees = sorted(attendee_ids)
    resource_ids = list(sorted_attendees)
    if room_id is not None:
        resource_ids.append(room_id)

    dedup_token = f"meeting_complete:{meeting_id}"
    reservations = tuple(
        ReservationSpec(
            reservation_id=uuid.uuid5(ctx.company_id, f"{ctx.command_id}:res:{res_id}"),
            resource_id=res_id,
            start_at=start_at,
            end_at=end_at,
            activity_kind="meeting",
            owner_event_id=dedup_token,
        )
        for res_id in resource_ids
    )

    ew = EntityWrite(
        entity_id=meeting_id,
        entity_type="meeting",
        title=title,
        body_text=agenda,
        acl_tokens=tuple(sorted(acl_tokens)),
        available_at=ctx.as_of,
        effective_time=start_at,
        metadata={
            "status": "scheduled",
            "start_at": start_at.isoformat(),
            "end_at": end_at.isoformat(),
            "attendees": sorted_attendees,
            "room_id": room_id,
            "organizer_id": ctx.actor.actor_id,
            "completion_dedup_token": dedup_token,
        },
    )
    duration_min = (end_at - start_at).total_seconds() / 60.0
    cmd = KernelCommand(
        company_id=ctx.company_id,
        command_id=ctx.command_id,
        worker_epoch=ctx.worker_epoch,
        actor_id=ctx.actor.actor_id,
        actor_kind=ctx.actor.actor_kind,
        origin_kind=ctx.origin_kind,
        observed_seq=ctx.observed_seq,
        occurred_at=ctx.as_of,
        tool_name="schedule_meeting",
        expected_versions={meeting_id: 0},
        entity_writes=(ew,),
        reservations=reservations,
        scheduled_events=(
            ScheduledEventWrite(
                scheduled_time=end_at,
                phase=0,
                event_kind="meeting_completed",
                dedup_token=dedup_token,
                actor_id=ctx.actor.actor_id,
                payload={
                    "meeting_id": meeting_id,
                    "title": title,
                    "attendees": sorted_attendees,
                    "room_id": room_id,
                },
            ),
        ),
        events=(
            EventSpec(
                event_type="meeting_scheduled",
                entity_refs=(meeting_id,),
                payload={
                    "meeting_id": meeting_id,
                    "start_at": start_at.isoformat(),
                    "end_at": end_at.isoformat(),
                },
            ),
        ),
        sim_cost_minutes=duration_min,
        status="scheduled",
    )
    return CompiledToolAction.commit(
        cmd,
        extra_result={
            "meeting_id": meeting_id,
            "scheduled_completion_time": end_at.isoformat(),
            "scheduled_event_token": dedup_token,
            "reservation_ids": [str(r.reservation_id) for r in reservations],
        },
    )


def compile_complete_meeting(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    meeting_id = non_empty_str(args.get("meeting_id"))
    minutes_body = non_empty_str(args.get("minutes_body"))
    if meeting_id is None or minutes_body is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "complete_meeting requires meeting_id and minutes_body"
        )

    head = ctx.fetch_authorized_entity_head(meeting_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "meeting":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {meeting_id!r} is not a meeting"
        )
    if head.metadata.get("status") != "scheduled":
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Meeting {meeting_id!r} is not in scheduled state"
        )

    end_at = parse_aware_iso(head.metadata.get("end_at"))
    if end_at is None or ctx.as_of < end_at:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "Cannot complete a scheduled meeting before its end_at timestamp",
        )

    raw_avail = args.get("minutes_available_at")
    if raw_avail is not None:
        minutes_avail = parse_aware_iso(raw_avail)
        if minutes_avail is None or minutes_avail < ctx.as_of:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "minutes_available_at must be an aware ISO-8601 timestamp >= as_of",
            )
    else:
        minutes_avail = ctx.as_of

    minutes_id = non_empty_str(args.get("minutes_entity_id")) or f"minutes:{meeting_id}"
    if ctx.entity_exists_any_version(minutes_id):
        if ctx.read_authorized_entity(minutes_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Meeting minutes {minutes_id!r} already exist"
        )
    minutes_title = non_empty_str(args.get("minutes_title")) or f"Minutes: {head.title}"
    dedup_token = str(
        head.metadata.get("completion_dedup_token") or f"meeting_complete:{meeting_id}"
    )

    updated_meta = dict(head.metadata)
    updated_meta["status"] = "completed"
    updated_meta["completed_at"] = ctx.as_of.isoformat()
    updated_meta["minutes_entity_id"] = minutes_id

    meeting_ew = EntityWrite(
        entity_id=meeting_id,
        entity_type="meeting",
        parent_entity_id=head.parent_entity_id,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        effective_time=end_at,
        metadata=updated_meta,
    )
    minutes_ew = EntityWrite(
        entity_id=minutes_id,
        entity_type="meeting_minutes",
        parent_entity_id=meeting_id,
        parent_title=head.title,
        title=minutes_title,
        body_text=minutes_body,
        acl_tokens=head.acl_tokens,
        available_at=minutes_avail,
        effective_time=end_at,
        metadata={"meeting_id": meeting_id},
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
        tool_name="complete_meeting",
        expected_versions={meeting_id: head.version, minutes_id: 0},
        entity_writes=(meeting_ew, minutes_ew),
        edge_writes=(
            EdgeWrite(
                src_entity_id=minutes_id,
                edge_kind="minutes_of",
                dst_entity_id=meeting_id,
                available_at=minutes_avail,
            ),
        ),
        complete_scheduled_dedup_tokens=(dedup_token,),
        events=(
            EventSpec(
                event_type="meeting_completed",
                entity_refs=(meeting_id, minutes_id),
                payload={
                    "meeting_id": meeting_id,
                    "minutes_entity_id": minutes_id,
                    "minutes_available_at": minutes_avail.isoformat(),
                },
            ),
        ),
        status="committed",
    )
    return CompiledToolAction.commit(
        cmd, extra_result={"meeting_id": meeting_id, "minutes_entity_id": minutes_id}
    )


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
    return CompiledToolAction.commit(
        cmd, extra_result={"request_entity_id": req_id, "decision": decision}
    )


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
    return CompiledToolAction.commit(
        cmd,
        extra_result={
            "group_id": group_id,
            "member_id": cand.target_id,
            "action": action,
        },
    )
