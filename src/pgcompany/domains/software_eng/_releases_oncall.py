"""Release publishing (approved PR gate + deploy window) and on-call shift compilers."""

from __future__ import annotations

import uuid
from typing import Any

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    KernelCommand,
    ReservationSpec,
    ScheduledEventWrite,
)
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains._common import compile_optional_obligation_closure
from pgcompany.domains.software_eng._helpers import (
    extract_str_list,
    non_empty_str,
    parse_aware_iso,
    validate_sha256_hex,
)


def compile_create_release(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    release_id = non_empty_str(args.get("release_id"))
    release_tag = non_empty_str(args.get("release_tag"))
    environment = non_empty_str(args.get("environment")) or "production"
    pr_ids = extract_str_list(args.get("pr_ids"))
    if (
        release_id is None
        or release_tag is None
        or environment not in ("staging", "production")
        or not pr_ids
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "create_release requires release_id, release_tag, valid environment, and pr_ids",
        )
    notes = args.get("notes", "")
    if not isinstance(notes, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "notes must be a string")

    raw_bin = args.get("binary_sha256")
    binary_sha256: str | None = None
    if raw_bin is not None:
        binary_sha256 = validate_sha256_hex(raw_bin)
        if binary_sha256 is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "binary_sha256 must be a valid 64-char hex SHA-256"
            )
        if not ctx.blob_exists(binary_sha256):
            return CompiledToolAction.reject(
                ERR_ATTACHMENT_UNAVAILABLE,
                f"Binary blob {binary_sha256!r} does not exist in CAS blob_objects",
            )

    if ctx.entity_exists_any_version(release_id):
        if ctx.read_authorized_entity(release_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Release {release_id!r} already exists"
        )

    # HARD INVARIANT: every PR included in a release must be merged with valid non-author approval
    sorted_prs = sorted(set(pr_ids))
    edges: list[EdgeWrite] = []
    for pid in sorted_prs:
        pr_head = ctx.fetch_authorized_entity_head(pid)
        if pr_head is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        if pr_head.entity_type != "pull_request":
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, f"Release dependency {pid!r} is not a pull_request"
            )
        original_author = str(pr_head.metadata.get("author_id") or pr_head.actor_id)
        code_authors = {original_author} | {
            str(c) for c in pr_head.metadata.get("contributors", (original_author,))
        }
        approvals = [str(a) for a in pr_head.metadata.get("approvals", [])]
        changes_req = [str(a) for a in pr_head.metadata.get("changes_requested_by", [])]
        required_approvals = int(pr_head.metadata.get("required_approvals", 1))
        valid_approvers = {a for a in approvals if a not in code_authors}
        if (
            pr_head.metadata.get("status") != "merged"
            or changes_req
            or len(valid_approvers) < required_approvals
        ):
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION,
                f"Release blocked: pull request {pid!r} must have at least {required_approvals} "
                "non-author approval(s) and be merged first",
            )
        edges.append(
            EdgeWrite(
                src_entity_id=release_id,
                edge_kind="depends_on",
                dst_entity_id=pid,
                available_at=ctx.as_of,
            )
        )

    reservations: tuple[ReservationSpec, ...] = ()
    raw_start = args.get("deploy_start_at")
    raw_end = args.get("deploy_end_at")
    deploy_start_iso: str | None = None
    deploy_end_iso: str | None = None
    if raw_start is not None or raw_end is not None:
        start_at = parse_aware_iso(raw_start)
        end_at = parse_aware_iso(raw_end)
        if start_at is None or end_at is None or not (start_at < end_at) or start_at < ctx.as_of:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "deploy_start_at and deploy_end_at must satisfy as_of <= start_at < end_at",
            )
        deploy_start_iso = start_at.isoformat()
        deploy_end_iso = end_at.isoformat()
        reservations = (
            ReservationSpec(
                reservation_id=uuid.uuid5(ctx.company_id, f"{ctx.command_id}:env:{environment}"),
                resource_id=f"env:{environment}",
                start_at=start_at,
                end_at=end_at,
                activity_kind="deployment",
                owner_event_id=f"release:{release_id}",
            ),
        )

    actor_tok = ctx.get_actor_token(ctx.actor.actor_id)
    internal_tok = ctx.get_internal_token()
    if actor_tok is None or internal_tok is None:
        return CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE)

    ew = EntityWrite(
        entity_id=release_id,
        entity_type="release",
        title=f"Release {release_tag} ({environment})",
        body_text=notes or f"Released {release_tag} to {environment} with {len(sorted_prs)} PR(s).",
        acl_tokens=tuple(sorted({internal_tok, actor_tok})),
        available_at=ctx.as_of,
        binary_sha256=binary_sha256,
        metadata={
            "release_tag": release_tag,
            "environment": environment,
            "pr_ids": sorted_prs,
            "released_by": ctx.actor.actor_id,
            "deploy_start_at": deploy_start_iso,
            "deploy_end_at": deploy_end_iso,
        },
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
        tool_name="create_release",
        expected_versions={release_id: 0},
        entity_writes=(ew,),
        edge_writes=tuple(edges),
        obligation_writes=(ob_write,) if ob_write is not None else (),
        reservations=reservations,
        events=(
            EventSpec(
                event_type="release_published",
                entity_refs=(release_id, *sorted_prs),
                payload={
                    "release_id": release_id,
                    "release_tag": release_tag,
                    "environment": environment,
                    "pr_ids": sorted_prs,
                },
            ),
        ),
        sim_cost_minutes=5.0,
    )
    extra_rel: dict[str, Any] = {
        "release_id": release_id,
        "release_tag": release_tag,
        "reservation_ids": [str(r.reservation_id) for r in reservations],
    }
    if ob_write is not None:
        extra_rel["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_rel)


def compile_schedule_oncall_shift(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    rotation_id = non_empty_str(args.get("rotation_id"))
    assignee_ref = non_empty_str(args.get("assignee"))
    start_at = parse_aware_iso(args.get("start_at"))
    end_at = parse_aware_iso(args.get("end_at"))
    if (
        rotation_id is None
        or assignee_ref is None
        or start_at is None
        or end_at is None
        or not (start_at < end_at)
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "schedule_oncall_shift requires rotation_id, assignee, and start_at < end_at",
        )
    if start_at < ctx.as_of:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "Cannot schedule an on-call shift in the past"
        )
    handoff_notes = args.get("handoff_notes", "")
    if not isinstance(handoff_notes, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "handoff_notes must be a string")

    raw_shift_id = args.get("shift_id")
    if raw_shift_id is not None:
        shift_id = non_empty_str(raw_shift_id)
        if shift_id is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "shift_id must be a non-empty string"
            )
    else:
        shift_id = f"oncall:{canonical_sha256({'cmd': ctx.command_id})[:12]}"

    if ctx.entity_exists_any_version(shift_id):
        if ctx.read_authorized_entity(shift_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"On-call shift {shift_id!r} already exists"
        )

    res = ctx.resolve_recipient(assignee_ref)
    if res.status == "ambiguous":
        return CompiledToolAction.reject(
            ERR_AMBIGUOUS_RECIPIENT,
            f"Assignee {assignee_ref!r} matches {res.ambiguous_count} principals",
        )
    if (
        res.status != "resolved"
        or res.candidate is None
        or res.candidate.target_kind != "actor"
        or res.candidate.actor_kind != "internal"
    ):
        return CompiledToolAction.reject(
            ERR_RECIPIENT_NOT_FOUND, f"Internal engineer {assignee_ref!r} not found"
        )
    assignee_id = res.candidate.target_id

    internal_tok = ctx.get_internal_token()
    assignee_tok = ctx.get_actor_token(assignee_id)
    scheduler_tok = ctx.get_actor_token(ctx.actor.actor_id)
    if internal_tok is None or assignee_tok is None or scheduler_tok is None:
        return CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE)

    # HARD INVARIANT: PG EXCLUDE USING gist enforces non-overlapping [start_at, end_at)
    # on BOTH the engineer and the rotation slot.
    dedup_token = f"oncall_shift_end:{shift_id}"
    resource_ids = (assignee_id, f"oncall:{rotation_id}")
    reservations = tuple(
        ReservationSpec(
            reservation_id=uuid.uuid5(ctx.company_id, f"{ctx.command_id}:res:{rid}"),
            resource_id=rid,
            start_at=start_at,
            end_at=end_at,
            activity_kind="oncall_shift",
            owner_event_id=dedup_token,
        )
        for rid in resource_ids
    )

    ew = EntityWrite(
        entity_id=shift_id,
        entity_type="oncall_shift",
        title=f"On-call {rotation_id}: {res.candidate.display_name}",
        body_text=handoff_notes or f"On-call shift for {rotation_id}.",
        acl_tokens=tuple(sorted({internal_tok, assignee_tok, scheduler_tok})),
        available_at=ctx.as_of,
        effective_time=start_at,
        metadata={
            "status": "scheduled",
            "rotation_id": rotation_id,
            "assignee_id": assignee_id,
            "start_at": start_at.isoformat(),
            "end_at": end_at.isoformat(),
            "reservation_ids": [str(r.reservation_id) for r in reservations],
            "completion_dedup_token": dedup_token,
        },
    )
    ob_write, ob_err = compile_optional_obligation_closure(ctx, args.get("close_obligation_id"))
    if ob_err is not None:
        return ob_err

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
        tool_name="schedule_oncall_shift",
        expected_versions={shift_id: 0},
        entity_writes=(ew,),
        obligation_writes=(ob_write,) if ob_write is not None else (),
        reservations=reservations,
        scheduled_events=(
            ScheduledEventWrite(
                scheduled_time=end_at,
                phase=0,
                event_kind="oncall_shift_ended",
                dedup_token=dedup_token,
                actor_id=assignee_id,
                payload={"shift_id": shift_id, "rotation_id": rotation_id},
            ),
        ),
        events=(
            EventSpec(
                event_type="oncall_shift_scheduled",
                entity_refs=(shift_id,),
                payload={
                    "shift_id": shift_id,
                    "rotation_id": rotation_id,
                    "assignee_id": assignee_id,
                    "start_at": start_at.isoformat(),
                    "end_at": end_at.isoformat(),
                },
            ),
        ),
        sim_cost_minutes=duration_min,
        status="scheduled",
    )
    extra_shift: dict[str, Any] = {
        "shift_id": shift_id,
        "assignee_id": assignee_id,
        "reservation_ids": [str(r.reservation_id) for r in reservations],
        "scheduled_event_token": dedup_token,
    }
    if ob_write is not None:
        extra_shift["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_shift)


def compile_cancel_oncall_shift(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    shift_id = non_empty_str(args.get("shift_id"))
    if shift_id is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "cancel_oncall_shift requires non-empty shift_id"
        )
    reason = args.get("reason", "")
    if not isinstance(reason, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "reason must be a string")

    head = ctx.fetch_authorized_entity_head(shift_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "oncall_shift":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {shift_id!r} is not an oncall_shift"
        )
    if head.metadata.get("status") != "scheduled":
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"On-call shift {shift_id!r} is not in scheduled state"
        )
    start_at = parse_aware_iso(head.metadata.get("start_at"))
    if start_at is None or start_at <= ctx.as_of:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "Cannot cancel an on-call shift that has already started"
        )

    raw_res_ids = head.metadata.get("reservation_ids", [])
    cancel_ids = tuple(uuid.UUID(str(rid)) for rid in raw_res_ids)
    dedup_token = str(head.metadata.get("completion_dedup_token") or f"oncall_shift_end:{shift_id}")

    new_meta = dict(head.metadata)
    new_meta["status"] = "cancelled"
    new_meta["cancelled_by"] = ctx.actor.actor_id
    new_meta["cancelled_at"] = ctx.as_of.isoformat()
    new_meta["cancel_reason"] = reason

    ew = EntityWrite(
        entity_id=shift_id,
        entity_type="oncall_shift",
        parent_entity_id=head.parent_entity_id,
        parent_title=head.parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        effective_time=start_at,
        metadata=new_meta,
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
        tool_name="cancel_oncall_shift",
        expected_versions={shift_id: head.version},
        entity_writes=(ew,),
        cancel_reservation_ids=cancel_ids,
        complete_scheduled_dedup_tokens=(dedup_token,),
        events=(
            EventSpec(
                event_type="oncall_shift_cancelled",
                entity_refs=(shift_id,),
                payload={"shift_id": shift_id, "reason": reason},
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(cmd, extra_result={"shift_id": shift_id})
