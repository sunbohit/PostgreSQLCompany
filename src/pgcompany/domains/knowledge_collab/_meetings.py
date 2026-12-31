"""Three-stage meeting lifecycle compilers (Event, Occupancy, Minutes/Transcript)."""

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
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains._common import compile_optional_obligation_closure
from pgcompany.domains.knowledge_collab._helpers import (
    extract_str_list,
    non_empty_str,
    parse_aware_iso,
)
from pgcompany.domains.knowledge_collab.entities import (
    MeetingMetadata,
    MeetingStatus,
    TranscriptGenerationMode,
    TranscriptMetadata,
    VersionedAttachmentRef,
)
from pgcompany.domains.knowledge_collab.rules import (
    SemanticWriteChecker,
    SemanticWriteDraft,
    run_optional_semantic_check,
    validate_transcript_physics,
    validate_versioned_attachments,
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

    att_edges, att_refs, att_err = validate_versioned_attachments(
        ctx, meeting_id, args.get("attachments")
    )
    if att_err is not None:
        return att_err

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

    mtg_meta_model = MeetingMetadata(
        status="scheduled",
        start_at=start_at,
        end_at=end_at,
        attendees=tuple(sorted_attendees),
        room_id=room_id,
        organizer_id=ctx.actor.actor_id,
        completion_dedup_token=dedup_token,
        reservation_ids=tuple(str(r.reservation_id) for r in reservations),
        attachment_refs=att_refs,
    )

    ew = EntityWrite(
        entity_id=meeting_id,
        entity_type="meeting",
        title=title,
        body_text=agenda,
        acl_tokens=tuple(sorted(acl_tokens)),
        available_at=ctx.as_of,
        effective_time=start_at,
        metadata=mtg_meta_model.model_dump(mode="json", exclude_none=True),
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
        edge_writes=tuple(att_edges),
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


def _parse_meeting_metadata(
    head: Any,
    *,
    meeting_id: str,
) -> MeetingMetadata | None:
    """Parse existing ``meeting`` head metadata into canonical ``MeetingMetadata``."""
    raw = head.metadata if isinstance(head.metadata, dict) else {}
    end_at = parse_aware_iso(raw.get("end_at"))
    if end_at is None:
        return None
    start_at = parse_aware_iso(raw.get("start_at")) or head.available_at
    raw_att = raw.get("attendees")
    attendees = (
        tuple(str(a) for a in raw_att)
        if isinstance(raw_att, (list, tuple)) and raw_att
        else (head.actor_id,)
    )
    raw_res = raw.get("reservation_ids")
    res_ids = tuple(str(r) for r in raw_res) if isinstance(raw_res, (list, tuple)) else ()
    raw_refs = raw.get("attachment_refs")
    att_refs = (
        tuple(VersionedAttachmentRef.model_validate(x) for x in raw_refs)
        if isinstance(raw_refs, list)
        else ()
    )
    raw_status = raw.get("status")
    status: MeetingStatus = (
        raw_status if raw_status in ("scheduled", "completed", "cancelled") else "scheduled"
    )
    return MeetingMetadata(
        status=status,
        start_at=start_at,
        end_at=end_at,
        attendees=attendees,
        room_id=non_empty_str(raw.get("room_id")),
        organizer_id=str(raw.get("organizer_id") or head.actor_id),
        completion_dedup_token=str(
            raw.get("completion_dedup_token") or f"meeting_complete:{meeting_id}"
        ),
        reservation_ids=res_ids,
        attachment_refs=att_refs,
        completed_at=parse_aware_iso(raw.get("completed_at")),
        cancelled_at=parse_aware_iso(raw.get("cancelled_at")),
        cancel_reason=non_empty_str(raw.get("cancel_reason")),
        minutes_entity_id=non_empty_str(raw.get("minutes_entity_id")),
        transcript_entity_id=non_empty_str(raw.get("transcript_entity_id")),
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

    cur_meta = _parse_meeting_metadata(head, meeting_id=meeting_id)
    if cur_meta is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Meeting {meeting_id!r} lacks valid start_at/end_at metadata"
        )
    # Allow publishing minutes after transcript (completed with no minutes yet), but block
    # cancelled meetings and duplicate minutes!
    if cur_meta.status == "cancelled" or cur_meta.minutes_entity_id is not None:
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY,
            f"Meeting {meeting_id!r} is cancelled or already has minutes",
        )

    end_at = cur_meta.end_at
    if ctx.as_of < end_at:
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
    was_scheduled = cur_meta.status == "scheduled"
    dedup_token = cur_meta.completion_dedup_token

    updated_meta_model = cur_meta.model_copy(
        update={
            "status": "completed",
            "completed_at": cur_meta.completed_at or ctx.as_of,
            "minutes_entity_id": minutes_id,
        }
    )

    meeting_ew = EntityWrite(
        entity_id=meeting_id,
        entity_type="meeting",
        parent_entity_id=head.parent_entity_id,
        parent_title=head.parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        effective_time=end_at,
        metadata=updated_meta_model.model_dump(mode="json", exclude_none=True),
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
        obligation_writes=(ob_write,) if ob_write is not None else (),
        complete_scheduled_dedup_tokens=(dedup_token,) if was_scheduled else (),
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
    extra_mtg: dict[str, Any] = {"meeting_id": meeting_id, "minutes_entity_id": minutes_id}
    if ob_write is not None:
        extra_mtg["closed_obligation_id"] = ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_mtg)


def compile_cancel_meeting(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    """Cancel a future scheduled meeting and atomically free its ``resource_reservations``."""
    meeting_id = non_empty_str(args.get("meeting_id"))
    if meeting_id is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "cancel_meeting requires meeting_id"
        )
    reason = args.get("reason", "")
    if not isinstance(reason, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "reason must be a string")

    head = ctx.fetch_authorized_entity_head(meeting_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "meeting":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {meeting_id!r} is not a meeting"
        )

    cur_meta = _parse_meeting_metadata(head, meeting_id=meeting_id)
    if cur_meta is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Meeting {meeting_id!r} lacks valid start_at/end_at metadata"
        )
    if cur_meta.status != "scheduled":
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Meeting {meeting_id!r} is not in scheduled state"
        )

    caps = ctx.actor.capabilities()
    if ctx.actor.actor_id not in (cur_meta.organizer_id, head.actor_id) and "acl_admin" not in caps:
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            "Only the meeting organizer or acl_admin can cancel a meeting",
        )

    if ctx.as_of >= cur_meta.end_at:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "Cannot cancel a meeting that has already ended"
        )

    cancel_res_uuids: list[uuid.UUID] = []
    for r_item in cur_meta.reservation_ids:
        try:
            cancel_res_uuids.append(uuid.UUID(r_item))
        except ValueError:
            continue

    updated_meta_model = cur_meta.model_copy(
        update={
            "status": "cancelled",
            "cancelled_at": ctx.as_of,
            "cancel_reason": reason.strip() or None,
        }
    )

    ew = EntityWrite(
        entity_id=meeting_id,
        entity_type="meeting",
        parent_entity_id=head.parent_entity_id,
        parent_title=head.parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        effective_time=cur_meta.start_at,
        metadata=updated_meta_model.model_dump(mode="json", exclude_none=True),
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
        tool_name="cancel_meeting",
        expected_versions={meeting_id: head.version},
        entity_writes=(ew,),
        cancel_reservation_ids=tuple(cancel_res_uuids),
        complete_scheduled_dedup_tokens=(cur_meta.completion_dedup_token,),
        events=(
            EventSpec(
                event_type="meeting_cancelled",
                entity_refs=(meeting_id,),
                payload={
                    "meeting_id": meeting_id,
                    "cancelled_reservations": len(cancel_res_uuids),
                },
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(
        cmd,
        extra_result={
            "meeting_id": meeting_id,
            "cancelled_reservations": len(cancel_res_uuids),
        },
    )


def compile_publish_meeting_transcript(
    ctx: ToolCompileContext,
    args: dict[str, Any],
    *,
    semantic_checker: SemanticWriteChecker | None = None,
) -> CompiledToolAction:
    """Publish Stage-3 immutable ``transcript`` strictly gated to ``available_at >= end_at``."""
    meeting_id = non_empty_str(args.get("meeting_id"))
    if meeting_id is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "publish_meeting_transcript requires meeting_id"
        )

    head = ctx.fetch_authorized_entity_head(meeting_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "meeting":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {meeting_id!r} is not a meeting"
        )

    cur_meta = _parse_meeting_metadata(head, meeting_id=meeting_id)
    if cur_meta is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Meeting {meeting_id!r} lacks valid start_at/end_at metadata"
        )
    if cur_meta.transcript_entity_id is not None:
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY,
            f"Meeting {meeting_id!r} already has transcript {cur_meta.transcript_entity_id!r}",
        )

    raw_gen_mode = args.get("generation_mode", "single_batch")
    if raw_gen_mode not in ("single_batch", "stepwise"):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "generation_mode must be 'single_batch' or 'stepwise'"
        )
    gen_mode: TranscriptGenerationMode = raw_gen_mode

    raw_avail = args.get("transcript_available_at")
    if raw_avail is not None:
        tr_avail = parse_aware_iso(raw_avail)
        if tr_avail is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "transcript_available_at must be an aware ISO-8601 timestamp",
            )
    else:
        tr_avail = ctx.as_of

    raw_body = non_empty_str(args.get("transcript_body"))
    raw_turns = args.get("turns")
    if raw_body is None and (not isinstance(raw_turns, list) or not raw_turns):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "publish_meeting_transcript requires transcript_body or non-empty turns",
        )

    transcript_id = non_empty_str(args.get("transcript_entity_id")) or f"transcript:{meeting_id}"
    if ctx.entity_exists_any_version(transcript_id):
        if ctx.read_authorized_entity(transcript_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Transcript {transcript_id!r} already exists and is immutable"
        )

    parsed_turns, word_count, wpm, phys_err = validate_transcript_physics(
        meeting_head=head,
        transcript_body=raw_body or "",
        raw_turns=raw_turns,
        transcript_available_at=tr_avail,
        as_of=ctx.as_of,
    )
    if phys_err is not None:
        return phys_err

    final_body = raw_body or "\n".join(f"{t.speaker_id}: {t.text}" for t in parsed_turns)
    start_at = parse_aware_iso(head.metadata.get("start_at"))
    end_at = parse_aware_iso(head.metadata.get("end_at"))
    if start_at is None or end_at is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            f"Meeting {meeting_id!r} lacks valid start_at/end_at metadata",
        )

    participants = tuple(
        sorted(
            {
                *(str(a) for a in head.metadata.get("attendees", ())),
                str(head.metadata.get("organizer_id") or head.actor_id),
            }
        )
    )
    tr_title = non_empty_str(args.get("transcript_title")) or f"Transcript: {head.title}"
    sem_rec = (
        run_optional_semantic_check(
            semantic_checker,
            SemanticWriteDraft(
                carrier_kind="transcript",
                actor_id=ctx.actor.actor_id,
                title=tr_title,
                body_text=final_body,
                attachment_refs=(),
                as_of=ctx.as_of,
                effective_time=end_at,
                metadata={"meeting_id": meeting_id, "word_count": word_count},
            ),
        )
        if semantic_checker is not None
        else None
    )

    tr_meta = TranscriptMetadata(
        meeting_id=meeting_id,
        meeting_start_at=start_at,
        meeting_end_at=end_at,
        published_at=tr_avail,
        participants=participants,
        generation_mode=gen_mode,
        turns=parsed_turns,
        word_count=word_count,
        words_per_minute=wpm,
        semantic_check=sem_rec,
    )

    was_scheduled = cur_meta.status == "scheduled"
    dedup_token = cur_meta.completion_dedup_token
    updated_mtg_meta = cur_meta.model_copy(
        update={
            "status": "completed",
            "completed_at": cur_meta.completed_at or ctx.as_of,
            "transcript_entity_id": transcript_id,
        }
    )

    meeting_ew = EntityWrite(
        entity_id=meeting_id,
        entity_type="meeting",
        parent_entity_id=head.parent_entity_id,
        parent_title=head.parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        effective_time=end_at,
        metadata=updated_mtg_meta.model_dump(mode="json", exclude_none=True),
    )
    transcript_ew = EntityWrite(
        entity_id=transcript_id,
        entity_type="transcript",
        parent_entity_id=meeting_id,
        parent_title=head.title,
        title=tr_title,
        body_text=final_body,
        acl_tokens=head.acl_tokens,
        available_at=tr_avail,
        effective_time=end_at,
        metadata=tr_meta.model_dump(mode="json", exclude_none=True),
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
        tool_name="publish_meeting_transcript",
        expected_versions={meeting_id: head.version, transcript_id: 0},
        entity_writes=(meeting_ew, transcript_ew),
        edge_writes=(
            EdgeWrite(
                src_entity_id=transcript_id,
                edge_kind="transcript_of",
                dst_entity_id=meeting_id,
                available_at=tr_avail,
            ),
        ),
        complete_scheduled_dedup_tokens=(dedup_token,) if was_scheduled else (),
        events=(
            EventSpec(
                event_type="meeting_transcript_published",
                entity_refs=(meeting_id, transcript_id),
                payload={
                    "meeting_id": meeting_id,
                    "transcript_entity_id": transcript_id,
                    "transcript_available_at": tr_avail.isoformat(),
                    "word_count": word_count,
                    "words_per_minute": wpm,
                },
            ),
        ),
        status="committed",
    )
    return CompiledToolAction.commit(
        cmd, extra_result={"meeting_id": meeting_id, "transcript_entity_id": transcript_id}
    )
