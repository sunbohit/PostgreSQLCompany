"""Non-digital venue action compiler for ``knowledge_collab`` (TC-16 / Chapter 10).

Models controlled offline / phone / in-person / field-inspection actions with:
1. Deterministic eligibility verification (``remote_only`` restrictions, ``field_inspection``
   capability gate);
2. Free-interval occupancy enforcement via PostgreSQL ``resource_reservations`` (``tstzrange``
   GiST exclusion across all participants + optional physical ``location_resource_id``);
3. Participant-only immutable audit receipt (``entity_type='venue_receipt'``,
   ``available_at=end_at``, ``is_written_publication=False``) — NEVER masquerades as a written
   public email or shared channel broadcast!
"""

from __future__ import annotations

import uuid
from typing import Any, cast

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
from pgcompany.domains.knowledge_collab._helpers import (
    extract_str_list,
    non_empty_str,
    parse_aware_iso,
)
from pgcompany.domains.knowledge_collab.entities import VenueKind, VenueReceiptMetadata
from pgcompany.domains.knowledge_collab.rules import (
    SemanticWriteChecker,
    SemanticWriteDraft,
    run_optional_semantic_check,
)

_VALID_VENUE_KINDS: frozenset[str] = frozenset(
    {"phone_call", "in_person", "site_visit", "field_inspection"}
)
_PHYSICAL_VENUE_KINDS: frozenset[str] = frozenset({"in_person", "site_visit", "field_inspection"})
_FIELD_INSPECTION_CAPABILITIES: frozenset[str] = frozenset(
    {"field_access", "site_inspector", "acl_admin"}
)


def _check_venue_eligibility(
    ctx: ToolCompileContext,
    *,
    venue_kind: VenueKind,
) -> CompiledToolAction | None:
    if venue_kind in _PHYSICAL_VENUE_KINDS and ctx.actor.profile.get("remote_only") is True:
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            f"Remote-only actor {ctx.actor.actor_id!r} is not eligible for physical "
            f"venue_kind={venue_kind!r}",
        )
    if venue_kind == "field_inspection":
        caps = ctx.actor.capabilities()
        if not (caps & _FIELD_INSPECTION_CAPABILITIES):
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION,
                "field_inspection requires field_access, site_inspector, or acl_admin capability",
            )
    return None


def compile_record_venue_action(
    ctx: ToolCompileContext,
    args: dict[str, Any],
    *,
    semantic_checker: SemanticWriteChecker | None = None,
) -> CompiledToolAction:
    """Compile a controlled non-digital venue action into reservations + private audit receipt."""
    raw_kind = non_empty_str(args.get("venue_kind"))
    if raw_kind is None or raw_kind not in _VALID_VENUE_KINDS:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "record_venue_action requires venue_kind in "
            "('phone_call', 'in_person', 'site_visit', 'field_inspection')",
        )
    venue_kind = cast(VenueKind, raw_kind)

    elig_err = _check_venue_eligibility(ctx, venue_kind=venue_kind)
    if elig_err is not None:
        return elig_err

    location = non_empty_str(args.get("location"))
    outcome_summary = non_empty_str(args.get("outcome_summary"))
    start_at = parse_aware_iso(args.get("start_at"))
    end_at = parse_aware_iso(args.get("end_at"))
    if (
        location is None
        or outcome_summary is None
        or start_at is None
        or end_at is None
        or not (start_at < end_at)
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "record_venue_action requires location, outcome_summary, and aware start_at < end_at",
        )
    if start_at < ctx.as_of:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "Cannot backdate a non-digital venue action prior to current simulation clock",
        )

    participant_refs = extract_str_list(args.get("participants"))
    referenced_ids = extract_str_list(args.get("referenced_entity_ids"))
    if participant_refs is None or referenced_ids is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "participants and referenced_entity_ids must be lists of strings",
        )
    location_resource_id = non_empty_str(args.get("location_resource_id"))

    raw_vid = args.get("venue_receipt_id")
    if raw_vid is not None:
        receipt_id = non_empty_str(raw_vid)
        if receipt_id is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "venue_receipt_id must be a non-empty string"
            )
    else:
        receipt_id = f"venue:{canonical_sha256({'cmd': ctx.command_id})[:16]}"

    if ctx.entity_exists_any_version(receipt_id):
        if ctx.read_authorized_entity(receipt_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Venue receipt {receipt_id!r} already exists and is immutable"
        )

    actor_tok = ctx.get_actor_token(ctx.actor.actor_id)
    if actor_tok is None:
        return CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE)

    # Strict participant-only ACL (NEVER adds INTERNAL_TOKEN_ID or public channel tokens!)
    acl_tokens: set[int] = {actor_tok}
    participant_ids: set[str] = {ctx.actor.actor_id}

    for ref in participant_refs:
        res = ctx.resolve_recipient(ref)
        if res.status == "ambiguous":
            return CompiledToolAction.reject(
                ERR_AMBIGUOUS_RECIPIENT,
                f"Participant {ref!r} matches {res.ambiguous_count} principals; use explicit ID",
            )
        if (
            res.status != "resolved"
            or res.candidate is None
            or res.candidate.target_kind != "actor"
        ):
            return CompiledToolAction.reject(
                ERR_RECIPIENT_NOT_FOUND, f"Participant {ref!r} not found"
            )
        ptok = ctx.get_actor_token(res.candidate.target_id)
        if ptok is None:
            return CompiledToolAction.reject(
                ERR_RECIPIENT_NOT_FOUND, f"Participant {ref!r} has no ACL token"
            )
        if venue_kind in _PHYSICAL_VENUE_KINDS:
            p_ident = ctx.fetch_actor_identity(res.candidate.target_id)
            if p_ident is not None and p_ident.profile.get("remote_only") is True:
                return CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION,
                    f"Remote-only participant {res.candidate.target_id!r} is not eligible for "
                    f"physical venue_kind={venue_kind!r}",
                )
        acl_tokens.add(ptok)
        participant_ids.add(res.candidate.target_id)

    # Validate optional referenced entities through actor's authorized slice
    edges: list[EdgeWrite] = []
    verified_refs: list[str] = []
    for ref_eid in sorted(set(referenced_ids)):
        if ctx.read_authorized_entity(ref_eid) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        verified_refs.append(ref_eid)
        edges.append(
            EdgeWrite(
                src_entity_id=receipt_id,
                edge_kind="references",
                dst_entity_id=ref_eid,
                available_at=end_at,
            )
        )

    sorted_participants = tuple(sorted(participant_ids))
    resource_ids = list(sorted_participants)
    if location_resource_id is not None:
        resource_ids.append(location_resource_id)

    dedup_token = f"venue_complete:{receipt_id}"
    reservations = tuple(
        ReservationSpec(
            reservation_id=uuid.uuid5(ctx.company_id, f"{ctx.command_id}:venue_res:{res_id}"),
            resource_id=res_id,
            start_at=start_at,
            end_at=end_at,
            activity_kind=f"venue:{venue_kind}",
            owner_event_id=dedup_token,
        )
        for res_id in resource_ids
    )
    duration_min = round((end_at - start_at).total_seconds() / 60.0, 2)
    title = (
        non_empty_str(args.get("title")) or f"{venue_kind.replace('_', ' ').title()}: {location}"
    )

    sem_rec = (
        run_optional_semantic_check(
            semantic_checker,
            SemanticWriteDraft(
                carrier_kind="venue_receipt",
                actor_id=ctx.actor.actor_id,
                title=title,
                body_text=outcome_summary,
                attachment_refs=(),
                as_of=ctx.as_of,
                effective_time=start_at,
                metadata={"venue_kind": venue_kind, "location": location},
            ),
        )
        if semantic_checker is not None
        else None
    )

    meta_model = VenueReceiptMetadata(
        venue_kind=venue_kind,
        location=location,
        location_resource_id=location_resource_id,
        participants=sorted_participants,
        start_at=start_at,
        end_at=end_at,
        duration_minutes=duration_min,
        outcome_summary=outcome_summary,
        referenced_entity_ids=tuple(verified_refs),
        reservation_ids=tuple(str(r.reservation_id) for r in reservations),
        is_written_publication=False,
        semantic_check=sem_rec,
    )

    ew = EntityWrite(
        entity_id=receipt_id,
        entity_type="venue_receipt",
        title=title,
        body_text=outcome_summary,
        acl_tokens=tuple(sorted(acl_tokens)),
        # Receipt enters participants' visible domain ONLY upon venue action completion (end_at)!
        available_at=end_at,
        effective_time=start_at,
        metadata=meta_model.model_dump(mode="json", exclude_none=True),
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
        tool_name="record_venue_action",
        expected_versions={receipt_id: 0},
        entity_writes=(ew,),
        edge_writes=tuple(edges),
        reservations=reservations,
        scheduled_events=(
            ScheduledEventWrite(
                scheduled_time=end_at,
                phase=0,
                event_kind="venue_action_completed",
                dedup_token=dedup_token,
                actor_id=ctx.actor.actor_id,
                payload={
                    "venue_receipt_id": receipt_id,
                    "venue_kind": venue_kind,
                    "participants": list(sorted_participants),
                    "location": location,
                },
            ),
        ),
        events=(
            EventSpec(
                event_type="venue_action_recorded",
                entity_refs=(receipt_id, *verified_refs),
                payload={
                    "venue_receipt_id": receipt_id,
                    "venue_kind": venue_kind,
                    "start_at": start_at.isoformat(),
                    "end_at": end_at.isoformat(),
                    "participants": list(sorted_participants),
                },
            ),
        ),
        sim_cost_minutes=duration_min,
        status="scheduled",
    )
    return CompiledToolAction.commit(
        cmd,
        extra_result={
            "venue_receipt_id": receipt_id,
            "venue_kind": venue_kind,
            "scheduled_completion_time": end_at.isoformat(),
            "scheduled_event_token": dedup_token,
            "reservation_ids": [str(r.reservation_id) for r in reservations],
        },
    )


__all__ = ["compile_record_venue_action"]
