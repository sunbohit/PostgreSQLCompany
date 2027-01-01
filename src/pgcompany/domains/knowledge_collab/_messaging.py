"""Read and messaging tool compilers for ``knowledge_collab``."""

from __future__ import annotations

from typing import Any

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
)
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE, ObservedRecord
from pgcompany.contracts.tools import (
    ERR_AMBIGUOUS_RECIPIENT,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    RecipientCandidate,
    ToolCompileContext,
)
from pgcompany.domains._common import compile_optional_obligation_closure
from pgcompany.domains.knowledge_collab._helpers import (
    extract_str_list,
    non_empty_str,
    parse_aware_iso,
)
from pgcompany.domains.knowledge_collab.entities import (
    ForwardReference,
    MessageKind,
    MessageMetadata,
)
from pgcompany.domains.knowledge_collab.rules import (
    SemanticWriteChecker,
    SemanticWriteDraft,
    resolve_non_granting_mentions,
    run_optional_semantic_check,
    validate_forward_source,
    validate_thread_container_boundary,
    validate_thread_recipient_boundary,
    validate_versioned_attachments,
)


def compile_read_record(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    """Pure read-only point read through ``observe()``.

    Note: ``compile_read_record`` runs inside ``SET LOCAL TRANSACTION READ ONLY`` and never
    writes ``visibility_receipts('shown')``; objective ``shown`` receipts are emitted by the
    session orchestration layer (``EnvSession`` in TC-09 / context assembly in TC-12).
    """
    entity_id = non_empty_str(args.get("entity_id"))
    if entity_id is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "read_record requires non-empty entity_id"
        )
    rec = ctx.read_authorized_entity(entity_id)
    if rec is None:
        return CompiledToolAction.reject(
            ERR_RESOURCE_UNAVAILABLE,
            NEUTRAL_UNAVAILABLE_MESSAGE,
            is_measurable_act=False,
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
            "binary_sha256": rec.binary_sha256,
            "metadata": rec.metadata,
            "attachments": [
                {
                    "entity_id": att.entity_id,
                    "version": att.version,
                    "title": att.title,
                    "entity_type": att.entity_type,
                    "binary_sha256": att.binary_sha256,
                }
                for att in rec.attachments
            ],
        }
    )


def compile_send_message(
    ctx: ToolCompileContext,
    args: dict[str, Any],
    *,
    semantic_checker: SemanticWriteChecker | None = None,
) -> CompiledToolAction:
    body = non_empty_str(args.get("body"))
    if body is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "send_message requires non-empty body"
        )
    subject_raw = args.get("subject", "")
    if not isinstance(subject_raw, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "subject must be a string")
    raw_msg_kind = args.get("message_kind", "email")
    if raw_msg_kind not in ("email", "chat"):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "message_kind must be 'email' or 'chat'"
        )
    message_kind: MessageKind = raw_msg_kind

    recipients = extract_str_list(args.get("recipients"))
    if recipients is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "recipients must be a list of strings"
        )
    channel_id = non_empty_str(args.get("channel_id"))
    reply_to = non_empty_str(args.get("reply_to_entity_id"))
    forward_of = non_empty_str(args.get("forward_of_entity_id"))

    if not recipients and channel_id is None and reply_to is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "send_message requires at least one recipient or channel_id"
        )

    raw_msg_id = args.get("message_id")
    if raw_msg_id is not None:
        msg_id = non_empty_str(raw_msg_id)
        if msg_id is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "message_id must be a non-empty string"
            )
    else:
        msg_id = f"msg:{canonical_sha256({'cmd': ctx.command_id})[:16]}"

    if ctx.entity_exists_any_version(msg_id):
        if ctx.read_authorized_entity(msg_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Message {msg_id!r} is immutable and already exists"
        )

    sender_token = ctx.get_actor_token(ctx.actor.actor_id)
    if sender_token is None:
        return CompiledToolAction.reject(ERR_UNAUTHORIZED_ACTION, NEUTRAL_UNAVAILABLE_MESSAGE)

    edges: list[EdgeWrite] = []
    thread_root_id: str = msg_id
    parent_entity_id: str | None = None
    parent_title = ""
    effective_channel_id = channel_id
    reply_parent_rec: ObservedRecord | None = None
    reply_parent_channel_id: str | None = None

    if reply_to is not None:
        parent_rec = ctx.read_authorized_entity(reply_to)
        if parent_rec is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        reply_parent_rec = parent_rec
        raw_pch = parent_rec.metadata.get("channel_id")
        reply_parent_channel_id = (
            raw_pch.strip() if isinstance(raw_pch, str) and raw_pch.strip() else None
        )
        eff_ch, thread_root_id, ch_err = validate_thread_container_boundary(
            ctx, parent_rec=parent_rec, requested_channel_id=channel_id
        )
        if ch_err is not None:
            return ch_err
        effective_channel_id = eff_ch
        edges.append(
            EdgeWrite(
                src_entity_id=msg_id,
                edge_kind="replies_to",
                dst_entity_id=reply_to,
                available_at=ctx.as_of,
            )
        )
        if thread_root_id != reply_to:
            edges.append(
                EdgeWrite(
                    src_entity_id=msg_id,
                    edge_kind="thread_member_of",
                    dst_entity_id=thread_root_id,
                    available_at=ctx.as_of,
                )
            )
        parent_entity_id = thread_root_id
        parent_title = parent_rec.title

    if not recipients and effective_channel_id is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "send_message requires at least one recipient or channel_id"
        )

    acl_tokens: set[int] = {sender_token}
    resolved_ids: list[str] = []

    if effective_channel_id is not None:
        if ctx.actor.actor_kind == "external":
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION, "External principals cannot post to internal channels"
            )
        grp = ctx.get_group_info(effective_channel_id)
        if grp is None or grp.group_kind == "mail_group" or grp.acl_token_id is None:
            return CompiledToolAction.reject(
                ERR_RECIPIENT_NOT_FOUND, f"Channel {effective_channel_id!r} not found"
            )
        if not ctx.is_actor_in_group(ctx.actor.actor_id, effective_channel_id):
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION, "Actor is not a member of the target channel"
            )
        acl_tokens.add(grp.acl_token_id)
        if parent_entity_id is None:
            parent_entity_id = effective_channel_id
            parent_title = grp.display_name
        resolved_ids.append(effective_channel_id)

    for ref in recipients:
        res = ctx.resolve_recipient(ref)
        if res.status == "ambiguous":
            return CompiledToolAction.reject(
                ERR_AMBIGUOUS_RECIPIENT,
                f"Recipient {ref!r} matches {res.ambiguous_count} principals; use explicit ID",
            )
        if res.status == "not_found" or res.candidate is None:
            return CompiledToolAction.reject(
                ERR_RECIPIENT_NOT_FOUND, f"Recipient {ref!r} not found"
            )
        cand: RecipientCandidate = res.candidate
        if reply_parent_rec is not None:
            rcpt_err = validate_thread_recipient_boundary(
                ctx,
                parent_rec=reply_parent_rec,
                parent_channel_id=reply_parent_channel_id,
                candidate=cand,
            )
            if rcpt_err is not None:
                return rcpt_err
        if cand.target_kind == "actor":
            tok = ctx.get_actor_token(cand.target_id)
            if tok is None:
                return CompiledToolAction.reject(
                    ERR_RECIPIENT_NOT_FOUND, f"Recipient {ref!r} has no ACL token"
                )
            acl_tokens.add(tok)
            resolved_ids.append(cand.target_id)
        elif cand.target_kind == "mail_group":
            if ctx.actor.actor_kind == "external":
                return CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION,
                    "External principals cannot broadcast to internal mail groups",
                )
            acl_tokens.update(ctx.freeze_mail_group_tokens(cand.target_id))
            resolved_ids.append(cand.target_id)
        else:
            if ctx.actor.actor_kind == "external":
                return CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION,
                    "External principals cannot post to internal containers",
                )
            grp = ctx.get_group_info(cand.target_id)
            if grp is None or grp.acl_token_id is None:
                return CompiledToolAction.reject(
                    ERR_RECIPIENT_NOT_FOUND, f"Group {cand.target_id!r} not found"
                )
            if not ctx.is_actor_in_group(ctx.actor.actor_id, cand.target_id):
                return CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION, "Actor is not a member of the target group"
                )
            acl_tokens.add(grp.acl_token_id)
            if parent_entity_id is None:
                parent_entity_id = cand.target_id
                parent_title = grp.display_name
            resolved_ids.append(cand.target_id)

    att_edges, att_refs, att_err = validate_versioned_attachments(
        ctx, msg_id, args.get("attachments")
    )
    if att_err is not None:
        return att_err
    edges.extend(att_edges)

    fwd_ref_model: ForwardReference | None = None
    if forward_of is not None:
        fwd_orig, fwd_ref, fwd_err = validate_forward_source(ctx, forward_of)
        if fwd_err is not None or fwd_orig is None or fwd_ref is None:
            return fwd_err or CompiledToolAction.reject(
                ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE
            )
        fwd_ref_model = fwd_ref
        edges.append(
            EdgeWrite(
                src_entity_id=msg_id,
                edge_kind="forwards",
                dst_entity_id=fwd_orig.entity_id,
                available_at=ctx.as_of,
                metadata={
                    "source_version": fwd_ref.source_version,
                    "source_sender_id": fwd_ref.source_sender_id,
                    "original_author_id": fwd_ref.original_author_id,
                    "original_entity_id": fwd_ref.original_entity_id,
                },
            )
        )

    mentioned_ids, mention_edges, mention_err = resolve_non_granting_mentions(
        ctx, msg_id, args.get("mentions")
    )
    if mention_err is not None:
        return mention_err
    edges.extend(mention_edges)

    obligation_writes: list[ObligationWrite] = []
    deleg_ob_ids: list[str] = []
    raw_deleg = args.get("delegated_obligation")
    if raw_deleg is not None:
        if not isinstance(raw_deleg, dict):
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "delegated_obligation must be an object"
            )
        ob_id = non_empty_str(raw_deleg.get("obligation_id"))
        owner_ref = non_empty_str(raw_deleg.get("owner_id"))
        if ob_id is None or owner_ref is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "delegated_obligation requires obligation_id and owner_id",
            )
        if ctx.fetch_obligation(ob_id) is not None:
            return CompiledToolAction.reject(
                ERR_IMMUTABLE_ENTITY,
                f"Obligation {ob_id!r} already exists and cannot be overwritten via send_message",
            )
        owner_res = ctx.resolve_recipient(owner_ref)
        if owner_res.status == "ambiguous":
            return CompiledToolAction.reject(
                ERR_AMBIGUOUS_RECIPIENT,
                f"Delegated owner {owner_ref!r} is ambiguous; use explicit actor_id",
            )
        if (
            owner_res.status != "resolved"
            or owner_res.candidate is None
            or owner_res.candidate.target_kind != "actor"
        ):
            return CompiledToolAction.reject(
                ERR_RECIPIENT_NOT_FOUND, f"Delegated owner {owner_ref!r} not found"
            )
        due_at = (
            parse_aware_iso(raw_deleg.get("due_at"))
            if raw_deleg.get("due_at") is not None
            else None
        )
        if raw_deleg.get("due_at") is not None and due_at is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "delegated_obligation.due_at must be aware ISO-8601"
            )
        deleg_ob_ids.append(ob_id)
        obligation_writes.append(
            ObligationWrite(
                obligation_id=ob_id,
                owner_id=owner_res.candidate.target_id,
                requester_id=ctx.actor.actor_id,
                source_entity_id=msg_id,
                obligation_kind="task",
                state="open",
                due_at=due_at,
                required_artifact=non_empty_str(raw_deleg.get("required_artifact")),
            )
        )

    close_ob_write, close_ob_err = compile_optional_obligation_closure(
        ctx, args.get("close_obligation_id")
    )
    if close_ob_err is not None:
        return close_ob_err
    if close_ob_write is not None:
        if close_ob_write.obligation_id in deleg_ob_ids:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "delegated_obligation.obligation_id and close_obligation_id must be distinct",
            )
        obligation_writes.append(close_ob_write)

    sorted_recipients = tuple(sorted(set(resolved_ids)))
    sem_rec = (
        run_optional_semantic_check(
            semantic_checker,
            SemanticWriteDraft(
                carrier_kind="message",
                actor_id=ctx.actor.actor_id,
                title=subject_raw.strip(),
                body_text=body,
                attachment_refs=att_refs,
                as_of=ctx.as_of,
                metadata={
                    "message_kind": message_kind,
                    "recipients": list(sorted_recipients),
                    "channel_id": effective_channel_id,
                },
            ),
        )
        if semantic_checker is not None
        else None
    )
    msg_meta_model = MessageMetadata(
        message_kind=message_kind,
        recipients=sorted_recipients,
        channel_id=effective_channel_id,
        reply_to_entity_id=reply_to,
        thread_root_id=thread_root_id,
        forward_ref=fwd_ref_model,
        attachment_refs=att_refs,
        mentioned_actor_ids=mentioned_ids,
        delegated_obligation_ids=tuple(deleg_ob_ids),
        semantic_check=sem_rec,
    )

    ew = EntityWrite(
        entity_id=msg_id,
        entity_type="message",
        parent_entity_id=parent_entity_id,
        parent_title=parent_title,
        title=subject_raw.strip(),
        body_text=body,
        acl_tokens=tuple(sorted(acl_tokens)),
        available_at=ctx.as_of,
        metadata=msg_meta_model.model_dump(mode="json", exclude_none=True),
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
        tool_name="send_message",
        expected_versions={msg_id: 0},
        entity_writes=(ew,),
        edge_writes=tuple(edges),
        obligation_writes=tuple(obligation_writes),
        events=(
            EventSpec(
                event_type="message_sent",
                entity_refs=(msg_id, *[e.dst_entity_id for e in edges]),
                payload={"message_id": msg_id, "recipients": sorted(set(resolved_ids))},
            ),
        ),
        sim_cost_minutes=2.0,
    )
    extra_msg: dict[str, Any] = {
        "entity_id": msg_id,
        "recipients": list(sorted_recipients),
    }
    if close_ob_write is not None:
        extra_msg["closed_obligation_id"] = close_ob_write.obligation_id
    return CompiledToolAction.commit(cmd, extra_result=extra_msg)
