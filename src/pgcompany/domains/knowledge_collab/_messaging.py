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
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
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
from pgcompany.domains.knowledge_collab._helpers import (
    extract_str_list,
    non_empty_str,
    parse_aware_iso,
    validate_attachments,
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
                    "title": att.title,
                    "entity_type": att.entity_type,
                    "binary_sha256": att.binary_sha256,
                }
                for att in rec.attachments
            ],
        }
    )


def compile_send_message(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    body = non_empty_str(args.get("body"))
    if body is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "send_message requires non-empty body"
        )
    subject_raw = args.get("subject", "")
    if not isinstance(subject_raw, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "subject must be a string")
    message_kind = args.get("message_kind", "email")
    if message_kind not in ("email", "chat"):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "message_kind must be 'email' or 'chat'"
        )

    recipients = extract_str_list(args.get("recipients"))
    attachments = extract_str_list(args.get("attachments"))
    if recipients is None or attachments is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "recipients and attachments must be lists of strings"
        )
    channel_id = non_empty_str(args.get("channel_id"))
    if not recipients and channel_id is None:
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

    acl_tokens: set[int] = {sender_token}
    resolved_ids: list[str] = []
    parent_entity_id: str | None = None
    parent_title = ""

    if channel_id is not None:
        if ctx.actor.actor_kind == "external":
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION, "External principals cannot post to internal channels"
            )
        grp = ctx.get_group_info(channel_id)
        if grp is None or grp.group_kind == "mail_group" or grp.acl_token_id is None:
            return CompiledToolAction.reject(
                ERR_RECIPIENT_NOT_FOUND, f"Channel {channel_id!r} not found"
            )
        if not ctx.is_actor_in_group(ctx.actor.actor_id, channel_id):
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION, "Actor is not a member of the target channel"
            )
        acl_tokens.add(grp.acl_token_id)
        parent_entity_id = channel_id
        parent_title = grp.display_name
        resolved_ids.append(channel_id)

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

    edges, att_err = validate_attachments(ctx, msg_id, attachments)
    if att_err is not None:
        return att_err

    reply_to = non_empty_str(args.get("reply_to_entity_id"))
    if reply_to is not None:
        parent_rec = ctx.read_authorized_entity(reply_to)
        if parent_rec is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        edges.append(
            EdgeWrite(
                src_entity_id=msg_id,
                edge_kind="replies_to",
                dst_entity_id=reply_to,
                available_at=ctx.as_of,
            )
        )
        if parent_entity_id is None:
            parent_entity_id = reply_to
            parent_title = parent_rec.title

    obligation_writes: list[ObligationWrite] = []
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

    ew = EntityWrite(
        entity_id=msg_id,
        entity_type="message",
        parent_entity_id=parent_entity_id,
        parent_title=parent_title,
        title=subject_raw.strip(),
        body_text=body,
        acl_tokens=tuple(sorted(acl_tokens)),
        available_at=ctx.as_of,
        metadata={
            "message_kind": message_kind,
            "recipients": sorted(set(resolved_ids)),
            "channel_id": channel_id,
            "reply_to_entity_id": reply_to,
        },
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
    return CompiledToolAction.commit(cmd, extra_result={"entity_id": msg_id})
