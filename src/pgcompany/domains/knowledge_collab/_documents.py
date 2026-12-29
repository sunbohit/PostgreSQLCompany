"""Document publishing and pure ACL update tool compilers for ``knowledge_collab``."""

from __future__ import annotations

from typing import Any

from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand, ObligationWrite
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_EMPTY_EDIT_REFUSED,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_NO_ACL_CHANGE,
    ERR_PATH_CASE_CONFLICT,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    SPOOFABLE_SYSTEM_ARG_KEYS,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains.knowledge_collab._helpers import (
    extract_str_list,
    non_empty_str,
    normalize_path,
    resolve_acl_for_visibility,
    validate_attachments,
)


def _is_read_only_doc_actor(ctx: ToolCompileContext) -> bool:
    return (
        ctx.actor.profile.get("can_edit_docs") is False
        or ctx.actor.profile.get("read_only_docs") is True
    )


def compile_publish_document(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    if _is_read_only_doc_actor(ctx):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Actor has read-only document permissions"
        )

    entity_id = non_empty_str(args.get("entity_id"))
    title = non_empty_str(args.get("title"))
    body = non_empty_str(args.get("body"))
    if entity_id is None or title is None or body is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "publish_document requires entity_id, title, and body"
        )

    shared_with = extract_str_list(args.get("shared_with"))
    attachments = extract_str_list(args.get("attachments"))
    if shared_with is None or attachments is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "shared_with and attachments must be string lists"
        )

    raw_exp = args.get("expected_version")
    if raw_exp is not None and (type(raw_exp) is not int or raw_exp < 0):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "expected_version must be a non-negative integer"
        )

    head = ctx.fetch_authorized_entity_head(entity_id)
    if head is None:
        if ctx.entity_exists_any_version(entity_id):
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        expected_ver = raw_exp if raw_exp is not None else 0
        space_id = non_empty_str(args.get("space_id"))
        visibility = non_empty_str(args.get("visibility")) or (
            "container" if space_id else "internal"
        )
        acl_tokens, parent_id, parent_title, acl_err = resolve_acl_for_visibility(
            ctx, visibility=visibility, space_id=space_id, shared_with=shared_with
        )
        if acl_err is not None:
            return acl_err
        base_meta: dict[str, Any] = {}
    else:
        if head.entity_type != "document":
            return CompiledToolAction.reject(
                ERR_IMMUTABLE_ENTITY,
                f"Entity {entity_id!r} has type {head.entity_type!r} and is not editable here",
            )
        expected_ver = raw_exp if raw_exp is not None else head.version
        base_meta = dict(head.metadata)
        if args.get("visibility") is not None:
            visibility = non_empty_str(args.get("visibility")) or ""
            space_id = non_empty_str(args.get("space_id")) or head.parent_entity_id
            acl_tokens, parent_id, parent_title, acl_err = resolve_acl_for_visibility(
                ctx, visibility=visibility, space_id=space_id, shared_with=shared_with
            )
            if acl_err is not None:
                return acl_err
        else:
            acl_tokens = head.acl_tokens
            explicit_space = non_empty_str(args.get("space_id"))
            parent_id = explicit_space or head.parent_entity_id
            if explicit_space is not None and explicit_space != head.parent_entity_id:
                grp = ctx.get_group_info(explicit_space)
                parent_title = grp.display_name if grp is not None else ""
            else:
                parent_title = head.parent_title

    extra_meta = args.get("metadata")
    if extra_meta is not None:
        if not isinstance(extra_meta, dict):
            return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "metadata must be an object")
        for k, v in extra_meta.items():
            if str(k).lower() not in SPOOFABLE_SYSTEM_ARG_KEYS:
                base_meta[str(k)] = v

    raw_path = args.get("path")
    if raw_path is not None:
        path_str = non_empty_str(raw_path)
        if path_str is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "path must be a non-empty string"
            )
        base_meta["path"] = normalize_path(path_str)

    effective_path = base_meta.get("path")
    if isinstance(effective_path, str) and ctx.has_case_insensitive_path_conflict(
        effective_path,
        exclude_entity_id=entity_id,
        parent_entity_id=parent_id,
    ):
        return CompiledToolAction.reject(
            ERR_PATH_CASE_CONFLICT,
            f"Case-insensitive path conflict for {effective_path!r}",
        )

    edges, att_err = validate_attachments(ctx, entity_id, attachments)
    if att_err is not None:
        return att_err

    ew = EntityWrite(
        entity_id=entity_id,
        entity_type="document",
        parent_entity_id=parent_id,
        parent_title=parent_title,
        title=title,
        body_text=body,
        acl_tokens=acl_tokens,
        available_at=ctx.as_of,
        metadata=base_meta,
        binary_sha256=head.binary_sha256 if head is not None else None,
    )

    # Empty-edit guard applies ONLY to content-editing tool (compares content_sha256).
    if head is not None and ew.content_sha256() == head.content_sha256:
        return CompiledToolAction.reject(
            ERR_EMPTY_EDIT_REFUSED,
            "Document content is identical to current version; empty edit refused",
        )

    obligation_writes: list[ObligationWrite] = []
    close_ob_id = non_empty_str(args.get("close_obligation_id"))
    if close_ob_id is not None:
        ob = ctx.fetch_obligation(close_ob_id)
        if ob is None or ob.owner_id != ctx.actor.actor_id:
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION,
                "Cannot close missing obligation or obligation owned by another actor",
            )
        if ob.state not in ("open", "waiting"):
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                f"Obligation {close_ob_id!r} is already in terminal state {ob.state!r}",
            )
        obligation_writes.append(
            ObligationWrite(
                obligation_id=ob.obligation_id,
                owner_id=ob.owner_id,
                requester_id=ob.requester_id,
                source_entity_id=ob.source_entity_id,
                obligation_kind=ob.obligation_kind,
                state="done",
                due_at=ob.due_at,
                required_artifact=ob.required_artifact,
                cadence=ob.cadence,
                close_with_witness=True,
            )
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
        tool_name="publish_document",
        expected_versions={entity_id: expected_ver},
        entity_writes=(ew,),
        edge_writes=tuple(edges),
        obligation_writes=tuple(obligation_writes),
        events=(
            EventSpec(
                event_type="document_published",
                entity_refs=(entity_id,),
                payload={"entity_id": entity_id, "path": effective_path},
            ),
        ),
        sim_cost_minutes=5.0,
    )
    return CompiledToolAction.commit(cmd, extra_result={"entity_id": entity_id})


def compile_update_document_acl(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    if _is_read_only_doc_actor(ctx):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Actor has read-only document permissions"
        )

    entity_id = non_empty_str(args.get("entity_id"))
    visibility = non_empty_str(args.get("visibility"))
    if entity_id is None or visibility is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "update_document_acl requires entity_id and visibility"
        )
    shared_with = extract_str_list(args.get("shared_with"))
    if shared_with is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "shared_with must be a list of strings"
        )

    head = ctx.fetch_authorized_entity_head(entity_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "document":
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, "ACL updates are only supported for mutable documents"
        )

    caps = ctx.actor.capabilities()
    if head.actor_id != ctx.actor.actor_id and "acl_admin" not in caps and "doc_editor" not in caps:
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Actor is not permitted to change ACL on this document"
        )

    raw_exp = args.get("expected_version")
    if raw_exp is not None and (type(raw_exp) is not int or raw_exp < 1):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "expected_version must be an integer >= 1"
        )
    expected_ver = raw_exp if raw_exp is not None else head.version

    space_id = non_empty_str(args.get("space_id")) or head.parent_entity_id
    new_tokens, parent_id, resolved_parent_title, acl_err = resolve_acl_for_visibility(
        ctx, visibility=visibility, space_id=space_id, shared_with=shared_with
    )
    if acl_err is not None:
        return acl_err
    parent_title = resolved_parent_title or (
        head.parent_title if parent_id == head.parent_entity_id else ""
    )

    # Pure ACL tool: never runs EMPTY_EDIT_REFUSED on unchanged body content.
    if tuple(sorted(set(new_tokens))) == tuple(sorted(set(head.acl_tokens))):
        return CompiledToolAction.reject(
            ERR_NO_ACL_CHANGE, "Requested ACL tokens match current document ACL"
        )

    ew = EntityWrite(
        entity_id=entity_id,
        entity_type="document",
        parent_entity_id=parent_id,
        parent_title=parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=new_tokens,
        available_at=ctx.as_of,
        metadata=head.metadata,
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
        tool_name="update_document_acl",
        expected_versions={entity_id: expected_ver},
        entity_writes=(ew,),
        events=(
            EventSpec(
                event_type="document_acl_updated",
                entity_refs=(entity_id,),
                payload={"entity_id": entity_id, "visibility": visibility},
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(cmd, extra_result={"entity_id": entity_id})
