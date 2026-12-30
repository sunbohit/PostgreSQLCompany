"""Document publishing, ACL update, rename, and comment compilers for ``knowledge_collab``."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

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
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_EMPTY_EDIT_REFUSED,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_NO_ACL_CHANGE,
    ERR_PATH_CASE_CONFLICT,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    SPOOFABLE_SYSTEM_ARG_KEYS,
    AuthorizedEntityHead,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains.knowledge_collab._helpers import (
    extract_str_list,
    non_empty_str,
    normalize_path,
    resolve_acl_for_visibility,
)
from pgcompany.domains.knowledge_collab.entities import (
    PROTECTED_DOCUMENT_METADATA_KEYS,
    CommentAnchor,
    DocumentCommentMetadata,
    StructuredDocumentContent,
)
from pgcompany.domains.knowledge_collab.rules import (
    SemanticWriteChecker,
    SemanticWriteDraft,
    is_valid_sha256_hex,
    resolve_non_granting_mentions,
    run_optional_semantic_check,
    validate_versioned_attachments,
)

_BOOKKEEPING_KEYS: frozenset[str] = frozenset(
    {"revision_kind", "content_edit_count", "semantic_check"}
)


def _is_read_only_doc_actor(ctx: ToolCompileContext) -> bool:
    return (
        ctx.actor.profile.get("can_edit_docs") is False
        or ctx.actor.profile.get("read_only_docs") is True
    )


def _current_edit_count(head: AuthorizedEntityHead) -> int:
    raw = head.metadata.get("content_edit_count")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return raw
    return 1


def _strip_doc_bookkeeping(meta: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in meta.items() if k not in _BOOKKEEPING_KEYS}


def compile_publish_document(
    ctx: ToolCompileContext,
    args: dict[str, Any],
    *,
    semantic_checker: SemanticWriteChecker | None = None,
) -> CompiledToolAction:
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
    if shared_with is None:
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "shared_with must be a string list")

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
            kl = str(k).lower()
            if kl not in SPOOFABLE_SYSTEM_ARG_KEYS and kl not in PROTECTED_DOCUMENT_METADATA_KEYS:
                base_meta[str(k)] = v

    raw_sc = args.get("structured_content")
    if raw_sc is not None:
        if not isinstance(raw_sc, dict):
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "structured_content must be an object"
            )
        try:
            sc_model = StructuredDocumentContent.model_validate(raw_sc)
        except ValidationError as exc:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, f"Invalid structured_content: {exc.errors()[0]['msg']}"
            )
        base_meta["structured_content"] = sc_model.model_dump(mode="json")

    raw_bsha = args.get("binary_sha256")
    if raw_bsha is not None:
        if not is_valid_sha256_hex(raw_bsha):
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "binary_sha256 must be a 64-char lowercase hex SHA-256"
            )
        if not ctx.blob_exists(str(raw_bsha)):
            return CompiledToolAction.reject(
                ERR_ATTACHMENT_UNAVAILABLE,
                f"Binary blob {raw_bsha!r} does not exist in CAS blob_objects",
            )
        eff_binary: str | None = str(raw_bsha)
    else:
        eff_binary = head.binary_sha256 if head is not None else None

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

    edges, att_refs, att_err = validate_versioned_attachments(
        ctx, entity_id, args.get("attachments")
    )
    if att_err is not None:
        return att_err
    if args.get("attachments") is not None:
        if att_refs:
            base_meta["attachment_refs"] = [r.model_dump(mode="json") for r in att_refs]
        else:
            base_meta.pop("attachment_refs", None)

    # Empty-edit guard runs BEFORE bumping revision_kind / content_edit_count so an unchanged
    # body/title/metadata/binary never slips through after an ACL change or rename!
    if (
        head is not None
        and title == head.title
        and body == head.body_text
        and eff_binary == head.binary_sha256
        and _strip_doc_bookkeeping(base_meta) == _strip_doc_bookkeeping(head.metadata)
    ):
        return CompiledToolAction.reject(
            ERR_EMPTY_EDIT_REFUSED,
            "Document content is identical to current version; empty edit refused",
        )

    if head is None:
        base_meta["revision_kind"] = "create"
        base_meta["content_edit_count"] = 1
    else:
        base_meta["revision_kind"] = "content_edit"
        base_meta["content_edit_count"] = _current_edit_count(head) + 1

    if semantic_checker is not None:
        sem_rec = run_optional_semantic_check(
            semantic_checker,
            SemanticWriteDraft(
                carrier_kind="document",
                actor_id=ctx.actor.actor_id,
                title=title,
                body_text=body,
                attachment_refs=att_refs,
                as_of=ctx.as_of,
                metadata=base_meta,
            ),
        )
        base_meta["semantic_check"] = sem_rec.model_dump(mode="json")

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
        binary_sha256=eff_binary,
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
                payload={
                    "entity_id": entity_id,
                    "path": effective_path,
                    "revision_kind": base_meta["revision_kind"],
                    "content_edit_count": base_meta["content_edit_count"],
                },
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

    # Pure ACL tool: never runs EMPTY_EDIT_REFUSED on unchanged body content AND NEVER increments
    # content_edit_count!
    if tuple(sorted(set(new_tokens))) == tuple(sorted(set(head.acl_tokens))):
        return CompiledToolAction.reject(
            ERR_NO_ACL_CHANGE, "Requested ACL tokens match current document ACL"
        )

    updated_meta = dict(head.metadata)
    updated_meta["revision_kind"] = "acl_change"
    updated_meta["content_edit_count"] = _current_edit_count(head)

    ew = EntityWrite(
        entity_id=entity_id,
        entity_type="document",
        parent_entity_id=parent_id,
        parent_title=parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=new_tokens,
        available_at=ctx.as_of,
        metadata=updated_meta,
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
                payload={
                    "entity_id": entity_id,
                    "visibility": visibility,
                    "content_edit_count": updated_meta["content_edit_count"],
                },
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(cmd, extra_result={"entity_id": entity_id})


def compile_rename_document(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    """Rename a document's title and/or path WITHOUT changing ``entity_id`` or edit count."""
    if _is_read_only_doc_actor(ctx):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Actor has read-only document permissions"
        )

    entity_id = non_empty_str(args.get("entity_id"))
    new_title = non_empty_str(args.get("new_title")) if args.get("new_title") is not None else None
    new_path_raw = args.get("new_path")
    new_path: str | None = None
    if new_path_raw is not None:
        p_str = non_empty_str(new_path_raw)
        if p_str is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "new_path must be a non-empty string"
            )
        new_path = normalize_path(p_str)

    if entity_id is None or (new_title is None and new_path is None):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "rename_document requires entity_id and at least one of new_title or new_path",
        )

    head = ctx.fetch_authorized_entity_head(entity_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "document":
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, "Only mutable documents can be renamed"
        )

    raw_exp = args.get("expected_version")
    if raw_exp is not None and (type(raw_exp) is not int or raw_exp < 1):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "expected_version must be an integer >= 1"
        )
    expected_ver = raw_exp if raw_exp is not None else head.version

    eff_title = new_title if new_title is not None else head.title
    cur_path = head.metadata.get("path")
    eff_path = (
        new_path if new_path is not None else (str(cur_path) if isinstance(cur_path, str) else None)
    )
    if eff_title == head.title and eff_path == (
        str(cur_path) if isinstance(cur_path, str) else None
    ):
        return CompiledToolAction.reject(
            ERR_EMPTY_EDIT_REFUSED, "Document title and path are unchanged; rename refused"
        )

    if eff_path is not None and ctx.has_case_insensitive_path_conflict(
        eff_path,
        exclude_entity_id=entity_id,
        parent_entity_id=head.parent_entity_id,
    ):
        return CompiledToolAction.reject(
            ERR_PATH_CASE_CONFLICT, f"Case-insensitive path conflict for {eff_path!r}"
        )

    updated_meta = dict(head.metadata)
    if eff_path is not None:
        updated_meta["path"] = eff_path
    updated_meta["revision_kind"] = "rename"
    updated_meta["content_edit_count"] = _current_edit_count(head)

    ew = EntityWrite(
        entity_id=entity_id,
        entity_type="document",
        parent_entity_id=head.parent_entity_id,
        parent_title=head.parent_title,
        title=eff_title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        metadata=updated_meta,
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
        tool_name="rename_document",
        expected_versions={entity_id: expected_ver},
        entity_writes=(ew,),
        events=(
            EventSpec(
                event_type="document_renamed",
                entity_refs=(entity_id,),
                payload={
                    "entity_id": entity_id,
                    "new_title": eff_title,
                    "new_path": eff_path,
                    "content_edit_count": updated_meta["content_edit_count"],
                },
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(cmd, extra_result={"entity_id": entity_id})


def compile_comment_on_document(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    """Add an append-only comment on a document; ``@mentions`` NEVER grant document ACL!"""
    target_id = non_empty_str(args.get("target_entity_id"))
    body = non_empty_str(args.get("body"))
    if target_id is None or body is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "comment_on_document requires target_entity_id and body"
        )

    head = ctx.fetch_authorized_entity_head(target_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "document":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {target_id!r} is not a document"
        )

    raw_cid = args.get("comment_id")
    if raw_cid is not None:
        comment_id = non_empty_str(raw_cid)
        if comment_id is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "comment_id must be a non-empty string"
            )
    else:
        comment_id = f"comment:{canonical_sha256({'cmd': ctx.command_id})[:16]}"

    if ctx.entity_exists_any_version(comment_id):
        if ctx.read_authorized_entity(comment_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY,
            f"Comment {comment_id!r} already exists and cannot be edited in place",
        )

    anchor_model: CommentAnchor | None = None
    raw_anchor = args.get("anchor")
    if raw_anchor is not None:
        if not isinstance(raw_anchor, dict):
            return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "anchor must be an object")
        try:
            anchor_model = CommentAnchor.model_validate(raw_anchor)
        except ValidationError as exc:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, f"Invalid comment anchor: {exc.errors()[0]['msg']}"
            )

    edges: list[EdgeWrite] = [
        EdgeWrite(
            src_entity_id=comment_id,
            edge_kind="comments_on",
            dst_entity_id=target_id,
            available_at=ctx.as_of,
            metadata={"target_version": head.version},
        )
    ]

    reply_to_cid = non_empty_str(args.get("reply_to_comment_id"))
    if reply_to_cid is not None:
        parent_comment = ctx.read_authorized_entity(reply_to_cid)
        if parent_comment is None or parent_comment.entity_type != "doc_comment":
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        if parent_comment.parent_entity_id != target_id:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "reply_to_comment_id belongs to a different document"
            )
        edges.append(
            EdgeWrite(
                src_entity_id=comment_id,
                edge_kind="replies_to",
                dst_entity_id=reply_to_cid,
                available_at=ctx.as_of,
            )
        )

    # CRITICAL TC-16 INVARIANT: @mentions emit edges ONLY; NEVER expand document or comment ACL!
    mentioned_ids, mention_edges, mention_err = resolve_non_granting_mentions(
        ctx, comment_id, args.get("mentions")
    )
    if mention_err is not None:
        return mention_err
    edges.extend(mention_edges)

    meta_model = DocumentCommentMetadata(
        target_entity_id=target_id,
        target_version=head.version,
        anchor=anchor_model,
        mentioned_actor_ids=mentioned_ids,
        reply_to_comment_id=reply_to_cid,
    )
    ew = EntityWrite(
        entity_id=comment_id,
        entity_type="doc_comment",
        parent_entity_id=target_id,
        parent_title=head.title,
        title=f"Comment on {head.title}",
        body_text=body,
        # STRICT ACL INHERITANCE: ONLY principals already authorized on head can see the comment!
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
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
        tool_name="comment_on_document",
        expected_versions={comment_id: 0},
        entity_writes=(ew,),
        edge_writes=tuple(edges),
        events=(
            EventSpec(
                event_type="document_comment_added",
                entity_refs=(target_id, comment_id),
                payload={
                    "comment_id": comment_id,
                    "target_entity_id": target_id,
                    "target_version": head.version,
                    "mentioned_actor_ids": list(mentioned_ids),
                },
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(
        cmd, extra_result={"comment_id": comment_id, "target_entity_id": target_id}
    )


def compile_delete_document_comment(
    ctx: ToolCompileContext, args: dict[str, Any]
) -> CompiledToolAction:
    """Positional soft-delete of a document comment (only author or ``acl_admin``)."""
    comment_id = non_empty_str(args.get("comment_id"))
    if comment_id is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "delete_document_comment requires comment_id"
        )
    head = ctx.fetch_authorized_entity_head(comment_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "doc_comment":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {comment_id!r} is not a doc_comment"
        )
    caps = ctx.actor.capabilities()
    if head.actor_id != ctx.actor.actor_id and "acl_admin" not in caps:
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Only the comment author or acl_admin can delete a comment"
        )

    target_id = str(head.metadata.get("target_entity_id") or head.parent_entity_id or "")
    ew = EntityWrite(
        entity_id=comment_id,
        entity_type="doc_comment",
        parent_entity_id=head.parent_entity_id,
        parent_title=head.parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        metadata=dict(head.metadata),
        is_deleted=True,
    )
    refs = (target_id, comment_id) if target_id else (comment_id,)
    cmd = KernelCommand(
        company_id=ctx.company_id,
        command_id=ctx.command_id,
        worker_epoch=ctx.worker_epoch,
        actor_id=ctx.actor.actor_id,
        actor_kind=ctx.actor.actor_kind,
        origin_kind=ctx.origin_kind,
        observed_seq=ctx.observed_seq,
        occurred_at=ctx.as_of,
        tool_name="delete_document_comment",
        expected_versions={comment_id: head.version},
        entity_writes=(ew,),
        events=(
            EventSpec(
                event_type="document_comment_deleted",
                entity_refs=refs,
                payload={"comment_id": comment_id, "target_entity_id": target_id},
            ),
        ),
        sim_cost_minutes=0.5,
    )
    return CompiledToolAction.commit(cmd, extra_result={"comment_id": comment_id})
