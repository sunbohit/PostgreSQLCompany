"""Document publishing, ACL update & rename compilers for ``knowledge_collab`` (TC-08 / TC-16)."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from pgcompany.contracts.kernel import (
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
    DocumentMetadata,
    DocumentRevisionKind,
    SemanticCheckRecord,
    StructuredDocumentContent,
    VersionedAttachmentRef,
)
from pgcompany.domains.knowledge_collab.rules import (
    SemanticWriteChecker,
    SemanticWriteDraft,
    is_valid_sha256_hex,
    run_optional_semantic_check,
    validate_versioned_attachments,
)

_KNOWN_DOC_META_KEYS: frozenset[str] = frozenset(
    {
        "path",
        "revision_kind",
        "content_edit_count",
        "structured_content",
        "attachment_refs",
        "custom_metadata",
        "semantic_check",
    }
)


def _is_read_only_doc_actor(ctx: ToolCompileContext) -> bool:
    return (
        ctx.actor.profile.get("can_edit_docs") is False
        or ctx.actor.profile.get("read_only_docs") is True
    )


def _can_modify_document_acl(ctx: ToolCompileContext, head: AuthorizedEntityHead) -> bool:
    caps = ctx.actor.capabilities()
    return head.actor_id == ctx.actor.actor_id or "acl_admin" in caps or "doc_editor" in caps


def _parse_existing_doc_metadata(head: AuthorizedEntityHead) -> DocumentMetadata:
    """Normalize existing/seed document metadata into canonical ``DocumentMetadata``."""
    raw = head.metadata if isinstance(head.metadata, dict) else {}
    raw_kind = raw.get("revision_kind")
    rev_kind: DocumentRevisionKind = (
        raw_kind
        if raw_kind in ("create", "content_edit", "acl_change", "rename")
        else ("create" if head.version == 1 else "content_edit")
    )
    raw_cnt = raw.get("content_edit_count")
    edit_cnt = (
        raw_cnt
        if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and raw_cnt >= 1
        else max(1, head.version)
    )
    raw_sc = raw.get("structured_content")
    sc_model = (
        StructuredDocumentContent.model_validate(raw_sc) if isinstance(raw_sc, dict) else None
    )
    raw_refs = raw.get("attachment_refs")
    att_refs = (
        tuple(VersionedAttachmentRef.model_validate(r) for r in raw_refs)
        if isinstance(raw_refs, list)
        else ()
    )
    raw_sem = raw.get("semantic_check")
    sem_model = SemanticCheckRecord.model_validate(raw_sem) if isinstance(raw_sem, dict) else None

    custom: dict[str, Any] = {}
    if isinstance(raw.get("custom_metadata"), dict):
        custom.update(raw["custom_metadata"])
    for k, v in raw.items():
        kl = str(k).lower()
        if (
            k not in _KNOWN_DOC_META_KEYS
            and kl not in SPOOFABLE_SYSTEM_ARG_KEYS
            and kl not in PROTECTED_DOCUMENT_METADATA_KEYS
        ):
            custom[str(k)] = v

    raw_path = raw.get("path")
    path_val = str(raw_path) if isinstance(raw_path, str) and raw_path.strip() else None
    return DocumentMetadata(
        path=path_val,
        revision_kind=rev_kind,
        content_edit_count=edit_cnt,
        structured_content=sc_model,
        attachment_refs=att_refs,
        custom_metadata=custom,
        semantic_check=sem_model,
    )


def _cascade_document_comment_acl_writes(
    ctx: ToolCompileContext,
    *,
    doc_entity_id: str,
    doc_title: str,
    new_tokens: tuple[int, ...],
) -> tuple[list[EntityWrite], dict[str, int]]:
    """Atomically synchronize all active child ``doc_comment`` ACLs to ``new_tokens`` (P1-1)."""
    normalized_new = tuple(sorted(set(new_tokens)))
    children = ctx.list_child_entity_heads(doc_entity_id, entity_types=("doc_comment",))
    writes: list[EntityWrite] = []
    expected_vers: dict[str, int] = {}
    for ch in children:
        if tuple(sorted(set(ch.acl_tokens))) == normalized_new:
            continue
        expected_vers[ch.entity_id] = ch.version
        writes.append(
            EntityWrite(
                entity_id=ch.entity_id,
                entity_type="doc_comment",
                parent_entity_id=ch.parent_entity_id,
                parent_title=doc_title,
                title=ch.title,
                body_text=ch.body_text,
                acl_tokens=normalized_new,
                available_at=ctx.as_of,
                metadata=dict(ch.metadata),
                binary_sha256=ch.binary_sha256,
            )
        )
    return writes, expected_vers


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
        prev_meta: DocumentMetadata | None = None
        eff_path: str | None = None
        eff_sc: StructuredDocumentContent | None = None
        eff_att_refs: tuple[VersionedAttachmentRef, ...] = ()
        eff_custom: dict[str, Any] = {}
    else:
        if head.entity_type != "document":
            return CompiledToolAction.reject(
                ERR_IMMUTABLE_ENTITY,
                f"Entity {entity_id!r} has type {head.entity_type!r} and is not editable here",
            )
        expected_ver = raw_exp if raw_exp is not None else head.version
        prev_meta = _parse_existing_doc_metadata(head)
        eff_path = prev_meta.path
        eff_sc = prev_meta.structured_content
        eff_att_refs = prev_meta.attachment_refs
        eff_custom = dict(prev_meta.custom_metadata)

        if args.get("visibility") is not None or shared_with:
            if not _can_modify_document_acl(ctx, head):
                return CompiledToolAction.reject(
                    ERR_UNAUTHORIZED_ACTION,
                    "Actor is not permitted to change ACL on this document",
                )
            if args.get("visibility") is None:
                return CompiledToolAction.reject(
                    ERR_INVALID_ARGUMENTS,
                    "Changing shared_with requires explicit visibility",
                )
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
                eff_custom[str(k)] = v

    raw_sc = args.get("structured_content")
    if raw_sc is not None:
        if not isinstance(raw_sc, dict):
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "structured_content must be an object"
            )
        try:
            eff_sc = StructuredDocumentContent.model_validate(raw_sc)
        except ValidationError as exc:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, f"Invalid structured_content: {exc.errors()[0]['msg']}"
            )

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
        eff_path = normalize_path(path_str)

    if eff_path is not None and ctx.has_case_insensitive_path_conflict(
        eff_path,
        exclude_entity_id=entity_id,
        parent_entity_id=parent_id,
    ):
        return CompiledToolAction.reject(
            ERR_PATH_CASE_CONFLICT,
            f"Case-insensitive path conflict for {eff_path!r}",
        )

    edges, att_refs, att_err = validate_versioned_attachments(
        ctx, entity_id, args.get("attachments")
    )
    if att_err is not None:
        return att_err
    if args.get("attachments") is not None:
        eff_att_refs = att_refs

    # Empty-edit guard compares canonical semantic content BEFORE bumping edit counters
    if (
        head is not None
        and prev_meta is not None
        and title == head.title
        and body == head.body_text
        and eff_binary == head.binary_sha256
        and eff_path == prev_meta.path
        and eff_sc == prev_meta.structured_content
        and eff_att_refs == prev_meta.attachment_refs
        and eff_custom == prev_meta.custom_metadata
    ):
        return CompiledToolAction.reject(
            ERR_EMPTY_EDIT_REFUSED,
            "Document content is identical to current version; empty edit refused",
        )

    rev_kind: DocumentRevisionKind = "create" if head is None else "content_edit"
    edit_cnt = 1 if prev_meta is None else prev_meta.content_edit_count + 1
    sem_rec = (
        run_optional_semantic_check(
            semantic_checker,
            SemanticWriteDraft(
                carrier_kind="document",
                actor_id=ctx.actor.actor_id,
                title=title,
                body_text=body,
                attachment_refs=eff_att_refs,
                as_of=ctx.as_of,
                metadata={"path": eff_path, "revision_kind": rev_kind},
            ),
        )
        if semantic_checker is not None
        else None
    )

    doc_meta_model = DocumentMetadata(
        path=eff_path,
        revision_kind=rev_kind,
        content_edit_count=edit_cnt,
        structured_content=eff_sc,
        attachment_refs=eff_att_refs,
        custom_metadata=eff_custom,
        semantic_check=sem_rec,
    )

    ew = EntityWrite(
        entity_id=entity_id,
        entity_type="document",
        parent_entity_id=parent_id,
        parent_title=parent_title,
        title=title,
        body_text=body,
        acl_tokens=acl_tokens,
        available_at=ctx.as_of,
        metadata=doc_meta_model.model_dump(mode="json", exclude_none=True),
        binary_sha256=eff_binary,
    )

    all_entity_writes: list[EntityWrite] = [ew]
    all_expected_vers: dict[str, int] = {entity_id: expected_ver}
    if head is not None and tuple(sorted(set(acl_tokens))) != tuple(sorted(set(head.acl_tokens))):
        cmt_writes, cmt_vers = _cascade_document_comment_acl_writes(
            ctx, doc_entity_id=entity_id, doc_title=title, new_tokens=acl_tokens
        )
        all_entity_writes.extend(cmt_writes)
        all_expected_vers.update(cmt_vers)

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
        expected_versions=all_expected_vers,
        entity_writes=tuple(all_entity_writes),
        edge_writes=tuple(edges),
        obligation_writes=tuple(obligation_writes),
        events=(
            EventSpec(
                event_type="document_published",
                entity_refs=tuple(w.entity_id for w in all_entity_writes),
                payload={
                    "entity_id": entity_id,
                    "path": eff_path,
                    "revision_kind": rev_kind,
                    "content_edit_count": edit_cnt,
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

    if not _can_modify_document_acl(ctx, head):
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

    # Pure ACL tool: never runs EMPTY_EDIT_REFUSED and NEVER increments content_edit_count!
    if tuple(sorted(set(new_tokens))) == tuple(sorted(set(head.acl_tokens))):
        return CompiledToolAction.reject(
            ERR_NO_ACL_CHANGE, "Requested ACL tokens match current document ACL"
        )

    prev_meta = _parse_existing_doc_metadata(head)
    updated_meta_model = prev_meta.model_copy(update={"revision_kind": "acl_change"})

    ew = EntityWrite(
        entity_id=entity_id,
        entity_type="document",
        parent_entity_id=parent_id,
        parent_title=parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=new_tokens,
        available_at=ctx.as_of,
        metadata=updated_meta_model.model_dump(mode="json", exclude_none=True),
        binary_sha256=head.binary_sha256,
    )

    # P1-1: Atomically cascade ACL change to every active child doc_comment!
    cmt_writes, cmt_vers = _cascade_document_comment_acl_writes(
        ctx, doc_entity_id=entity_id, doc_title=head.title, new_tokens=new_tokens
    )
    all_writes = (ew, *cmt_writes)
    all_expected = {entity_id: expected_ver, **cmt_vers}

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
        expected_versions=all_expected,
        entity_writes=all_writes,
        events=(
            EventSpec(
                event_type="document_acl_updated",
                entity_refs=tuple(w.entity_id for w in all_writes),
                payload={
                    "entity_id": entity_id,
                    "visibility": visibility,
                    "content_edit_count": updated_meta_model.content_edit_count,
                    "cascaded_comment_count": len(cmt_writes),
                },
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(
        cmd,
        extra_result={
            "entity_id": entity_id,
            "cascaded_comment_count": len(cmt_writes),
        },
    )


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

    prev_meta = _parse_existing_doc_metadata(head)
    eff_title = new_title if new_title is not None else head.title
    eff_path = new_path if new_path is not None else prev_meta.path
    if eff_title == head.title and eff_path == prev_meta.path:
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

    updated_meta_model = prev_meta.model_copy(update={"path": eff_path, "revision_kind": "rename"})

    ew = EntityWrite(
        entity_id=entity_id,
        entity_type="document",
        parent_entity_id=head.parent_entity_id,
        parent_title=head.parent_title,
        title=eff_title,
        body_text=head.body_text,
        acl_tokens=head.acl_tokens,
        available_at=ctx.as_of,
        metadata=updated_meta_model.model_dump(mode="json", exclude_none=True),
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
                    "content_edit_count": updated_meta_model.content_edit_count,
                },
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(cmd, extra_result={"entity_id": entity_id})


__all__ = [
    "compile_publish_document",
    "compile_rename_document",
    "compile_update_document_acl",
]
