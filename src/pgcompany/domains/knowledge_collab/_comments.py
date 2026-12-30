"""Document comment & positional soft-delete compilers for ``knowledge_collab`` (TC-16).

Enforces:
- Strict ACL inheritance from the parent document (``@mentions`` emit edges ONLY and NEVER
  expand document or comment ``acl_tokens``);
- Append-only comment text (positional soft-delete by author or ``acl_admin`` only; never
  edits historical comment body in place).
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.kernel import EdgeWrite, EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE
from pgcompany.contracts.tools import (
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains.knowledge_collab._helpers import non_empty_str
from pgcompany.domains.knowledge_collab.entities import (
    CommentAnchor,
    DocumentCommentMetadata,
)
from pgcompany.domains.knowledge_collab.rules import resolve_non_granting_mentions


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


__all__ = ["compile_comment_on_document", "compile_delete_document_comment"]
