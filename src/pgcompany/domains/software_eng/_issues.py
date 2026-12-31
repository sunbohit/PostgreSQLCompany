"""Read, issue creation, and security disclosure compilers for ``software_eng``."""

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
    ERR_NO_ACL_CHANGE,
    ERR_RECIPIENT_NOT_FOUND,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains.software_eng._helpers import (
    extract_str_list,
    non_empty_str,
    parse_aware_iso,
    resolve_eng_acl,
)

_VALID_SEVERITIES: frozenset[str] = frozenset({"low", "medium", "high", "critical"})


def compile_read_record(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    """Pure read-only point read through ``observe()``."""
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


def compile_create_issue(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    title = non_empty_str(args.get("title"))
    body = non_empty_str(args.get("body"))
    if title is None or body is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "create_issue requires non-empty title and body"
        )
    severity = non_empty_str(args.get("severity")) or "medium"
    if severity not in _VALID_SEVERITIES:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Unsupported severity={severity!r}"
        )
    is_security = args.get("is_security", False)
    if type(is_security) is not bool:
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "is_security must be a boolean")

    raw_issue_id = args.get("issue_id")
    if raw_issue_id is not None:
        issue_id = non_empty_str(raw_issue_id)
        if issue_id is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "issue_id must be a non-empty string"
            )
    else:
        issue_id = f"issue:{canonical_sha256({'cmd': ctx.command_id})[:12]}"

    if ctx.entity_exists_any_version(issue_id):
        if ctx.read_authorized_entity(issue_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(ERR_IMMUTABLE_ENTITY, f"Issue {issue_id!r} already exists")

    space_id = non_empty_str(args.get("space_id"))
    shared_with = extract_str_list(args.get("shared_with"))
    if shared_with is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "shared_with must be a list of strings"
        )

    default_vis = (
        "container"
        if space_id
        else ("private" if ctx.actor.actor_kind == "external" else "internal")
    )
    visibility = non_empty_str(args.get("visibility")) or default_vis
    acl_tokens, parent_id, parent_title, acl_err = resolve_eng_acl(
        ctx,
        visibility=visibility,
        space_id=space_id,
        shared_with=shared_with,
        allow_external_container_report=True,
    )
    if acl_err is not None:
        return acl_err

    raw_create_ob = args.get("create_obligation")
    if raw_create_ob is not None and type(raw_create_ob) is not bool:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "create_obligation must be a boolean or null"
        )

    edges: list[EdgeWrite] = []
    obligations: list[ObligationWrite] = []
    assignee_id: str | None = None
    raw_assignee = args.get("assignee")
    if raw_assignee is not None:
        assignee_ref = non_empty_str(raw_assignee)
        if assignee_ref is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "assignee must be a non-empty string"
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
                ERR_RECIPIENT_NOT_FOUND, f"Internal assignee {assignee_ref!r} not found"
            )
        assignee_id = res.candidate.target_id
        edges.append(
            EdgeWrite(
                src_entity_id=issue_id,
                edge_kind="assigned_to",
                dst_entity_id=assignee_id,
                available_at=ctx.as_of,
            )
        )

    # TC-28: Create an obligation ONLY when assignee is explicitly assigned (unless
    # create_obligation=False) OR when create_obligation=True is explicitly requested.
    should_create_ob = raw_create_ob if raw_create_ob is not None else (assignee_id is not None)
    if should_create_ob:
        raw_due = args.get("due_at")
        due_at = parse_aware_iso(raw_due) if raw_due is not None else None
        if raw_due is not None and due_at is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "due_at must be an aware ISO-8601 timestamp"
            )
        ob_id = non_empty_str(args.get("obligation_id")) or f"ob:{issue_id}"
        obligations.append(
            ObligationWrite(
                obligation_id=ob_id,
                owner_id=assignee_id or ctx.actor.actor_id,
                requester_id=ctx.actor.actor_id,
                source_entity_id=issue_id,
                obligation_kind="task",
                state="open",
                due_at=due_at,
                required_artifact=issue_id,
            )
        )

    ew = EntityWrite(
        entity_id=issue_id,
        entity_type="issue",
        parent_entity_id=parent_id,
        parent_title=parent_title,
        title=title,
        body_text=body,
        acl_tokens=acl_tokens,
        available_at=ctx.as_of,
        metadata={
            "status": "open",
            "severity": severity,
            "is_security": is_security,
            "reporter_id": ctx.actor.actor_id,
            "assignee_id": assignee_id,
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
        tool_name="create_issue",
        expected_versions={issue_id: 0},
        entity_writes=(ew,),
        edge_writes=tuple(edges),
        obligation_writes=tuple(obligations),
        events=(
            EventSpec(
                event_type="issue_created",
                entity_refs=(issue_id,),
                payload={
                    "issue_id": issue_id,
                    "severity": severity,
                    "is_security": is_security,
                    "assignee_id": assignee_id,
                },
            ),
        ),
        sim_cost_minutes=3.0,
    )
    return CompiledToolAction.commit(
        cmd, extra_result={"entity_id": issue_id, "issue_id": issue_id}
    )


def compile_disclose_issue(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    """Update issue ACL (embargo <-> disclosure) without tripping empty-edit check."""
    issue_id = non_empty_str(args.get("issue_id"))
    visibility = non_empty_str(args.get("visibility"))
    if issue_id is None or visibility is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "disclose_issue requires issue_id and visibility"
        )
    shared_with = extract_str_list(args.get("shared_with"))
    if shared_with is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "shared_with must be a list of strings"
        )

    head = ctx.fetch_authorized_entity_head(issue_id)
    if head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if head.entity_type != "issue":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {issue_id!r} is not an issue"
        )

    caps = ctx.actor.capabilities()
    reporter_id = str(head.metadata.get("reporter_id") or head.actor_id)
    if ctx.actor.actor_id != reporter_id and "secops_admin" not in caps and "acl_admin" not in caps:
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION, "Actor is not permitted to change ACL on this issue"
        )

    raw_exp = args.get("expected_version")
    if raw_exp is not None and (type(raw_exp) is not int or raw_exp < 1):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "expected_version must be an integer >= 1"
        )
    expected_ver = raw_exp if raw_exp is not None else head.version

    space_id = non_empty_str(args.get("space_id")) or head.parent_entity_id
    new_tokens, parent_id, resolved_title, acl_err = resolve_eng_acl(
        ctx, visibility=visibility, space_id=space_id, shared_with=shared_with
    )
    if acl_err is not None:
        return acl_err
    parent_title = resolved_title or (
        head.parent_title if parent_id == head.parent_entity_id else ""
    )

    if tuple(sorted(set(new_tokens))) == tuple(sorted(set(head.acl_tokens))):
        return CompiledToolAction.reject(
            ERR_NO_ACL_CHANGE, "Requested ACL tokens match current issue ACL"
        )

    new_meta = dict(head.metadata)
    new_meta["disclosed"] = visibility == "internal"
    new_meta["acl_updated_by"] = ctx.actor.actor_id

    ew = EntityWrite(
        entity_id=issue_id,
        entity_type="issue",
        parent_entity_id=parent_id,
        parent_title=parent_title,
        title=head.title,
        body_text=head.body_text,
        acl_tokens=new_tokens,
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
        tool_name="disclose_issue",
        expected_versions={issue_id: expected_ver},
        entity_writes=(ew,),
        events=(
            EventSpec(
                event_type="issue_acl_updated",
                entity_refs=(issue_id,),
                payload={"issue_id": issue_id, "visibility": visibility},
            ),
        ),
        sim_cost_minutes=1.0,
    )
    return CompiledToolAction.commit(
        cmd, extra_result={"entity_id": issue_id, "issue_id": issue_id}
    )
