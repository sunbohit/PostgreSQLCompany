"""Pull Request, Code Review (no self-approval), and atomic Merge compilers for ``software_eng``."""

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
    ERR_EMPTY_EDIT_REFUSED,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RESOURCE_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    CompiledToolAction,
    ToolCompileContext,
)
from pgcompany.domains.software_eng._helpers import (
    extract_str_list,
    non_empty_str,
    resolve_eng_acl,
)


def compile_open_pull_request(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    pr_id = non_empty_str(args.get("pr_id"))
    title = non_empty_str(args.get("title"))
    body = non_empty_str(args.get("body"))
    source_branch = non_empty_str(args.get("source_branch"))
    head_sha = non_empty_str(args.get("head_sha"))
    target_branch = non_empty_str(args.get("target_branch")) or "main"
    if pr_id is None or title is None or body is None or source_branch is None or head_sha is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "open_pull_request requires pr_id, title, body, source_branch, and head_sha",
        )
    if source_branch == target_branch:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "source_branch must differ from target_branch"
        )

    linked_issues = extract_str_list(args.get("linked_issue_ids"))
    shared_with = extract_str_list(args.get("shared_with"))
    if linked_issues is None or shared_with is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "linked_issue_ids and shared_with must be lists of strings"
        )
    raw_req_app = args.get("required_approvals")
    if raw_req_app is not None and (type(raw_req_app) is not int or raw_req_app < 1):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "required_approvals must be an integer >= 1"
        )
    raw_exp = args.get("expected_version")
    if raw_exp is not None and (type(raw_exp) is not int or raw_exp < 0):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "expected_version must be a non-negative integer"
        )

    # Validate all linked issues exist and are readable by caller (zero existence oracle)
    sorted_issues = sorted(set(linked_issues))
    edges: list[EdgeWrite] = []
    for iid in sorted_issues:
        i_head = ctx.fetch_authorized_entity_head(iid)
        if i_head is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        if i_head.entity_type != "issue":
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, f"Linked entity {iid!r} is not an issue"
            )
        edges.append(
            EdgeWrite(
                src_entity_id=pr_id,
                edge_kind="fixes",
                dst_entity_id=iid,
                available_at=ctx.as_of,
            )
        )

    head = ctx.fetch_authorized_entity_head(pr_id)
    if head is None:
        if ctx.entity_exists_any_version(pr_id):
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        expected_ver = raw_exp if raw_exp is not None else 0
        space_id = non_empty_str(args.get("space_id"))
        visibility = non_empty_str(args.get("visibility")) or (
            "container" if space_id else "internal"
        )
        acl_tokens, parent_id, parent_title, acl_err = resolve_eng_acl(
            ctx, visibility=visibility, space_id=space_id, shared_with=shared_with
        )
        if acl_err is not None:
            return acl_err
        meta: dict[str, Any] = {
            "author_id": ctx.actor.actor_id,
            "contributors": [ctx.actor.actor_id],
            "source_branch": source_branch,
            "target_branch": target_branch,
            "head_sha": head_sha,
            "linked_issue_ids": sorted_issues,
            "required_approvals": raw_req_app if raw_req_app is not None else 1,
            "status": "open",
            "approvals": [],
            "changes_requested_by": [],
        }
    else:
        if head.entity_type != "pull_request":
            return CompiledToolAction.reject(
                ERR_IMMUTABLE_ENTITY, f"Entity {pr_id!r} is not a pull_request"
            )
        if head.metadata.get("status") in ("merged", "closed"):
            return CompiledToolAction.reject(
                ERR_IMMUTABLE_ENTITY,
                f"Pull request {pr_id!r} is {head.metadata.get('status')!r} and immutable",
            )
        # Reject silent ACL/space mutations on existing PRs
        if args.get("visibility") is not None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "Cannot change pull request visibility via open_pull_request",
            )
        req_space = args.get("space_id")
        if req_space is not None and non_empty_str(req_space) != head.parent_entity_id:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS,
                "Cannot move an existing pull request to a different space_id",
            )

        existing_req_approvals = int(head.metadata.get("required_approvals", 1))
        if raw_req_app is not None and raw_req_app < existing_req_approvals:
            return CompiledToolAction.reject(
                ERR_UNAUTHORIZED_ACTION,
                f"Cannot lower required_approvals on {pr_id!r} below {existing_req_approvals}",
            )

        expected_ver = raw_exp if raw_exp is not None else head.version
        acl_tokens = head.acl_tokens
        parent_id = head.parent_entity_id
        parent_title = head.parent_title
        meta = dict(head.metadata)
        # Preserve original author_id + all code contributors across revisions
        orig_author = str(head.metadata.get("author_id") or head.actor_id)
        prior_contribs = {str(c) for c in head.metadata.get("contributors", [orig_author])}
        prior_contribs.add(orig_author)
        prior_contribs.add(ctx.actor.actor_id)
        meta["author_id"] = orig_author
        meta["contributors"] = sorted(prior_contribs)
        meta["source_branch"] = source_branch
        meta["target_branch"] = target_branch
        if sorted_issues:
            meta["linked_issue_ids"] = sorted_issues
        effective_req_approvals = raw_req_app if raw_req_app is not None else existing_req_approvals
        meta["required_approvals"] = effective_req_approvals

        # Pushing a new head_sha invalidates all approvals; otherwise prune any approver who
        # became a code contributor and recompute PR status against effective_req_approvals.
        if head_sha != head.metadata.get("head_sha"):
            meta["head_sha"] = head_sha
            meta["approvals"] = []
            meta["changes_requested_by"] = []
            meta["status"] = "open"
        else:
            valid_approvals = sorted(
                str(a) for a in meta.get("approvals", []) if str(a) not in prior_contribs
            )
            changes_req = sorted(str(a) for a in meta.get("changes_requested_by", []))
            meta["approvals"] = valid_approvals
            if changes_req:
                meta["status"] = "changes_requested"
            elif len(valid_approvals) >= effective_req_approvals:
                meta["status"] = "approved"
            else:
                meta["status"] = "open"

    ew = EntityWrite(
        entity_id=pr_id,
        entity_type="pull_request",
        parent_entity_id=parent_id,
        parent_title=parent_title,
        title=title,
        body_text=body,
        acl_tokens=acl_tokens,
        available_at=ctx.as_of,
        metadata=meta,
    )
    if head is not None and ew.content_sha256() == head.content_sha256:
        return CompiledToolAction.reject(
            ERR_EMPTY_EDIT_REFUSED, "Pull request content is identical; empty edit refused"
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
        tool_name="open_pull_request",
        expected_versions={pr_id: expected_ver},
        entity_writes=(ew,),
        edge_writes=tuple(edges),
        events=(
            EventSpec(
                event_type="pull_request_opened" if expected_ver == 0 else "pull_request_updated",
                entity_refs=(pr_id, *sorted_issues),
                payload={"pr_id": pr_id, "head_sha": head_sha, "source_branch": source_branch},
            ),
        ),
        sim_cost_minutes=10.0,
    )
    return CompiledToolAction.commit(cmd, extra_result={"entity_id": pr_id, "pr_id": pr_id})


def compile_submit_code_review(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    pr_id = non_empty_str(args.get("pr_id"))
    decision = non_empty_str(args.get("decision"))
    body = non_empty_str(args.get("body"))
    if (
        pr_id is None
        or decision not in ("approved", "changes_requested", "commented")
        or body is None
    ):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS,
            "submit_code_review requires pr_id, valid decision, and non-empty body",
        )

    pr_head = ctx.fetch_authorized_entity_head(pr_id)
    if pr_head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if pr_head.entity_type != "pull_request":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {pr_id!r} is not a pull_request"
        )
    if pr_head.metadata.get("status") in ("merged", "closed"):
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Pull request {pr_id!r} is already {pr_head.metadata['status']}"
        )

    # HARD INVARIANT: PR authors & code contributors cannot review/self-approve their own PR
    original_author = str(pr_head.metadata.get("author_id") or pr_head.actor_id)
    code_authors = {original_author} | {
        str(c) for c in pr_head.metadata.get("contributors", (original_author,))
    }
    if decision in ("approved", "changes_requested") and ctx.actor.actor_id in code_authors:
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            "PR authors are strictly forbidden from reviewing or self-approving their own PR",
        )

    raw_rev_id = args.get("review_id")
    if raw_rev_id is not None:
        review_id = non_empty_str(raw_rev_id)
        if review_id is None:
            return CompiledToolAction.reject(
                ERR_INVALID_ARGUMENTS, "review_id must be a non-empty string"
            )
    else:
        review_id = f"review:{canonical_sha256({'cmd': ctx.command_id})[:12]}"

    if ctx.entity_exists_any_version(review_id):
        if ctx.read_authorized_entity(review_id) is None:
            return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Code review {review_id!r} already exists"
        )

    raw_exp = args.get("expected_pr_version")
    if raw_exp is not None and (type(raw_exp) is not int or raw_exp < 1):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "expected_pr_version must be an integer >= 1"
        )
    expected_pr_ver = raw_exp if raw_exp is not None else pr_head.version

    review_ew = EntityWrite(
        entity_id=review_id,
        entity_type="code_review",
        parent_entity_id=pr_id,
        parent_title=pr_head.title,
        title=f"Review ({decision}): {pr_head.title}",
        body_text=body,
        acl_tokens=pr_head.acl_tokens,
        available_at=ctx.as_of,
        metadata={
            "pr_id": pr_id,
            "head_sha": pr_head.metadata.get("head_sha"),
            "decision": decision,
            "reviewer_id": ctx.actor.actor_id,
        },
    )

    entity_writes: list[EntityWrite] = [review_ew]
    expected_versions: dict[str, int] = {review_id: 0}
    new_pr_status = str(pr_head.metadata.get("status", "open"))

    if decision in ("approved", "changes_requested"):
        approvals = {str(a) for a in pr_head.metadata.get("approvals", [])}
        changes_req = {str(a) for a in pr_head.metadata.get("changes_requested_by", [])}
        required_approvals = int(pr_head.metadata.get("required_approvals", 1))
        if decision == "approved":
            approvals.add(ctx.actor.actor_id)
            changes_req.discard(ctx.actor.actor_id)
            non_author = [a for a in approvals if a not in code_authors]
            new_pr_status = (
                "approved"
                if (not changes_req and len(non_author) >= required_approvals)
                else "open"
            )
        else:
            approvals.discard(ctx.actor.actor_id)
            changes_req.add(ctx.actor.actor_id)
            new_pr_status = "changes_requested"

        updated_meta = dict(pr_head.metadata)
        updated_meta["author_id"] = original_author
        updated_meta["approvals"] = sorted(approvals)
        updated_meta["changes_requested_by"] = sorted(changes_req)
        updated_meta["status"] = new_pr_status

        entity_writes.append(
            EntityWrite(
                entity_id=pr_id,
                entity_type="pull_request",
                parent_entity_id=pr_head.parent_entity_id,
                parent_title=pr_head.parent_title,
                title=pr_head.title,
                body_text=pr_head.body_text,
                acl_tokens=pr_head.acl_tokens,
                available_at=ctx.as_of,
                metadata=updated_meta,
                binary_sha256=pr_head.binary_sha256,
            )
        )
        expected_versions[pr_id] = expected_pr_ver

    cmd = KernelCommand(
        company_id=ctx.company_id,
        command_id=ctx.command_id,
        worker_epoch=ctx.worker_epoch,
        actor_id=ctx.actor.actor_id,
        actor_kind=ctx.actor.actor_kind,
        origin_kind=ctx.origin_kind,
        observed_seq=ctx.observed_seq,
        occurred_at=ctx.as_of,
        tool_name="submit_code_review",
        expected_versions=expected_versions,
        entity_writes=tuple(entity_writes),
        edge_writes=(
            EdgeWrite(
                src_entity_id=review_id,
                edge_kind="reviews",
                dst_entity_id=pr_id,
                available_at=ctx.as_of,
            ),
        ),
        events=(
            EventSpec(
                event_type="code_review_submitted",
                entity_refs=(review_id, pr_id),
                payload={
                    "review_id": review_id,
                    "pr_id": pr_id,
                    "decision": decision,
                    "pr_status": new_pr_status,
                },
            ),
        ),
        sim_cost_minutes=8.0,
    )
    return CompiledToolAction.commit(
        cmd,
        extra_result={
            "review_id": review_id,
            "pr_id": pr_id,
            "decision": decision,
            "pr_status": new_pr_status,
        },
    )


def compile_merge_pull_request(ctx: ToolCompileContext, args: dict[str, Any]) -> CompiledToolAction:
    pr_id = non_empty_str(args.get("pr_id"))
    if pr_id is None:
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "merge_pull_request requires non-empty pr_id"
        )
    merge_note = args.get("merge_note", "")
    if not isinstance(merge_note, str):
        return CompiledToolAction.reject(ERR_INVALID_ARGUMENTS, "merge_note must be a string")

    pr_head = ctx.fetch_authorized_entity_head(pr_id)
    if pr_head is None:
        return CompiledToolAction.reject(ERR_RESOURCE_UNAVAILABLE, NEUTRAL_UNAVAILABLE_MESSAGE)
    if pr_head.entity_type != "pull_request":
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, f"Entity {pr_id!r} is not a pull_request"
        )
    if pr_head.metadata.get("status") in ("merged", "closed"):
        return CompiledToolAction.reject(
            ERR_IMMUTABLE_ENTITY, f"Pull request {pr_id!r} is already {pr_head.metadata['status']}"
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
        pr_head.metadata.get("status") != "approved"
        or changes_req
        or len(valid_approvers) < required_approvals
    ):
        return CompiledToolAction.reject(
            ERR_UNAUTHORIZED_ACTION,
            f"Pull request {pr_id!r} requires at least {required_approvals} non-author approval(s) "
            "with zero outstanding change requests before merge",
        )

    raw_exp = args.get("expected_pr_version")
    if raw_exp is not None and (type(raw_exp) is not int or raw_exp < 1):
        return CompiledToolAction.reject(
            ERR_INVALID_ARGUMENTS, "expected_pr_version must be an integer >= 1"
        )
    expected_pr_ver = raw_exp if raw_exp is not None else pr_head.version

    new_pr_meta = dict(pr_head.metadata)
    new_pr_meta["status"] = "merged"
    new_pr_meta["merged_by"] = ctx.actor.actor_id
    new_pr_meta["merged_at"] = ctx.as_of.isoformat()
    new_pr_meta["merge_note"] = merge_note

    entity_writes: list[EntityWrite] = [
        EntityWrite(
            entity_id=pr_id,
            entity_type="pull_request",
            parent_entity_id=pr_head.parent_entity_id,
            parent_title=pr_head.parent_title,
            title=pr_head.title,
            body_text=pr_head.body_text,
            acl_tokens=pr_head.acl_tokens,
            available_at=ctx.as_of,
            metadata=new_pr_meta,
            binary_sha256=pr_head.binary_sha256,
        )
    ]
    expected_versions: dict[str, int] = {pr_id: expected_pr_ver}
    closed_issue_ids: list[str] = []

    # Multi-entity atomic commit: close every authorized open linked issue in the same transaction
    for raw_iid in pr_head.metadata.get("linked_issue_ids", []):
        iid = str(raw_iid)
        issue_head = ctx.fetch_authorized_entity_head(iid)
        if (
            issue_head is not None
            and issue_head.entity_type == "issue"
            and issue_head.metadata.get("status") != "closed"
        ):
            issue_meta = dict(issue_head.metadata)
            issue_meta["status"] = "closed"
            issue_meta["closed_by_pr"] = pr_id
            issue_meta["closed_at"] = ctx.as_of.isoformat()
            entity_writes.append(
                EntityWrite(
                    entity_id=iid,
                    entity_type="issue",
                    parent_entity_id=issue_head.parent_entity_id,
                    parent_title=issue_head.parent_title,
                    title=issue_head.title,
                    body_text=issue_head.body_text,
                    acl_tokens=issue_head.acl_tokens,
                    available_at=ctx.as_of,
                    metadata=issue_meta,
                    binary_sha256=issue_head.binary_sha256,
                )
            )
            expected_versions[iid] = issue_head.version
            closed_issue_ids.append(iid)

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
        tool_name="merge_pull_request",
        expected_versions=expected_versions,
        entity_writes=tuple(entity_writes),
        obligation_writes=tuple(obligation_writes),
        events=(
            EventSpec(
                event_type="pull_request_merged",
                entity_refs=(pr_id, *closed_issue_ids),
                payload={"pr_id": pr_id, "closed_issue_ids": closed_issue_ids},
            ),
        ),
        sim_cost_minutes=3.0,
    )
    return CompiledToolAction.commit(
        cmd, extra_result={"pr_id": pr_id, "closed_issue_ids": closed_issue_ids}
    )
