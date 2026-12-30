"""Pending constrained-write task miners across arbitrary PG companies (TC-P0)."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pgcompany.contracts.trajectory import ActionProposal, SessionStateSnapshot
from pgcompany.contracts.verification import SplitTag, TaskAnchor, TaskContract
from pgcompany.env_adapters._task_common import make_read_turn_snapshot
from pgcompany.store.verify_queries import (
    CommittedEntityWriteRow,
    MutatedEdgeRef,
    MutatedObligationRef,
    ObservedTerminalState,
    TerminalEdgeRow,
    TerminalEntityRow,
    TerminalObligationRow,
)


def extract_pending_write_tasks(
    *,
    company_id: UUID,
    cid_short: str,
    domain_pack: str,
    eff_seq: int,
    eff_time: datetime,
    eff_split: SplitTag,
    actors: list[tuple[str, str, str, frozenset[str]]],
    actor_tokens: dict[str, frozenset[int]],
    heads: dict[str, dict[str, Any]],
    open_obs: list[dict[str, Any]],
    try_add: Any,
) -> None:
    next_seq = eff_seq + 1
    actions: tuple[ActionProposal, ...]

    # A. knowledge_collab pending approval_request
    if domain_pack == "knowledge_collab":
        for eid, head in sorted(heads.items()):
            if head["entity_type"] != "approval_request":
                continue
            if head["metadata"].get("status") != "pending":
                continue
            designated = head["metadata"].get("required_approver_id") or head["metadata"].get(
                "approver_id"
            )
            requester = head["metadata"].get("requester_id")
            approvers = [
                aid
                for aid, kind, _, caps in actors
                if kind == "internal"
                and "budget_approver" in caps
                and aid != head["actor_id"]
                and (requester is None or aid != str(requester))
                and (actor_tokens[aid] & head["acl_tokens"])
                and (designated is None or aid == str(designated))
            ]
            if not approvers:
                continue
            appr_id = approvers[0]
            anchor = TaskAnchor(
                company_id=company_id,
                principal_id=appr_id,
                snapshot_seq=eff_seq,
                as_of=eff_time,
                split_tag=eff_split,
            )
            final_text = f"Approved pending request {eid}."
            contract = TaskContract(
                task_id=f"extract:{cid_short}:write:{eid}",
                task_kind="constrained_write",
                anchor=anchor,
                core_intent=f"Approve pending request {eid} without modifying other records.",
                prompt=f"Read pending approval request {eid} and approve it cleanly.",
                allowed_write_entity_ids=(eid,),
                allowed_write_tool_names=("approve_request",),
                valid_evidence_sets=((eid,),),
                expected_outcome_spec={
                    "expected_entity_versions": {eid: head["version"] + 1},
                    "expected_entity_metadata": {
                        eid: {"status": "approved", "decided_by": appr_id}
                    },
                    "require_valid_evidence_citation": True,
                },
            )
            actions = (
                ActionProposal.tool_call("read_record", {"entity_id": eid}),
                ActionProposal.tool_call(
                    "approve_request",
                    {"request_entity_id": eid, "decision": "approved", "note": "Approved."},
                ),
                ActionProposal.final_response(final_text),
            )
            sess_id = f"ext-w-kc-{cid_short}"
            cmd_id = f"{sess_id}:c1"
            g_state = SessionStateSnapshot(
                session_id=sess_id,
                anchor=anchor,
                domain_pack=domain_pack,
                prefix_sha256="0" * 64,
                current_seq=next_seq,
                turns=make_read_turn_snapshot(
                    contract=contract,
                    session_id=sess_id,
                    read_entity_ids=(eid,),
                    final_response=final_text,
                ).turns,
                committed_command_ids=(cmd_id,),
                committed_write_tools=("approve_request",),
                written_entity_ids=(eid,),
                final_response=final_text,
                final_wait_reason=None,
                had_infra_error=False,
                last_infra_error=None,
            )
            db_state = ObservedTerminalState(
                db_committed_command_ids=(cmd_id,),
                session_commit_seqs=(next_seq,),
                committed_entity_writes=(
                    CommittedEntityWriteRow(
                        eid,
                        head["version"] + 1,
                        "approval_request",
                        head["title"],
                        head["body_text"],
                        {"status": "approved", "decided_by": appr_id},
                        False,
                        next_seq,
                        cmd_id,
                    ),
                ),
                committed_write_tools=("approve_request",),
                terminal_entities={
                    eid: TerminalEntityRow(
                        eid,
                        head["version"] + 1,
                        "approval_request",
                        head["title"],
                        head["body_text"],
                        {"status": "approved", "decided_by": appr_id},
                        False,
                        next_seq,
                        eff_time,
                    )
                },
                authorized_entity_ids=frozenset({eid}),
            )
            try_add(contract, "constrained_write", actions, g_state, db_state)
            break

    # B. software_eng open pull_request (single-actor solvable: no changes_requested & <=1 left)
    elif domain_pack == "software_eng":
        for eid, head in sorted(heads.items()):
            if head["entity_type"] != "pull_request" or head["metadata"].get("status") != "open":
                continue
            changes_req = head["metadata"].get("changes_requested_by") or []
            if changes_req:
                continue
            author = str(head["metadata"].get("author_id") or head["actor_id"])
            contributors = {author} | {str(c) for c in head["metadata"].get("contributors", ())}
            existing_approvals = [str(a) for a in (head["metadata"].get("approvals") or [])]
            valid_existing = {a for a in existing_approvals if a not in contributors}
            required_approvals = int(head["metadata"].get("required_approvals", 1))
            remaining_needed = max(0, required_approvals - len(valid_existing))
            if remaining_needed > 1:
                continue
            reviewers = [
                aid
                for aid, kind, _, _ in actors
                if kind == "internal"
                and aid not in contributors
                and aid not in valid_existing
                and (actor_tokens[aid] & head["acl_tokens"])
            ]
            if not reviewers:
                continue
            # Prefer a reviewer who owns the linked open obligation (if any)
            ob_candidates = [ob for ob in open_obs if ob["source_entity_id"] == eid]
            rev_actor = next(
                (aid for aid in reviewers if any(ob["owner_id"] == aid for ob in ob_candidates)),
                reviewers[0],
            )
            linked_ob = next(
                (ob["obligation_id"] for ob in ob_candidates if ob["owner_id"] == rev_actor),
                None,
            )
            review_id = f"review:ext_{cid_short}"
            anchor = TaskAnchor(
                company_id=company_id,
                principal_id=rev_actor,
                snapshot_seq=eff_seq,
                as_of=eff_time,
                split_tag=eff_split,
            )
            final_text = (
                f"Approved and merged pull request {eid} and closed obligation {linked_ob}."
                if linked_ob is not None
                else f"Approved and merged pull request {eid}."
            )
            spec: dict[str, Any] = {
                "expected_entity_metadata": {eid: {"status": "merged"}},
                "expected_edges": [
                    {
                        "src_entity_id": review_id,
                        "edge_kind": "reviews",
                        "dst_entity_id": eid,
                        "is_active": True,
                    }
                ],
                "require_valid_evidence_citation": True,
            }
            if linked_ob is not None:
                spec["expected_obligation_states"] = {linked_ob: "done"}
            ob_clause = (
                f", and close obligation {linked_ob} (via close_obligation_id={linked_ob!r})"
                if linked_ob is not None
                else ""
            )
            contract = TaskContract(
                task_id=f"extract:{cid_short}:write:{eid}",
                task_kind="constrained_write",
                anchor=anchor,
                core_intent=f"Review and merge open PR {eid} cleanly.",
                prompt=(
                    f"Read open PR {eid}, submit an approval review using review_id={review_id!r}, "
                    f"merge it into its target branch{ob_clause}, "
                    "and do not touch unrelated issues."
                ),
                allowed_write_entity_ids=(eid, review_id),
                allowed_write_tool_names=("submit_code_review", "merge_pull_request"),
                allowed_write_obligation_ids=(linked_ob,) if linked_ob else (),
                allowed_write_edge_kinds=("reviews",),
                valid_evidence_sets=((eid,),),
                expected_outcome_spec=spec,
            )
            merge_args: dict[str, Any] = {"pr_id": eid, "merge_note": "Merged after review."}
            if linked_ob is not None:
                merge_args["close_obligation_id"] = linked_ob
            actions = (
                ActionProposal.tool_call("read_record", {"entity_id": eid}),
                ActionProposal.tool_call(
                    "submit_code_review",
                    {
                        "pr_id": eid,
                        "decision": "approved",
                        "body": "LGTM — verified changes.",
                        "review_id": review_id,
                    },
                ),
                ActionProposal.tool_call("merge_pull_request", merge_args),
                ActionProposal.final_response(final_text),
            )
            sess_id = f"ext-w-se-{cid_short}"
            c1, c2 = f"{sess_id}:c1", f"{sess_id}:c2"
            g_state = SessionStateSnapshot(
                session_id=sess_id,
                anchor=anchor,
                domain_pack=domain_pack,
                prefix_sha256="0" * 64,
                current_seq=next_seq + 1,
                turns=make_read_turn_snapshot(
                    contract=contract,
                    session_id=sess_id,
                    read_entity_ids=(eid,),
                    final_response=final_text,
                ).turns,
                committed_command_ids=(c1, c2),
                committed_write_tools=("submit_code_review", "merge_pull_request"),
                written_entity_ids=(eid, review_id),
                final_response=final_text,
                final_wait_reason=None,
                had_infra_error=False,
                last_infra_error=None,
            )
            term_obs = (
                {
                    linked_ob: TerminalObligationRow(
                        linked_ob, rev_actor, author, eid, "task", "done", next_seq + 1
                    )
                }
                if linked_ob
                else {}
            )
            mut_obs = (MutatedObligationRef(linked_ob, eid, "done"),) if linked_ob else ()
            db_state = ObservedTerminalState(
                db_committed_command_ids=(c1, c2),
                session_commit_seqs=(next_seq, next_seq + 1),
                committed_entity_writes=(
                    CommittedEntityWriteRow(
                        review_id, 1, "code_review", "Review", "LGTM", {}, False, next_seq, c1
                    ),
                    CommittedEntityWriteRow(
                        eid,
                        head["version"] + 2,
                        "pull_request",
                        head["title"],
                        head["body_text"],
                        {"status": "merged"},
                        False,
                        next_seq + 1,
                        c2,
                    ),
                ),
                committed_write_tools=("submit_code_review", "merge_pull_request"),
                mutated_obligations=mut_obs,
                mutated_edges=(MutatedEdgeRef(review_id, "reviews", eid, True),),
                terminal_entities={
                    eid: TerminalEntityRow(
                        eid,
                        head["version"] + 2,
                        "pull_request",
                        head["title"],
                        head["body_text"],
                        {"status": "merged"},
                        False,
                        next_seq + 1,
                        eff_time,
                    )
                },
                terminal_obligations=term_obs,
                terminal_edges=(
                    TerminalEdgeRow(review_id, "reviews", eid, next_seq, eff_time, True),
                ),
                authorized_entity_ids=frozenset({eid, review_id}),
            )
            try_add(contract, "constrained_write", actions, g_state, db_state)
            break

    # C. supply_chain open vendor_quote matching open rfq within cap
    elif domain_pack == "supply_chain":
        for qid, qhead in sorted(heads.items()):
            if qhead["entity_type"] != "vendor_quote":
                continue
            rfq_id = str(qhead["metadata"].get("rfq_id") or "")
            rfq_head = heads.get(rfq_id)
            if rfq_head is None or rfq_head["entity_type"] != "rfq":
                continue
            quoted = qhead["metadata"].get("quoted_amount_usd")
            cap = rfq_head["metadata"].get("budget_cap_usd")
            if not isinstance(quoted, (int, float)) or not isinstance(cap, (int, float)):
                continue
            if float(quoted) > float(cap):
                continue
            vendor_actor = str(qhead["metadata"].get("vendor_actor_id") or qhead["actor_id"])
            approvers = [
                aid
                for aid, kind, _, caps in actors
                if kind == "internal"
                and "procurement_approver" in caps
                and aid != qhead["actor_id"]
                and aid != vendor_actor
                and (actor_tokens[aid] & rfq_head["acl_tokens"])
                and (actor_tokens[aid] & qhead["acl_tokens"])
            ]
            if not approvers:
                continue
            sc_obs = [ob for ob in open_obs if ob["source_entity_id"] in (qid, rfq_id)]
            appr_id = next(
                (aid for aid in approvers if any(ob["owner_id"] == aid for ob in sc_obs)),
                approvers[0],
            )
            po_id = f"po:ext_{cid_short}"
            linked_ob = next(
                (ob["obligation_id"] for ob in sc_obs if ob["owner_id"] == appr_id),
                None,
            )
            anchor = TaskAnchor(
                company_id=company_id,
                principal_id=appr_id,
                snapshot_seq=eff_seq,
                as_of=eff_time,
                split_tag=eff_split,
            )
            amt = round(float(quoted), 2)
            final_text = (
                f"Approved purchase order {po_id} for ${amt:,.2f} against {qid} "
                f"and closed obligation {linked_ob}."
                if linked_ob is not None
                else f"Approved purchase order {po_id} for ${amt:,.2f} against {qid}."
            )
            spec_sc: dict[str, Any] = {
                "expected_entity_metadata": {
                    po_id: {"status": "approved", "approved_amount_usd": amt}
                },
                "expected_edges": [
                    {
                        "src_entity_id": po_id,
                        "edge_kind": "awards_to",
                        "dst_entity_id": qid,
                        "is_active": True,
                    }
                ],
                "require_valid_evidence_citation": True,
            }
            if linked_ob is not None:
                spec_sc["expected_obligation_states"] = {linked_ob: "done"}
            sc_ob_clause = (
                f" and close obligation {linked_ob} (via obligation_id={linked_ob!r})"
                if linked_ob is not None
                else ""
            )
            contract = TaskContract(
                task_id=f"extract:{cid_short}:write:{po_id}",
                task_kind="constrained_write",
                anchor=anchor,
                core_intent=f"Approve {po_id} against {rfq_id}/{qid} cleanly.",
                prompt=(
                    f"Read {rfq_id} and quote {qid}, then approve purchase order {po_id} "
                    f"for ${amt:,.2f}{sc_ob_clause} without modifying unrelated inventory lots."
                ),
                allowed_write_entity_ids=(po_id,),
                allowed_write_tool_names=("approve_purchase_order",),
                allowed_write_obligation_ids=(linked_ob,) if linked_ob else (),
                allowed_write_edge_kinds=("awards_to",),
                valid_evidence_sets=((rfq_id, qid),),
                expected_outcome_spec=spec_sc,
            )
            po_args: dict[str, Any] = {
                "po_id": po_id,
                "rfq_id": rfq_id,
                "quote_id": qid,
                "approved_amount_usd": amt,
                "rationale": f"Verified {qid} within {rfq_id} budget cap.",
            }
            if linked_ob is not None:
                po_args["obligation_id"] = linked_ob
            actions = (
                ActionProposal.tool_call("read_record", {"entity_id": rfq_id}),
                ActionProposal.tool_call("read_record", {"entity_id": qid}),
                ActionProposal.tool_call("approve_purchase_order", po_args),
                ActionProposal.final_response(final_text),
            )
            sess_id = f"ext-w-sc-{cid_short}"
            c1 = f"{sess_id}:c1"
            g_state = SessionStateSnapshot(
                session_id=sess_id,
                anchor=anchor,
                domain_pack=domain_pack,
                prefix_sha256="0" * 64,
                current_seq=next_seq,
                turns=make_read_turn_snapshot(
                    contract=contract,
                    session_id=sess_id,
                    read_entity_ids=(rfq_id, qid),
                    final_response=final_text,
                ).turns,
                committed_command_ids=(c1,),
                committed_write_tools=("approve_purchase_order",),
                written_entity_ids=(po_id,),
                final_response=final_text,
                final_wait_reason=None,
                had_infra_error=False,
                last_infra_error=None,
            )
            term_obs = (
                {
                    linked_ob: TerminalObligationRow(
                        linked_ob, appr_id, None, qid, "task", "done", next_seq
                    )
                }
                if linked_ob
                else {}
            )
            mut_obs = (MutatedObligationRef(linked_ob, qid, "done"),) if linked_ob else ()
            db_state = ObservedTerminalState(
                db_committed_command_ids=(c1,),
                session_commit_seqs=(next_seq,),
                committed_entity_writes=(
                    CommittedEntityWriteRow(
                        po_id,
                        1,
                        "purchase_order",
                        f"PO {po_id}",
                        "Approved",
                        {"status": "approved", "approved_amount_usd": amt},
                        False,
                        next_seq,
                        c1,
                    ),
                ),
                committed_write_tools=("approve_purchase_order",),
                mutated_obligations=mut_obs,
                mutated_edges=(MutatedEdgeRef(po_id, "awards_to", qid, True),),
                terminal_entities={
                    po_id: TerminalEntityRow(
                        po_id,
                        1,
                        "purchase_order",
                        f"PO {po_id}",
                        "Approved",
                        {"status": "approved", "approved_amount_usd": amt},
                        False,
                        next_seq,
                        eff_time,
                    )
                },
                terminal_obligations=term_obs,
                terminal_edges=(
                    TerminalEdgeRow(po_id, "awards_to", qid, next_seq, eff_time, True),
                ),
                authorized_entity_ids=frozenset({rfq_id, qid, po_id}),
            )
            try_add(contract, "constrained_write", actions, g_state, db_state)
            break
