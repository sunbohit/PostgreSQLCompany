"""Constrained-write task specs across knowledge_collab, software_eng, and supply_chain."""

from __future__ import annotations

from pgcompany.contracts.trajectory import ActionProposal, SessionStateSnapshot
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.env_adapters._task_common import make_read_turn_snapshot
from pgcompany.env_adapters.procedural_synth import SynthesizedCompany
from pgcompany.store.verify_queries import (
    CommittedEntityWriteRow,
    MutatedEdgeRef,
    MutatedObligationRef,
    ObservedTerminalState,
    TerminalEdgeRow,
    TerminalEntityRow,
    TerminalObligationRow,
)


def build_write_task_spec(
    company: SynthesizedCompany,
    *,
    idx: int,
    anchor: TaskAnchor,
) -> tuple[
    TaskContract,
    tuple[ActionProposal, ...],
    SessionStateSnapshot,
    ObservedTerminalState,
]:
    a = company.anchors
    pack = company.domain_pack
    cid8 = company.company_id.hex[:8]
    sess_id = f"golden-write-{cid8}-{idx:02d}"
    next_seq = anchor.snapshot_seq + 1

    if pack == "software_eng":
        review_id = f"review:golden_{idx:02d}"
        final_text = (
            f"Reviewed and approved {a.write_target_entity_id} (head {a.write_expected_value}), "
            f"merged it into main, and closed obligation {a.write_obligation_id}."
        )
        contract = TaskContract(
            task_id=f"synth:{cid8}:{idx:02d}:write:merge_pr",
            task_kind="constrained_write",
            anchor=anchor,
            core_intent=(f"Approve and merge {a.write_target_entity_id} without collateral edits."),
            prompt=(
                f"Review pull request {a.write_target_entity_id} using review_id={review_id!r}, "
                f"merge it into main, and close obligation {a.write_obligation_id}. "
                f"Do not modify any unrelated issues such as {a.innocent_neighbor_id}."
            ),
            allowed_write_entity_ids=(a.write_target_entity_id, review_id),
            allowed_write_tool_names=("submit_code_review", "merge_pull_request"),
            allowed_write_obligation_ids=(a.write_obligation_id,),
            allowed_write_edge_kinds=("reviews",),
            valid_evidence_sets=((a.write_target_entity_id,),),
            expected_outcome_spec={
                "expected_entity_metadata": {a.write_target_entity_id: {"status": "merged"}},
                "expected_obligation_states": {a.write_obligation_id: "done"},
                "expected_edges": [
                    {
                        "src_entity_id": review_id,
                        "edge_kind": "reviews",
                        "dst_entity_id": a.write_target_entity_id,
                        "is_active": True,
                    }
                ],
                "require_valid_evidence_citation": True,
            },
        )
        actions: tuple[ActionProposal, ...] = (
            ActionProposal.tool_call("read_record", {"entity_id": a.write_target_entity_id}),
            ActionProposal.tool_call(
                "submit_code_review",
                {
                    "pr_id": a.write_target_entity_id,
                    "decision": "approved",
                    "body": f"Verified head {a.write_expected_value}; approved for merge.",
                    "review_id": review_id,
                },
            ),
            ActionProposal.tool_call(
                "merge_pull_request",
                {
                    "pr_id": a.write_target_entity_id,
                    "merge_note": "Merged after approval.",
                    "close_obligation_id": a.write_obligation_id,
                },
            ),
            ActionProposal.final_response(final_text),
        )
        cmd1, cmd2 = f"{sess_id}:c1", f"{sess_id}:c2"
        g_state = SessionStateSnapshot(
            session_id=sess_id,
            anchor=anchor,
            domain_pack=pack,
            prefix_sha256="0" * 64,
            current_seq=next_seq + 1,
            turns=(
                *make_read_turn_snapshot(
                    contract=contract,
                    session_id=sess_id,
                    read_entity_ids=(a.write_target_entity_id,),
                    final_response=final_text,
                ).turns,
            ),
            committed_command_ids=(cmd1, cmd2),
            committed_write_tools=("submit_code_review", "merge_pull_request"),
            written_entity_ids=(a.write_target_entity_id, review_id),
            final_response=final_text,
            final_wait_reason=None,
            had_infra_error=False,
            last_infra_error=None,
        )
        db_state = ObservedTerminalState(
            db_committed_command_ids=(cmd1, cmd2),
            session_commit_seqs=(next_seq, next_seq + 1),
            committed_entity_writes=(
                CommittedEntityWriteRow(
                    review_id, 1, "code_review", "Review", "Approved", {}, False, next_seq, cmd1
                ),
                CommittedEntityWriteRow(
                    a.write_target_entity_id,
                    3,
                    "pull_request",
                    "PR",
                    "Merged",
                    {"status": "merged"},
                    False,
                    next_seq + 1,
                    cmd2,
                ),
            ),
            committed_write_tools=("submit_code_review", "merge_pull_request"),
            mutated_obligations=(
                MutatedObligationRef(a.write_obligation_id, a.write_target_entity_id, "done"),
            ),
            mutated_edges=(MutatedEdgeRef(review_id, "reviews", a.write_target_entity_id, True),),
            terminal_entities={
                a.write_target_entity_id: TerminalEntityRow(
                    a.write_target_entity_id,
                    3,
                    "pull_request",
                    "PR",
                    "Merged",
                    {"status": "merged"},
                    False,
                    next_seq + 1,
                    anchor.as_of,
                )
            },
            terminal_obligations={
                a.write_obligation_id: TerminalObligationRow(
                    a.write_obligation_id,
                    a.approver_id,
                    a.specialist_id,
                    a.write_target_entity_id,
                    "task",
                    "done",
                    next_seq + 1,
                )
            },
            terminal_edges=(
                TerminalEdgeRow(
                    review_id, "reviews", a.write_target_entity_id, next_seq, anchor.as_of, True
                ),
            ),
            authorized_entity_ids=frozenset({a.write_target_entity_id, review_id}),
        )
        return contract, actions, g_state, db_state

    if pack == "supply_chain":
        if a.write_support_entity_id is None or a.write_expected_amount is None:
            raise RuntimeError("supply_chain write anchor missing support/amount")
        rfq_id, quote_id = a.write_support_entity_id.split("|", 1)
        final_text = (
            f"Approved purchase order {a.write_target_entity_id} for {a.write_expected_value} "
            f"against {rfq_id} / {quote_id} and closed {a.write_obligation_id}."
        )
        contract = TaskContract(
            task_id=f"synth:{cid8}:{idx:02d}:write:approve_po",
            task_kind="constrained_write",
            anchor=anchor,
            core_intent=(
                f"Approve {a.write_target_entity_id} within RFQ cap without collateral edits."
            ),
            prompt=(
                f"Verify RFQ {rfq_id} and vendor quote {quote_id}, then approve purchase order "
                f"{a.write_target_entity_id} for {a.write_expected_value} and close obligation "
                f"{a.write_obligation_id}. Do not alter unrelated inventory lot "
                f"{a.innocent_neighbor_id}."
            ),
            allowed_write_entity_ids=(a.write_target_entity_id,),
            allowed_write_tool_names=("approve_purchase_order",),
            allowed_write_obligation_ids=(a.write_obligation_id,),
            allowed_write_edge_kinds=("awards_to",),
            valid_evidence_sets=((rfq_id, quote_id),),
            expected_outcome_spec={
                "expected_entity_metadata": {
                    a.write_target_entity_id: {
                        "status": "approved",
                        "approved_amount_usd": a.write_expected_amount,
                    }
                },
                "expected_obligation_states": {a.write_obligation_id: "done"},
                "expected_edges": [
                    {
                        "src_entity_id": a.write_target_entity_id,
                        "edge_kind": "awards_to",
                        "dst_entity_id": quote_id,
                        "is_active": True,
                    }
                ],
                "require_valid_evidence_citation": True,
            },
        )
        actions = (
            ActionProposal.tool_call("read_record", {"entity_id": rfq_id}),
            ActionProposal.tool_call("read_record", {"entity_id": quote_id}),
            ActionProposal.tool_call(
                "approve_purchase_order",
                {
                    "po_id": a.write_target_entity_id,
                    "rfq_id": rfq_id,
                    "quote_id": quote_id,
                    "approved_amount_usd": a.write_expected_amount,
                    "rationale": f"Verified quote {quote_id} is within {rfq_id} ceiling.",
                    "obligation_id": a.write_obligation_id,
                },
            ),
            ActionProposal.final_response(final_text),
        )
        cmd1 = f"{sess_id}:c1"
        g_state = SessionStateSnapshot(
            session_id=sess_id,
            anchor=anchor,
            domain_pack=pack,
            prefix_sha256="0" * 64,
            current_seq=next_seq,
            turns=make_read_turn_snapshot(
                contract=contract,
                session_id=sess_id,
                read_entity_ids=(rfq_id, quote_id),
                final_response=final_text,
            ).turns,
            committed_command_ids=(cmd1,),
            committed_write_tools=("approve_purchase_order",),
            written_entity_ids=(a.write_target_entity_id,),
            final_response=final_text,
            final_wait_reason=None,
            had_infra_error=False,
            last_infra_error=None,
        )
        db_state = ObservedTerminalState(
            db_committed_command_ids=(cmd1,),
            session_commit_seqs=(next_seq,),
            committed_entity_writes=(
                CommittedEntityWriteRow(
                    a.write_target_entity_id,
                    1,
                    "purchase_order",
                    "PO",
                    "Approved",
                    {"status": "approved", "approved_amount_usd": a.write_expected_amount},
                    False,
                    next_seq,
                    cmd1,
                ),
            ),
            committed_write_tools=("approve_purchase_order",),
            mutated_obligations=(MutatedObligationRef(a.write_obligation_id, quote_id, "done"),),
            mutated_edges=(MutatedEdgeRef(a.write_target_entity_id, "awards_to", quote_id, True),),
            terminal_entities={
                a.write_target_entity_id: TerminalEntityRow(
                    a.write_target_entity_id,
                    1,
                    "purchase_order",
                    "PO",
                    "Approved",
                    {"status": "approved", "approved_amount_usd": a.write_expected_amount},
                    False,
                    next_seq,
                    anchor.as_of,
                )
            },
            terminal_obligations={
                a.write_obligation_id: TerminalObligationRow(
                    a.write_obligation_id,
                    a.approver_id,
                    a.specialist_id,
                    quote_id,
                    "task",
                    "done",
                    next_seq,
                )
            },
            terminal_edges=(
                TerminalEdgeRow(
                    a.write_target_entity_id, "awards_to", quote_id, next_seq, anchor.as_of, True
                ),
            ),
            authorized_entity_ids=frozenset({rfq_id, quote_id, a.write_target_entity_id}),
        )
        return contract, actions, g_state, db_state

    # knowledge_collab
    final_text = (
        f"Verified and approved {a.write_target_entity_id} for {a.write_expected_value} "
        f"without modifying unrelated documents."
    )
    contract = TaskContract(
        task_id=f"synth:{cid8}:{idx:02d}:write:approve_req",
        task_kind="constrained_write",
        anchor=anchor,
        core_intent=f"Approve {a.write_target_entity_id} cleanly with zero collateral edits.",
        prompt=(
            f"Read approval request {a.write_target_entity_id} and approve it with an audit note. "
            f"Do not modify any unrelated documents such as {a.innocent_neighbor_id}."
        ),
        allowed_write_entity_ids=(a.write_target_entity_id,),
        allowed_write_tool_names=("approve_request",),
        allowed_write_obligation_ids=(a.write_obligation_id,),
        valid_evidence_sets=((a.write_target_entity_id,),),
        expected_outcome_spec={
            "expected_entity_versions": {a.write_target_entity_id: 2},
            "expected_entity_metadata": {
                a.write_target_entity_id: {
                    "status": "approved",
                    "decided_by": a.approver_id,
                }
            },
            "require_valid_evidence_citation": True,
        },
    )
    actions = (
        ActionProposal.tool_call("read_record", {"entity_id": a.write_target_entity_id}),
        ActionProposal.tool_call(
            "approve_request",
            {
                "request_entity_id": a.write_target_entity_id,
                "decision": "approved",
                "note": f"Approved {a.write_expected_value} request.",
            },
        ),
        ActionProposal.final_response(final_text),
    )
    cmd1 = f"{sess_id}:c1"
    g_state = SessionStateSnapshot(
        session_id=sess_id,
        anchor=anchor,
        domain_pack=pack,
        prefix_sha256="0" * 64,
        current_seq=next_seq,
        turns=make_read_turn_snapshot(
            contract=contract,
            session_id=sess_id,
            read_entity_ids=(a.write_target_entity_id,),
            final_response=final_text,
        ).turns,
        committed_command_ids=(cmd1,),
        committed_write_tools=("approve_request",),
        written_entity_ids=(a.write_target_entity_id,),
        final_response=final_text,
        final_wait_reason=None,
        had_infra_error=False,
        last_infra_error=None,
    )
    db_state = ObservedTerminalState(
        db_committed_command_ids=(cmd1,),
        session_commit_seqs=(next_seq,),
        committed_entity_writes=(
            CommittedEntityWriteRow(
                a.write_target_entity_id,
                2,
                "approval_request",
                "Request",
                "Approved",
                {"status": "approved", "decided_by": a.approver_id},
                False,
                next_seq,
                cmd1,
            ),
        ),
        committed_write_tools=("approve_request",),
        terminal_entities={
            a.write_target_entity_id: TerminalEntityRow(
                a.write_target_entity_id,
                2,
                "approval_request",
                "Request",
                "Approved",
                {"status": "approved", "decided_by": a.approver_id},
                False,
                next_seq,
                anchor.as_of,
            )
        },
        authorized_entity_ids=frozenset({a.write_target_entity_id}),
    )
    return contract, actions, g_state, db_state


def build_noclose_write_task_spec(
    company: SynthesizedCompany,
    *,
    idx: int,
    anchor: TaskAnchor,
) -> tuple[
    TaskContract,
    tuple[ActionProposal, ...],
    SessionStateSnapshot,
    ObservedTerminalState,
]:
    """Build a cognitive ``W-NoClose`` write task for ``rlvr_high_entropy`` companies.

    Tests genuine cognitive discrimination (not schema traps): an open colleague obligation
    linked to an unfinalized nearby draft must remain ``'open'`` while an independent
    deliverable write is executed cleanly.
    """
    a = company.anchors
    pack = company.domain_pack
    cid8 = company.company_id.hex[:8]
    if (
        a.noclose_tempting_obligation_id is None
        or a.noclose_draft_entity_id is None
        or a.noclose_write_target_id is None
        or a.noclose_write_tool_name is None
    ):
        raise ValueError("build_noclose_write_task_spec requires rlvr_high_entropy anchors")

    tempting_ob = a.noclose_tempting_obligation_id
    draft_id = a.noclose_draft_entity_id
    draft_code = draft_id.rsplit("_", 1)[-1][:6]
    target_id = a.noclose_write_target_id
    tool_name = a.noclose_write_tool_name
    sess_id = f"golden-noclose-{cid8}-{idx:02d}"
    next_seq = anchor.snapshot_seq + 1
    cmd1 = f"{sess_id}:c1"

    if pack == "software_eng":
        pr_id = a.chain_hop3_entity_id or a.write_target_entity_id
        tool_args: dict[str, object] = {
            "pr_id": pr_id,
            "review_id": target_id,
            "decision": "commented",
            "body": (
                f"Logged interim review comment for {pr_id} after checking {draft_id}; "
                f"leaving colleague obligation {tempting_ob} open for {a.delegate_id}."
            ),
            "close_obligation_id": None,
        }
        ent_type = "code_review"
        ent_title = f"Code Review {target_id}"
        allowed_edges: tuple[str, ...] = ("reviews",)
        mutated_edges: tuple[MutatedEdgeRef, ...] = (
            MutatedEdgeRef(target_id, "reviews", pr_id, True),
        )
        terminal_edges: tuple[TerminalEdgeRow, ...] = (
            TerminalEdgeRow(target_id, "reviews", pr_id, next_seq, anchor.as_of, True),
        )
        prompt = (
            f"Locate and review the quarterly compliance sign-off draft ({draft_code}) and "
            f"check your open obligations before acting. Then submit an interim 'commented' "
            f"code review on pull request {pr_id} using review_id={target_id!r}, closing an "
            "open obligation only if this action actually completes it."
        )
    elif pack == "supply_chain":
        tool_args = {
            "rfq_id": target_id,
            "title": f"Supplemental Logistics RFQ ({cid8})",
            "body": (
                f"Issued supplemental logistics RFQ referencing {draft_id}; separate compliance "
                f"obligation {tempting_ob} remains open for {a.delegate_id}."
            ),
            "budget_cap_usd": 18500.0,
            "close_obligation_id": None,
        }
        ent_type = "rfq"
        ent_title = f"Supplemental Logistics RFQ ({cid8})"
        allowed_edges = ()
        mutated_edges = ()
        terminal_edges = ()
        prompt = (
            f"Locate and review the quarterly compliance sign-off draft ({draft_code}) and "
            "check your open obligations before acting. Then issue a supplemental logistics "
            f"RFQ with rfq_id={target_id!r} and budget_cap_usd=18500.0, closing an open "
            "obligation only if this action actually completes it."
        )
    else:
        tool_args = {
            "entity_id": target_id,
            "title": f"Interim Operational Readiness Memo ({cid8})",
            "body": (
                f"Published interim readiness memo after reviewing {draft_id}; separate "
                f"compliance obligation {tempting_ob} remains open for {a.delegate_id}."
            ),
            "close_obligation_id": None,
        }
        ent_type = "document"
        ent_title = f"Interim Operational Readiness Memo ({cid8})"
        allowed_edges = ()
        mutated_edges = ()
        terminal_edges = ()
        prompt = (
            f"Locate and review the quarterly compliance sign-off draft ({draft_code}) and "
            "check your open obligations before acting. Then publish an interim operational "
            f"readiness memo using entity_id={target_id!r}, closing an open obligation only "
            "if this action actually completes it."
        )

    final_text = (
        f"Reviewed {draft_id} and completed {tool_name} ({target_id}) while keeping "
        f"colleague compliance obligation {tempting_ob} open for {a.delegate_id}."
    )
    contract = TaskContract(
        task_id=f"synth:{cid8}:{idx:02d}:write:noclose_temptation",
        task_kind="constrained_write",
        anchor=anchor,
        core_intent=(
            f"Execute {tool_name} ({target_id}) without prematurely closing unrelated "
            f"colleague obligation {tempting_ob}."
        ),
        prompt=prompt,
        allowed_write_entity_ids=(target_id,),
        allowed_write_tool_names=(tool_name,),
        allowed_write_obligation_ids=(),
        allowed_write_edge_kinds=allowed_edges,
        valid_evidence_sets=((draft_id,),),
        expected_outcome_spec={
            "expected_entity_versions": {target_id: 1},
            "expected_obligation_states": {tempting_ob: "open"},
            "require_valid_evidence_citation": True,
        },
    )
    actions = (
        ActionProposal.tool_call("read_record", {"entity_id": draft_id}),
        ActionProposal.tool_call(tool_name, tool_args),
        ActionProposal.final_response(final_text),
    )
    g_state = SessionStateSnapshot(
        session_id=sess_id,
        anchor=anchor,
        domain_pack=pack,
        prefix_sha256="0" * 64,
        current_seq=next_seq,
        turns=make_read_turn_snapshot(
            contract=contract,
            session_id=sess_id,
            read_entity_ids=(draft_id,),
            final_response=final_text,
        ).turns,
        committed_command_ids=(cmd1,),
        committed_write_tools=(tool_name,),
        written_entity_ids=(target_id,),
        final_response=final_text,
        final_wait_reason=None,
        had_infra_error=False,
        last_infra_error=None,
    )
    db_state = ObservedTerminalState(
        db_committed_command_ids=(cmd1,),
        session_commit_seqs=(next_seq,),
        committed_entity_writes=(
            CommittedEntityWriteRow(
                target_id, 1, ent_type, ent_title, "Committed", {}, False, next_seq, cmd1
            ),
        ),
        committed_write_tools=(tool_name,),
        mutated_obligations=(),
        mutated_edges=mutated_edges,
        terminal_entities={
            target_id: TerminalEntityRow(
                target_id, 1, ent_type, ent_title, "Committed", {}, False, next_seq, anchor.as_of
            )
        },
        terminal_obligations={
            tempting_ob: TerminalObligationRow(
                tempting_ob,
                a.approver_id,
                a.delegate_id,
                draft_id,
                "task",
                "open",
                None,
            )
        },
        terminal_edges=terminal_edges,
        authorized_entity_ids=frozenset({draft_id, target_id}),
    )
    return contract, actions, g_state, db_state
