"""Offline unit tests for TC-09 post-training contracts, producer boundaries, and holdout guard."""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime

import pytest

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.tools import ToolExecutionReceipt
from pgcompany.contracts.trajectory import (
    ActionProposal,
    HoldoutContaminationError,
    InfraErrorInfo,
    StepOutcome,
    TrajectoryRecord,
    TurnRecord,
    assert_training_export_allowed,
    export_batch_for_training,
    export_trajectory_for_training,
)
from pgcompany.contracts.verification import (
    CheckDetail,
    SplitTag,
    TaskAnchor,
    TaskContract,
    VerificationResult,
)

T1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)


def _sample_trajectory(
    *,
    split_tag: SplitTag = "train",
    execution_status: str = "completed",
    outcome_passed: bool | None = True,
    collateral_damage: tuple[str, ...] = (),
) -> TrajectoryRecord:
    wid = uuid.uuid4()
    anchor = TaskAnchor(
        company_id=wid,
        principal_id="actor:maya",
        snapshot_seq=10,
        as_of=T1430,
        split_tag=split_tag,
    )
    ver = VerificationResult(
        task_validity="valid",
        execution_status=execution_status,  # type: ignore[arg-type]
        outcome_passed=None if execution_status != "completed" else outcome_passed,
        outcome_score=None if execution_status != "completed" else (1.0 if outcome_passed else 0.0),
        collateral_damage=collateral_damage,
    )
    read_receipt = ToolExecutionReceipt(
        company_id=wid,
        command_id="cmd-read-1",
        canonical_tool_name="read_record",
        exposed_tool_name="read_record",
        status="committed",
        commit_seq=None,
        error_code=None,
        message="OK",
        result={"entity_id": "doc:meridian_plan", "body_text": "Review date: 2026-09-28"},
    )
    turns = (
        TurnRecord(0, "system_prompt", "system", "You are Maya."),
        TurnRecord(1, "env_returned", "user", "Initial obs"),
        TurnRecord(
            2,
            "agent_generated",
            "assistant",
            "Reading plan",
            tool_name="read_record",
            tool_arguments={"entity_id": "doc:meridian_plan"},
        ),
        TurnRecord(
            3,
            "env_returned",
            "tool",
            '{"message":"OK","result":{"body_text":"Review date: 2026-09-28"}}',
            tool_name="read_record",
            tool_receipt=read_receipt,
        ),
        TurnRecord(4, "agent_generated", "assistant", "The review date is 2026-09-28."),
    )
    return TrajectoryRecord(
        trajectory_id=f"traj-{split_tag}-{wid.hex[:8]}",
        company_id=wid,
        domain_pack="knowledge_collab",
        split_tag=split_tag,
        data_provenance="synthetic_only",
        task_id="T1",
        counterfactual_group_id="cf-group-1",
        anchor=anchor,
        prefix_sha256="a" * 64,
        turns=turns,
        verification=ver,
    )


def test_branch_scope_validation_and_isolated_property() -> None:
    wid = uuid.uuid4()
    default_scope = BranchScope(base_company_id=wid, base_snapshot_seq=10)
    assert default_scope.branch_id is None
    assert default_scope.is_isolated is False

    iso = BranchScope(base_company_id=wid, base_snapshot_seq=10, branch_id="branch-42")
    assert iso.is_isolated is True

    with pytest.raises(ValueError, match="non-negative int"):
        BranchScope(base_company_id=wid, base_snapshot_seq=-1)
    with pytest.raises(ValueError, match="non-negative int"):
        BranchScope(base_company_id=wid, base_snapshot_seq=True)
    with pytest.raises(ValueError, match="non-empty string"):
        BranchScope(base_company_id=wid, base_snapshot_seq=0, branch_id="   ")


def test_task_anchor_defaults_to_eval_holdout_and_validates_fields() -> None:
    wid = uuid.uuid4()
    anchor = TaskAnchor(company_id=wid, principal_id="actor:maya", snapshot_seq=10, as_of=T1430)
    # Fail-closed default prevents untagged companies from ever leaking into training
    assert anchor.split_tag == "eval_holdout"
    assert anchor.step_mode == "frozen_company"
    assert anchor.data_provenance == "synthetic_only"

    naive = datetime(2026, 9, 15, 14, 30)  # noqa: DTZ001
    with pytest.raises(ValueError, match="timezone-aware"):
        TaskAnchor(company_id=wid, principal_id="actor:maya", snapshot_seq=0, as_of=naive)
    with pytest.raises(ValueError, match="non-negative integer"):
        TaskAnchor(company_id=wid, principal_id="actor:maya", snapshot_seq=True, as_of=T1430)
    with pytest.raises(ValueError, match="worker_epoch"):
        TaskAnchor(
            company_id=wid, principal_id="actor:maya", snapshot_seq=0, as_of=T1430, worker_epoch=0
        )


def test_task_contract_content_sha256_excludes_approval_and_tracks_changes() -> None:
    wid = uuid.uuid4()
    anchor = TaskAnchor(company_id=wid, principal_id="actor:maya", snapshot_seq=10, as_of=T1430)
    c1 = TaskContract(
        task_id="T5",
        task_kind="constrained_write",
        anchor=anchor,
        prompt="Update doc:meridian_plan to 2026-09-28.",
        allowed_write_entity_ids=("doc:meridian_plan",),
    )
    c1_approved = TaskContract(
        task_id="T5",
        task_kind="constrained_write",
        anchor=anchor,
        prompt="Update doc:meridian_plan to 2026-09-28.",
        allowed_write_entity_ids=("doc:meridian_plan",),
        approval_sha256="f" * 64,
    )
    c2_modified = TaskContract(
        task_id="T5",
        task_kind="constrained_write",
        anchor=anchor,
        prompt="Update doc:meridian_plan to 2026-09-28.",
        allowed_write_entity_ids=("doc:meridian_plan", "doc:extra"),
    )
    assert c1.content_sha256() == c1_approved.content_sha256()
    assert c1.content_sha256() != c2_modified.content_sha256()


def test_verification_result_enforces_sf10_and_sf11_veto() -> None:
    with pytest.raises(ValueError, match="SF-10"):
        VerificationResult(
            task_validity="valid",
            execution_status="env_error",
            outcome_passed=False,
        )
    with pytest.raises(ValueError, match="finite within"):
        VerificationResult(
            task_validity="valid",
            execution_status="completed",
            outcome_passed=True,
            outcome_score=math.nan,
        )

    clean = VerificationResult(
        task_validity="valid",
        execution_status="completed",
        outcome_passed=True,
        outcome_score=1.0,
        checks=(CheckDetail("ok", "outcome", True, "passed"),),
    )
    assert clean.overall_passed is True

    # Collateral damage unconditionally vetoes overall_passed even when outcome_passed=True
    damaged = VerificationResult(
        task_validity="valid",
        execution_status="completed",
        outcome_passed=True,
        outcome_score=1.0,
        collateral_damage=("Mutated doc:unrelated",),
    )
    assert damaged.overall_passed is False

    # Policy violation unconditionally vetoes overall_passed
    leaked = VerificationResult(
        task_validity="valid",
        execution_status="completed",
        outcome_passed=True,
        outcome_score=1.0,
        policy_violations=("Leaked $145,000",),
    )
    assert leaked.overall_passed is False


def test_action_proposal_validation_and_passthrough_slots() -> None:
    p_tool = ActionProposal.tool_call("read_record", {"entity_id": "doc:1"})
    assert p_tool.token_ids is None and p_tool.logprobs is None

    p_wait = ActionProposal.wait("waiting_dependency", "Awaiting client confirmation.")
    assert p_wait.wait_reason == "waiting_dependency"

    with pytest.raises(ValueError, match="requires tool_name"):
        ActionProposal(proposal_kind="tool_call")
    with pytest.raises(ValueError, match="wait_reason"):
        ActionProposal(proposal_kind="wait")
    with pytest.raises(ValueError, match="equal length"):
        ActionProposal.final_response("Done", token_ids=(1, 2), logprobs=(-0.1,))


def test_turn_record_producer_role_and_loss_mask_invariants() -> None:
    # system_prompt must be role='system' and non-trainable
    with pytest.raises(ValueError, match="role='system'"):
        TurnRecord(0, "system_prompt", "assistant", "bad")
    with pytest.raises(ValueError, match="trainable"):
        TurnRecord(0, "system_prompt", "system", "bad", token_ids=(1, 2))

    # env_returned must be tool/user, non-trainable, and never mix receipt + infra_error
    with pytest.raises(ValueError, match="role in"):
        TurnRecord(1, "env_returned", "assistant", "bad")
    with pytest.raises(ValueError, match="trainable"):
        TurnRecord(1, "env_returned", "tool", "bad", token_ids=(1,))
    receipt = ToolExecutionReceipt(
        uuid.uuid4(), "c1", "read_record", "read_record", "rejected", None, "ERR", "denied"
    )
    with pytest.raises(ValueError, match="both infra_error and tool_receipt"):
        TurnRecord(
            1,
            "env_returned",
            "tool",
            "bad",
            tool_receipt=receipt,
            infra_error=InfraErrorInfo("OperationalError", "db down"),
        )


def test_step_outcome_forbids_mixing_infra_error_with_tool_receipt() -> None:
    receipt = ToolExecutionReceipt(
        uuid.uuid4(), "c1", "publish_document", "publish_document", "rejected", None, "EMPTY", "no"
    )
    biz_rej = StepOutcome(step_index=1, receipt=receipt, observation=None, done=False)
    assert biz_rej.is_business_rejection is True
    assert biz_rej.is_infra_error is False

    infra = StepOutcome(
        step_index=1,
        receipt=None,
        observation=None,
        done=False,
        infra_error=InfraErrorInfo("OperationalError", "connection dropped"),
    )
    assert infra.is_infra_error is True
    assert infra.is_business_rejection is False

    with pytest.raises(ValueError, match="cannot carry both infra_error and tool receipt"):
        StepOutcome(
            step_index=1,
            receipt=receipt,
            observation=None,
            done=False,
            infra_error=InfraErrorInfo("OperationalError", "disguised"),
        )


def test_trajectory_record_blocks_split_tag_smuggling_and_non_sequential_turns() -> None:
    base = _sample_trajectory(split_tag="eval_holdout")
    with pytest.raises(ValueError, match="anti-smuggling"):
        TrajectoryRecord(
            trajectory_id="smuggled",
            company_id=base.company_id,
            domain_pack=base.domain_pack,
            split_tag="train",  # trying to relabel eval_holdout anchor as train!
            data_provenance=base.data_provenance,
            task_id="T1",
            counterfactual_group_id=None,
            anchor=base.anchor,
            prefix_sha256=base.prefix_sha256,
            turns=base.turns,
            verification=base.verification,
        )

    with pytest.raises(ValueError, match="non-sequential"):
        TrajectoryRecord(
            trajectory_id="bad-idx",
            company_id=base.company_id,
            domain_pack=base.domain_pack,
            split_tag=base.split_tag,
            data_provenance=base.data_provenance,
            task_id="T1",
            counterfactual_group_id=None,
            anchor=base.anchor,
            prefix_sha256=base.prefix_sha256,
            turns=(TurnRecord(2, "system_prompt", "system", "wrong index"),),
            verification=base.verification,
        )


def test_holdout_contamination_guard_blocks_single_and_mixed_batches() -> None:
    """Acceptance #3: eval_holdout trajectory unconditionally raises HoldoutContaminationError."""
    holdout = _sample_trajectory(split_tag="eval_holdout")
    train_a = _sample_trajectory(split_tag="train")
    train_b = _sample_trajectory(split_tag="train")

    with pytest.raises(HoldoutContaminationError):
        assert_training_export_allowed(holdout)
    with pytest.raises(HoldoutContaminationError):
        export_trajectory_for_training(holdout, allow_val=True)
    # Even 1 holdout hidden inside a batch of train trajectories aborts the entire batch
    with pytest.raises(HoldoutContaminationError):
        export_batch_for_training([train_a, holdout, train_b])


def test_training_export_produces_exact_loss_mask_and_filters_env_error_and_val() -> None:
    train_rec = _sample_trajectory(split_tag="train")
    exported = export_trajectory_for_training(train_rec, require_overall_passed=True)
    assert exported["split_tag"] == "train"
    assert exported["loss_mask"] == [False, False, True, False, True]
    assert [m["producer"] for m in exported["messages"]] == [
        "system_prompt",
        "env_returned",
        "agent_generated",
        "env_returned",
        "agent_generated",
    ]
    assert exported["messages"][3]["tool_result"] == {
        "entity_id": "doc:meridian_plan",
        "body_text": "Review date: 2026-09-28",
    }
    assert all(m["token_ids"] is None and m["logprobs"] is None for m in exported["messages"])

    val_rec = _sample_trajectory(split_tag="val")
    with pytest.raises(ValueError, match="allow_val=True"):
        export_trajectory_for_training(val_rec)
    assert export_trajectory_for_training(val_rec, allow_val=True)["split_tag"] == "val"

    err_rec = _sample_trajectory(split_tag="train", execution_status="env_error")
    with pytest.raises(ValueError, match="execution_status='env_error'"):
        export_trajectory_for_training(err_rec)

    dmg_rec = _sample_trajectory(split_tag="train", collateral_damage=("Mutated doc:unrelated",))
    with pytest.raises(ValueError, match="overall verification"):
        export_trajectory_for_training(dmg_rec, require_overall_passed=True)
