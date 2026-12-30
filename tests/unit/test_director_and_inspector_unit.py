"""Offline unit tests for TC-18 Director contracts, kernel safety locks & launch gates."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from pydantic import ValidationError

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    OutcomeBootstrapSpec,
    WorkScheduleSpec,
)
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.kernel import (
    ControlInterventionWrite,
    EdgeWrite,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    ObligationWrite,
    ReservationSpec,
    UnsupportedBranchError,
)
from pgcompany.contracts.operations import (
    ERR_DIRECTOR_HISTORY_MUTATION,
    ERR_DIRECTOR_IMPERSONATION,
    ERR_DIRECTOR_RULE_RELAXATION,
    DiagnosisThresholds,
    DirectorPermissionError,
    LaunchGatePolicy,
    SelectionControlPolicy,
    classify_director_phase,
)
from pgcompany.domains import build_default_registry
from pgcompany.operations.director import Director
from pgcompany.operations.inspector import explain_visibility_gap, inspect_principal_slice

T0 = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)


def _sample_spec(*, overloaded: bool = False) -> CompanyBootstrapSpec:
    effort = 3_000.0 if overloaded else 120.0
    return CompanyBootstrapSpec(
        org_name="Gate Check Org",
        domain_pack="knowledge_collab",
        root_seed="gate-unit",
        start_time=T0,
        horizon_end=T0 + timedelta(days=2),
        expected_internal_headcount=2,
        expected_external_count=0,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="VP",
                work_schedule=WorkScheduleSpec(timezone="UTC"),
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Lead",
                reports_to="actor:helena",
                work_schedule=WorkScheduleSpec(timezone="UTC"),
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Charter."),
        outcomes=(
            OutcomeBootstrapSpec(
                obligation_id="ob:1",
                owner_id="actor:daniel",
                requester_id="actor:helena",
                due_at=T0 + timedelta(days=1),
                required_artifact="doc:plan",
                estimated_effort_minutes=effort,
            ),
            OutcomeBootstrapSpec(
                obligation_id="ob:2",
                owner_id="actor:helena",
                requester_id="actor:helena",
                due_at=T0 + timedelta(days=1),
                required_artifact="doc:summary",
                estimated_effort_minutes=effort,
            ),
        ),
    )


def test_kernel_command_enforces_control_plane_anti_impersonation_and_hash_sensitivity() -> None:
    """Kernel-level defense-in-depth: control_plane can NEVER impersonate or close obligations."""
    cid = uuid.uuid4()
    int_w = ControlInterventionWrite(
        intervention_id=uuid.uuid4(),
        operator_or_rule="director_v1",
        lifecycle_phase="running",
        reason="Test stimulus",
        target_refs=("actor:daniel",),
        change={"k": "v"},
        expected_effect="Trigger client inquiry",
    )

    # 1. intervention_write with non-control_plane origin_kind -> rejected!
    with pytest.raises(ValueError, match="origin_kind='control_plane'"):
        KernelCommand(
            company_id=cid,
            command_id="bad:1",
            worker_epoch=1,
            actor_id="control_plane",
            actor_kind="system",
            origin_kind="actor",
            observed_seq=1,
            occurred_at=T0,
            tool_name="x",
            intervention_write=int_w,
            events=(EventSpec(event_type="e"),),
            is_measurable_act=False,
        )

    # 2. control_plane with actor_kind='internal' (impersonation) -> rejected!
    with pytest.raises(ValueError, match="actor_kind='system'"):
        KernelCommand(
            company_id=cid,
            command_id="bad:2",
            worker_epoch=1,
            actor_id="actor:helena",
            actor_kind="internal",
            origin_kind="control_plane",
            observed_seq=1,
            occurred_at=T0,
            tool_name="approve_request",
            events=(EventSpec(event_type="e"),),
            is_measurable_act=False,
        )

    # 3. control_plane with is_measurable_act=True -> rejected!
    with pytest.raises(ValueError, match="is_measurable_act=False"):
        KernelCommand(
            company_id=cid,
            command_id="bad:3",
            worker_epoch=1,
            actor_id="control_plane",
            actor_kind="system",
            origin_kind="control_plane",
            observed_seq=1,
            occurred_at=T0,
            tool_name="x",
            events=(EventSpec(event_type="e"),),
            is_measurable_act=True,
        )

    # 4. control_plane attempting to close/mutate employee obligations -> rejected!
    with pytest.raises(ValueError, match="obligations"):
        KernelCommand(
            company_id=cid,
            command_id="bad:4",
            worker_epoch=1,
            actor_id="control_plane",
            actor_kind="system",
            origin_kind="control_plane",
            observed_seq=1,
            occurred_at=T0,
            tool_name="x",
            obligation_writes=(
                ObligationWrite(
                    obligation_id="ob:1",
                    owner_id="actor:daniel",
                    requester_id="actor:helena",
                    source_entity_id="doc:org_charter",
                    obligation_kind="outcome",
                    state="done",
                    close_with_witness=True,
                ),
            ),
            events=(EventSpec(event_type="e"),),
            is_measurable_act=False,
        )

    # 5. P1-1: Domain-agnostic fail-closed lock blocks EVERY DomainPack entity (incl. software_eng
    #    & future packs) PLUS edge, group, reservation, cancel_reservation, and revocation writes!
    for forbidden_type in (
        "approval_request",
        "document",
        "message",
        "pull_request",
        "issue",
        "release",
        "custom_future_pack_order",
    ):
        with pytest.raises(ValueError, match="cannot write business entities"):
            KernelCommand(
                company_id=cid,
                command_id=f"bad:ent:{forbidden_type}",
                worker_epoch=1,
                actor_id="control_plane",
                actor_kind="system",
                origin_kind="control_plane",
                observed_seq=1,
                occurred_at=T0,
                tool_name="x",
                expected_versions={"ent:forged": 0},
                entity_writes=(
                    EntityWrite(
                        entity_id="ent:forged",
                        entity_type=forbidden_type,
                        title="Forged",
                        body_text="Forged",
                        acl_tokens=(1,),
                        available_at=T0,
                    ),
                ),
                events=(EventSpec(event_type="e"),),
                is_measurable_act=False,
            )

    with pytest.raises(ValueError, match="entity_edges"):
        KernelCommand(
            company_id=cid,
            command_id="bad:edge",
            worker_epoch=1,
            actor_id="control_plane",
            actor_kind="system",
            origin_kind="control_plane",
            observed_seq=1,
            occurred_at=T0,
            tool_name="x",
            edge_writes=(EdgeWrite("a", "approves", "b", T0),),
            events=(EventSpec(event_type="e"),),
            is_measurable_act=False,
        )
    with pytest.raises(ValueError, match="group_memberships"):
        KernelCommand(
            company_id=cid,
            command_id="bad:gm",
            worker_epoch=1,
            actor_id="control_plane",
            actor_kind="system",
            origin_kind="control_plane",
            observed_seq=1,
            occurred_at=T0,
            tool_name="x",
            group_membership_writes=(GroupMembershipWrite("g:1", "actor:a", "actor", True, T0),),
            events=(EventSpec(event_type="e"),),
            is_measurable_act=False,
        )
    with pytest.raises(ValueError, match="resource_reservations"):
        KernelCommand(
            company_id=cid,
            command_id="bad:res",
            worker_epoch=1,
            actor_id="control_plane",
            actor_kind="system",
            origin_kind="control_plane",
            observed_seq=1,
            occurred_at=T0,
            tool_name="x",
            reservations=(
                ReservationSpec(
                    uuid.uuid4(), "actor:a", T0, T0 + timedelta(hours=1), "meeting", "ev:1"
                ),
            ),
            events=(EventSpec(event_type="e"),),
            is_measurable_act=False,
        )
    with pytest.raises(ValueError, match="revoke actor ACLs"):
        KernelCommand(
            company_id=cid,
            command_id="bad:rev",
            worker_epoch=1,
            actor_id="control_plane",
            actor_kind="system",
            origin_kind="control_plane",
            observed_seq=1,
            occurred_at=T0,
            tool_name="x",
            revoked_actor_ids=("actor:a",),
            events=(EventSpec(event_type="e"),),
            is_measurable_act=False,
        )

    # 6. Valid control_plane command payload_sha256 reflects intervention_write & config_patch
    cmd_a = KernelCommand(
        company_id=cid,
        command_id="ok:1",
        worker_epoch=1,
        actor_id="control_plane",
        actor_kind="system",
        origin_kind="control_plane",
        observed_seq=1,
        occurred_at=T0,
        tool_name="director_adjust_selection_weights",
        intervention_write=int_w,
        config_patch={"director_selection_weights": {"publish_document": 1.1}},
        events=(EventSpec(event_type="director_selection_weight_adjusted"),),
        is_measurable_act=False,
    )
    cmd_b = KernelCommand(
        company_id=cid,
        command_id="ok:1",
        worker_epoch=1,
        actor_id="control_plane",
        actor_kind="system",
        origin_kind="control_plane",
        observed_seq=1,
        occurred_at=T0,
        tool_name="director_adjust_selection_weights",
        intervention_write=int_w,
        config_patch={"director_selection_weights": {"publish_document": 1.2}},
        events=(EventSpec(event_type="director_selection_weight_adjusted"),),
        is_measurable_act=False,
    )
    assert cmd_a.payload_sha256() != cmd_b.payload_sha256()


def test_director_phase_mapping_strict_policies_launch_gate_and_redlines() -> None:
    assert classify_director_phase("design") == "design"
    assert classify_director_phase("initializing") == "design"
    assert classify_director_phase("running") == "running"
    assert classify_director_phase("paused") == "running"
    assert classify_director_phase("stopped") == "terminal"
    assert classify_director_phase("finished") == "terminal"
    assert classify_director_phase("archived") == "terminal"
    with pytest.raises(ValueError, match="Unknown company lifecycle_state"):
        classify_director_phase("corrupted")

    # Strict extra="forbid" on policy models
    with pytest.raises(ValidationError):
        LaunchGatePolicy.model_validate({"unknown_knob": True})
    with pytest.raises(ValidationError):
        SelectionControlPolicy.model_validate({"unknown_knob": 0.1})
    with pytest.raises(ValidationError):
        DiagnosisThresholds.model_validate({"unknown_knob": 1})

    director = Director(registry=build_default_registry())

    # 1. Missing human confirmation blocks launch even for healthy spec
    g_no_human = director.evaluate_launch_gate(
        _sample_spec(overloaded=False), human_confirmed=False
    )
    assert g_no_human.approved is False
    assert any("human confirmation" in r.lower() for r in g_no_human.blocking_reasons)

    # 2. Severely overloaded company blocked by default policy, allowed with explicit override
    g_over = director.evaluate_launch_gate(_sample_spec(overloaded=True), human_confirmed=True)
    assert g_over.approved is False
    assert g_over.capacity_report is not None and g_over.capacity_report.company_load_ratio > 1.25

    g_override = director.evaluate_launch_gate(
        _sample_spec(overloaded=True),
        human_confirmed=True,
        policy=LaunchGatePolicy(allow_overloaded_override=True),
    )
    assert g_override.approved is True
    assert len(g_override.warnings) >= 1

    # 3. Healthy spec + human confirmation passes cleanly
    g_ok = director.evaluate_launch_gate(_sample_spec(overloaded=False), human_confirmed=True)
    assert g_ok.approved is True
    assert g_ok.blocking_reasons == ()

    # 4. Forbidden Director redline methods ALWAYS raise DirectorPermissionError
    cid = uuid.uuid4()
    with pytest.raises(DirectorPermissionError) as e_imp:
        director.impersonate_actor_action(
            company_id=cid, actor_id="actor:helena", tool_name="approve_request"
        )
    assert e_imp.value.error_code == ERR_DIRECTOR_IMPERSONATION

    with pytest.raises(DirectorPermissionError) as e_hist:
        director.mutate_historical_record(company_id=cid, target_ref="events:seq=3")
    assert e_hist.value.error_code == ERR_DIRECTOR_HISTORY_MUTATION

    with pytest.raises(DirectorPermissionError) as e_rule:
        director.relax_business_rule(company_id=cid, rule_name="no_self_approval")
    assert e_rule.value.error_code == ERR_DIRECTOR_RULE_RELAXATION


def test_inspector_branch_and_argument_guards_fail_closed_offline() -> None:
    dummy_conn = cast(Any, None)
    cid = uuid.uuid4()
    isolated = BranchScope(base_company_id=cid, branch_id="branch:exp1", base_snapshot_seq=1)

    with pytest.raises(UnsupportedBranchError):
        explain_visibility_gap(
            dummy_conn,
            company_id=cid,
            principal_id="actor:maya",
            entity_id="doc:1",
            snapshot_seq=1,
            as_of=T0,
            branch=isolated,
        )
    with pytest.raises(UnsupportedBranchError):
        inspect_principal_slice(
            dummy_conn,
            company_id=cid,
            principal_id="actor:maya",
            snapshot_seq=1,
            as_of=T0,
            branch=isolated,
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        explain_visibility_gap(
            dummy_conn,
            company_id=cid,
            principal_id="actor:maya",
            entity_id="doc:1",
            snapshot_seq=1,
            as_of=datetime(2026, 11, 2, 8, 0),
        )
    with pytest.raises(ValueError, match="snapshot_seq"):
        explain_visibility_gap(
            dummy_conn,
            company_id=cid,
            principal_id="actor:maya",
            entity_id="doc:1",
            snapshot_seq=-1,
            as_of=T0,
        )

    # P2-5: Out-of-range / NaN / Inf / bool observed_ratio or target_ratio rejected fail-closed!
    director = Director(registry=build_default_registry())
    for bad_obs, bad_tgt in (
        (-0.1, 0.5),
        (0.5, 2.5),
        (float("nan"), 0.5),
        (0.5, float("inf")),
        (cast(Any, True), 0.5),
    ):
        with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
            director.adjust_selection_weights(
                dummy_conn,
                company_id=cid,
                worker_epoch=1,
                control_key="k",
                tool_name="publish_document",
                observed_ratio=bad_obs,
                target_ratio=bad_tgt,
                operator_or_rule="op",
                reason="r",
                expected_effect="e",
            )
