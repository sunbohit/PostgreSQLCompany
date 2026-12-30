"""Live PostgreSQL 17 integration tests for TC-18 Restricted Director & M3 End-to-End Closure.

Covers Acceptance #1, #2, #3 + full M3 end-to-end integration (TC-14 + TC-15 + TC-16 + TC-18):
1. Three-stage lifecycle lock: Design launch gate (explicit human confirmation + atomic design
   audit row) -> Running interventions -> Terminal ('stopped'/'finished'/'archived') strict
   read-only + zero-copy Fork, Continuation & unbiased Counterfactual A/B pairs;
2. All 5 blockage diagnosis steps on real PG 17 (including Acceptance #1: waiting on external
   client classified as ``reasonable_wait`` with ZERO interventions, even across off-shift hours);
3. Forbidden redlines & physical DB immutability (impersonation, historical mutation, business
   rule relaxation, internal sender spoofing, non-measurable ``read_record`` boost, and PG
   trigger ``trg_control_interventions_immutable`` blocking UPDATE/DELETE);
4. Supply control + Selection control (deadband, cooldown, idempotent retry, conflict guard) +
   full M3 Scheduler/Barrier execution proving ``control_interventions`` records every approved
   stimulus with ``origin_kind='control_plane'``, ``is_measurable_act=False``, completely hidden
   from actor ``observe()``.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    ArrivalFlowSpec,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    ContinuationSpec,
    OutcomeBootstrapSpec,
    SeedEntitySpec,
    WorkScheduleSpec,
)
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    CommandConflictError,
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
    StaleEpochError,
)
from pgcompany.contracts.operations import (
    ERR_DIRECTOR_HISTORY_MUTATION,
    ERR_DIRECTOR_IMPERSONATION,
    ERR_DIRECTOR_LAUNCH_GATE_DENIED,
    ERR_DIRECTOR_PHASE_MISMATCH,
    ERR_DIRECTOR_RULE_RELAXATION,
    ERR_DIRECTOR_TERMINAL_READONLY,
    DirectorPermissionError,
    SelectionControlPolicy,
)
from pgcompany.contracts.simulation import PHASE_DECISION, BarrierDecisionContext
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.operations.director import Director
from pgcompany.operations.inspector import inspect_causal_timeline, list_control_interventions
from pgcompany.simulation.arrivals import (
    build_arrival_deadline_phase0_handler,
    build_arrival_phase2_handler,
)
from pgcompany.simulation.barrier import StubBarrierDecider
from pgcompany.simulation.bootstrap import bootstrap_company
from pgcompany.simulation.observe import observe
from pgcompany.simulation.scheduler import DiscreteEventScheduler
from pgcompany.simulation.work_supply import build_routine_phase2_handler
from pgcompany.store import sim_queue_repo

# Monday Nov 2, 2026: 09:00 UTC is inside UTC shift [09:00, 17:00); 18:00 UTC is off-shift!
T0900 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
T1000 = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
T1100 = datetime(2026, 11, 2, 11, 0, tzinfo=UTC)
T1400 = datetime(2026, 11, 2, 14, 0, tzinfo=UTC)
T1500 = datetime(2026, 11, 2, 15, 0, tzinfo=UTC)
T1800 = datetime(2026, 11, 2, 18, 0, tzinfo=UTC)


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    return _open


def _build_director_spec(
    *,
    outcomes: tuple[OutcomeBootstrapSpec, ...] = (),
    seed_entities: tuple[SeedEntitySpec, ...] = (),
    start_time: datetime = T0900,
) -> CompanyBootstrapSpec:
    return CompanyBootstrapSpec(
        org_name="Director Control Corp",
        domain_pack="knowledge_collab",
        root_seed="tc18-director",
        start_time=start_time,
        horizon_end=start_time + timedelta(days=5),
        expected_internal_headcount=3,
        expected_external_count=1,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="Director",
                capabilities=("budget_approver", "group_admin", "acl_admin"),
                work_schedule=WorkScheduleSpec(
                    timezone="UTC", shift_start="09:00", shift_end="17:00"
                ),
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Lead",
                reports_to="actor:helena",
                work_schedule=WorkScheduleSpec(
                    timezone="UTC", shift_start="09:00", shift_end="17:00"
                ),
            ),
            ActorBootstrapSpec(
                actor_id="actor:maya",
                actor_kind="internal",
                display_name="Maya",
                role_title="Analyst",
                reports_to="actor:daniel",
                work_schedule=WorkScheduleSpec(
                    timezone="UTC", shift_start="09:00", shift_end="17:00"
                ),
            ),
            ActorBootstrapSpec(
                actor_id="actor:ext_claire",
                actor_kind="external",
                display_name="Claire",
                role_title="Client",
                work_schedule=WorkScheduleSpec(timezone="UTC"),
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Director Control Charter."),
        outcomes=outcomes,
        seed_entities=seed_entities,
    )


def _rush_flow(*, sender: str = "actor:ext_claire") -> ArrivalFlowSpec:
    return ArrivalFlowSpec(
        flow_id="flow:rush_order",
        title="Urgent Client Addendum",
        channel="external_written",
        sender_actor_id=sender,
        recipient_actor_ids=("actor:daniel",),
        mean_interval_minutes=1_440.0,
        ttl_minutes=240.0,
        scenario_brief="Client requests urgent scope addendum for Nov 12 review.",
    )


@pytest.mark.pg_integration
def test_tc18_acceptance_1_five_step_diagnosis_reasonable_wait_and_all_steps(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1 + complete 5-step verification on live PG 17."""
    reg = build_default_registry()
    director = Director(registry=reg)
    created: list[uuid.UUID] = []

    try:
        # === Scenario A (Acceptance #1): Waiting on external client -> reasonable_wait, 0 action!
        spec_wait = _build_director_spec(
            outcomes=(
                OutcomeBootstrapSpec(
                    obligation_id="ob:client_confirm",
                    owner_id="actor:daniel",
                    requester_id="actor:helena",
                    due_at=T0900 + timedelta(days=2),
                    required_artifact="doc:confirmed_schedule",
                ),
            )
        )
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            bres_w = bootstrap_company(conn, spec_wait, registry=reg)
            cid_w = bres_w.company_id
            created.append(cid_w)

            # Daniel emails external Claire asking for confirmation, then waits
            r_out = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid_w,
                    command_id="wait:dan_to_claire",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=bres_w.tick0_commit_seq,
                    as_of=T1000,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:ask_claire",
                        "recipients": ["actor:ext_claire"],
                        "subject": "Confirm Nov 12 review",
                        "body": "Claire, please confirm whether Nov 12 works.",
                    },
                ),
                registry=reg,
            )
            assert r_out.status == "committed" and r_out.commit_seq is not None

            # Diagnose both during working hours (T1500) AND overnight off-shift (T1800)!
            for check_t in (T1500, T1800):
                rep_wait = director.diagnose_blockages(
                    conn, company_id=cid_w, snapshot_seq=r_out.commit_seq, as_of=check_t
                )
                assert rep_wait.overall_category == "reasonable_wait"
                assert rep_wait.should_intervene is False
                assert rep_wait.recommended_interventions == ()
                assert rep_wait.step_counts[4] == 1
                assert rep_wait.obligation_diagnoses[0].should_intervene is False
                assert rep_wait.obligation_diagnoses[0].evidence["waiting_on_external"] == [
                    "actor:ext_claire"
                ]
            assert list_control_interventions(conn, company_id=cid_w) == ()

            # Now Claire replies at T1000+1h (T1100), and Daniel sits idle until T1500+1h (5h)!
            r_in = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid_w,
                    command_id="wait:claire_reply",
                    worker_epoch=1,
                    actor_id="actor:ext_claire",
                    observed_seq=r_out.commit_seq,
                    as_of=T1100,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:claire_yes",
                        "recipients": ["actor:daniel"],
                        "subject": "Re: Confirm Nov 12 review",
                        "body": "Yes, Nov 12 is confirmed.",
                    },
                ),
                registry=reg,
            )
            assert r_in.status == "committed" and r_in.commit_seq is not None

            # After 5 working hours idle past Claire's reply -> Step 5 (actor_stall_or_model_fault)!
            rep_stall = director.diagnose_blockages(
                conn,
                company_id=cid_w,
                snapshot_seq=r_in.commit_seq,
                as_of=T1100 + timedelta(hours=5),
            )
            assert rep_stall.overall_category == "actor_stall_or_model_fault"
            assert rep_stall.should_intervene is True
            assert rep_stall.step_counts[5] == 1

        # === Scenario B: Steps 1, 2, 3, and 5 (missed OQ-02 + rejection loop) on live PG 17 ===
        spec_multi = _build_director_spec(
            seed_entities=(
                SeedEntitySpec(
                    entity_id="doc:revoked_brief",
                    entity_type="document",
                    title="Restricted Brief",
                    body_text="Confidential brief.",
                    author_actor_id="actor:helena",
                    visibility="private",  # Maya CANNOT read this -> Step 2!
                ),
            ),
            outcomes=(
                OutcomeBootstrapSpec(
                    obligation_id="ob:step2_acl",
                    owner_id="actor:maya",
                    requester_id="actor:helena",
                    source_entity_id="doc:revoked_brief",
                    due_at=T0900 + timedelta(days=2),
                    required_artifact="doc:maya_out",
                ),
                OutcomeBootstrapSpec(
                    obligation_id="ob:step3_approval",
                    owner_id="actor:daniel",
                    requester_id="actor:helena",
                    due_at=T0900 + timedelta(days=2),
                    required_artifact="doc:approved_budget",
                ),
            ),
        )
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            bres_m = bootstrap_company(conn, spec_multi, registry=reg)
            cid_m = bres_m.company_id
            created.append(cid_m)
            seq_m = bres_m.tick0_commit_seq

            # Seed 2 pending approval_requests queued on Helena (backlog=2 -> Step 3 bottleneck!)
            # plus 1 obligation referencing nonexistent source (Step 1 infeasibility!)
            r_seed = commit_command(
                conn,
                KernelCommand(
                    company_id=cid_m,
                    command_id="diag:seed_blockers",
                    worker_epoch=1,
                    actor_id="system",
                    actor_kind="system",
                    origin_kind="seed",
                    observed_seq=seq_m,
                    occurred_at=T1000,
                    tool_name="seed_blockers",
                    expected_versions={"apr:1": 0, "apr:2": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="apr:1",
                            entity_type="approval_request",
                            title="Budget A",
                            body_text="Need approval",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=T1000,
                            metadata={
                                "status": "pending",
                                "requester_id": "actor:daniel",
                                "required_approver_id": "actor:helena",
                            },
                        ),
                        EntityWrite(
                            entity_id="apr:2",
                            entity_type="approval_request",
                            title="Budget B",
                            body_text="Need approval 2",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=T1000,
                            metadata={
                                "status": "pending",
                                "requester_id": "actor:maya",
                                "required_approver_id": "actor:helena",
                            },
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:step1_missing_src",
                            owner_id="actor:helena",
                            requester_id="actor:helena",
                            source_entity_id="doc:does_not_exist",
                            obligation_kind="task",
                            state="open",
                            due_at=T0900 + timedelta(days=2),
                        ),
                    ),
                    events=(EventSpec(event_type="blockers_seeded"),),
                    is_measurable_act=False,
                ),
            )
            assert r_seed.commit_seq is not None
            seq_m = r_seed.commit_seq

            rep_m = director.diagnose_blockages(
                conn, company_id=cid_m, snapshot_seq=seq_m, as_of=T1000
            )
            by_ob = {d.obligation_id: d for d in rep_m.obligation_diagnoses}
            assert by_ob["ob:step1_missing_src"].category == "infeasible_constraints"
            assert by_ob["ob:step1_missing_src"].matched_step == 1
            assert by_ob["ob:step2_acl"].category == "information_or_acl_gap"
            assert by_ob["ob:step2_acl"].matched_step == 2
            assert by_ob["ob:step2_acl"].evidence["visibility_gap"] == "ACL_DENIED"
            assert by_ob["ob:step3_approval"].category == "capacity_or_approval_bottleneck"
            assert by_ob["ob:step3_approval"].matched_step == 3
            assert by_ob["ob:step3_approval"].evidence["approver_backlog"] == 2
            assert rep_m.overall_category == "infeasible_constraints"
            assert rep_m.should_intervene is True

            # Record a disclosed 'missed' decision event on Helena (OQ-02 model timeout -> Step 5!)
            with conn.transaction(), conn.cursor() as cur:
                ev_m = sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid_m,
                    worker_epoch=1,
                    scheduled_time=T1000,
                    phase=PHASE_DECISION,
                    event_kind="workday_check",
                    actor_id="actor:helena",
                    dedup_token="diag:missed_helena",
                )
                cur.execute(
                    "UPDATE sim_event_queue SET status = 'missed' "
                    "WHERE company_id = %s AND dedup_token = %s",
                    (cid_m, ev_m.dedup_token),
                )
                cur.execute(
                    "UPDATE obligations SET source_entity_id = 'doc:org_charter' "
                    "WHERE company_id = %s AND obligation_id = 'ob:step1_missing_src'",
                    (cid_m,),
                )
            rep_m2 = director.diagnose_blockages(
                conn, company_id=cid_m, snapshot_seq=seq_m, as_of=T1000
            )
            by_ob2 = {d.obligation_id: d for d in rep_m2.obligation_diagnoses}
            assert by_ob2["ob:step1_missing_src"].category == "actor_stall_or_model_fault"
            assert by_ob2["ob:step1_missing_src"].evidence["missed_decision_events"] == 1
    finally:
        for cid in created:
            company_purger(cid)


@pytest.mark.pg_integration
def test_tc18_acceptance_2_lifecycle_locks_immutability_and_terminal_fork_ab_pair(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2: Design gate, phase locks, PG immutability trigger & terminal Fork/A-B."""
    reg = build_default_registry()
    director = Director(registry=reg)
    created: list[uuid.UUID] = []

    spec = _build_director_spec()
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 1. Design-phase gate rejects without explicit human_confirmed=True (0 rows written!)
            bad_cid = uuid.uuid4()
            with pytest.raises(DirectorPermissionError) as g_exc:
                director.approve_and_launch_company(
                    conn,
                    spec,
                    human_confirmed=False,
                    operator_or_rule="ops:alice",
                    company_id=bad_cid,
                )
            assert g_exc.value.error_code == ERR_DIRECTOR_LAUNCH_GATE_DENIED
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM companies WHERE company_id = %s", (bad_cid,))
                assert cur.fetchone() == (0,)

            # 2. Approved launch commits company + immutable 'design' control_interventions row!
            bres, gate, launch_int = director.approve_and_launch_company(
                conn, spec, human_confirmed=True, operator_or_rule="ops:alice"
            )
            cid = bres.company_id
            created.append(cid)
            assert gate.approved is True
            assert launch_int.applied is True and launch_int.intervention_id is not None

            # 3. Physical PostgreSQL trigger forbids UPDATE or DELETE on control_interventions!
            with (
                pytest.raises(psycopg.errors.RaiseException),
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.execute(
                    "UPDATE control_interventions SET reason = 'rewritten' "
                    "WHERE intervention_id = %s",
                    (launch_int.intervention_id,),
                )
            with (
                pytest.raises(psycopg.errors.RaiseException),
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.execute(
                    "DELETE FROM control_interventions WHERE intervention_id = %s",
                    (launch_int.intervention_id,),
                )

            # 4. Forbidden running-phase attempts: impersonating internal sender, backdating,
            #    boosting non-measurable read_record, stale fencing epoch
            with pytest.raises(DirectorPermissionError) as e_imp:
                director.inject_external_arrival_stimulus(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    flow=_rush_flow(sender="actor:helena"),
                    occurrence_time=T1000,
                    operator_or_rule="director_v1",
                    reason="Trying to spoof internal sender",
                    expected_effect="Should fail",
                )
            assert e_imp.value.error_code == ERR_DIRECTOR_IMPERSONATION

            with pytest.raises(DirectorPermissionError) as e_past:
                director.inject_external_arrival_stimulus(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    flow=_rush_flow(),
                    occurrence_time=T0900 - timedelta(minutes=10),
                    operator_or_rule="director_v1",
                    reason="Backdating history",
                    expected_effect="Should fail",
                )
            assert e_past.value.error_code == ERR_DIRECTOR_HISTORY_MUTATION

            with pytest.raises(DirectorPermissionError) as e_read:
                director.adjust_selection_weights(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    control_key="review_nudge",
                    tool_name="read_record",
                    observed_ratio=0.1,
                    target_ratio=0.5,
                    operator_or_rule="director_v1",
                    reason="Try boosting prep tool",
                    expected_effect="Should fail",
                )
            assert e_read.value.error_code == ERR_DIRECTOR_RULE_RELAXATION

            with pytest.raises(StaleEpochError):
                director.inject_external_arrival_stimulus(
                    conn,
                    company_id=cid,
                    worker_epoch=99,
                    flow=_rush_flow(),
                    occurrence_time=T1000,
                    operator_or_rule="director_v1",
                    reason="Stale worker",
                    expected_effect="Should fail fencing",
                )

            # 5. Paused state rejects running interventions with ERR_DIRECTOR_PHASE_MISMATCH
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'paused' WHERE company_id = %s",
                    (cid,),
                )
            with pytest.raises(DirectorPermissionError) as e_pause:
                director.inject_external_arrival_stimulus(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    flow=_rush_flow(),
                    occurrence_time=T1000,
                    operator_or_rule="director_v1",
                    reason="Paused",
                    expected_effect="Blocked",
                )
            assert e_pause.value.error_code == ERR_DIRECTOR_PHASE_MISMATCH

            # 6. Terminal states ('stopped', 'finished', 'archived') are STRICTLY READ-ONLY!
            for term_state in ("stopped", "finished", "archived"):
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute(
                        "UPDATE companies SET lifecycle_state = %s WHERE company_id = %s",
                        (term_state, cid),
                    )
                with pytest.raises(DirectorPermissionError) as e_term:
                    director.inject_external_arrival_stimulus(
                        conn,
                        company_id=cid,
                        worker_epoch=1,
                        flow=_rush_flow(),
                        occurrence_time=T1000,
                        operator_or_rule="director_v1",
                        reason="Mutate terminal",
                        expected_effect="Blocked",
                    )
                assert e_term.value.error_code == ERR_DIRECTOR_TERMINAL_READONLY
                assert e_term.value.lifecycle_state == term_state
                # Read-only diagnosis STILL succeeds cleanly in terminal state!
                diag_term = director.diagnose_blockages(conn, company_id=cid)
                assert diag_term.director_phase == "terminal"

            # 7. Unbiased Counterfactual A/B pair & Continuation from terminal parent!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'finished' WHERE company_id = %s",
                    (cid,),
                )
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                row_s = cur.fetchone()
                assert row_s is not None
                term_seq = int(row_s[0])

            ab = director.create_counterfactual_ab_pair(
                conn,
                parent_company_id=cid,
                fork_snapshot_seq=term_seq,
                control_org_name="AB Control",
                treatment_org_name="AB Treatment",
                treatment_fn=lambda d, c, child_id: d.inject_external_arrival_stimulus(
                    c,
                    company_id=child_id,
                    worker_epoch=1,
                    flow=_rush_flow(),
                    occurrence_time=T1000,
                    operator_or_rule="ab_exp_v1",
                    reason="Treatment rush stimulus",
                    expected_effect="Observe response latency under rush load",
                ),
            )
            created.extend([ab.control_company_id, ab.treatment_company_id])
            assert ab.treatment_intervention is not None and ab.treatment_intervention.applied
            # Control branch has ONLY inherited design launch row (1); Treatment has 2!
            assert len(list_control_interventions(conn, company_id=ab.control_company_id)) == 1
            assert len(list_control_interventions(conn, company_id=ab.treatment_company_id)) == 2
            # Parent terminal company remains untouched ('finished', 1 design row)!
            assert len(list_control_interventions(conn, company_id=cid)) == 1

            cont = director.continue_from_terminal(
                conn,
                parent_company_id=cid,
                from_snapshot_seq=term_seq,
                continuation_spec=ContinuationSpec(
                    start_time=T0900 + timedelta(days=7),
                    horizon_end=T0900 + timedelta(days=14),
                ),
            )
            created.append(cont.child_company_id)
            assert cont.continuation_generation == 1
    finally:
        for comp_id in created:
            company_purger(comp_id)


@pytest.mark.pg_integration
def test_tc18_acceptance_3_selection_deadband_cooldown_and_full_m3_e2e_stimulus_isolation(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #3 + Full M3 Closure (TC-14 + TC-15 + TC-16 + TC-18 end-to-end!)."""
    reg = build_default_registry()
    director = Director(
        registry=reg,
        selection_policy=SelectionControlPolicy(
            deadband=0.05, cooldown_minutes=120.0, max_weight_delta=0.2
        ),
    )
    spec = _build_director_spec()

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres, _gate, _launch = director.approve_and_launch_company(
            conn, spec, human_confirmed=True, operator_or_rule="ops:m3_closure"
        )
    cid = bres.company_id

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # --- Part A: Selection Control (Deadband -> Commit -> Idempotent Retry -> Cooldown) ---
            sup_db = director.adjust_selection_weights(
                conn,
                company_id=cid,
                worker_epoch=1,
                control_key="doc_review_rate",
                tool_name="publish_document",
                observed_ratio=0.48,
                target_ratio=0.50,  # gap 0.02 <= deadband 0.05 -> suppressed!
                operator_or_rule="ctrl:v1",
                reason="Minor fluctuation",
                expected_effect="No-op within deadband",
            )
            assert sup_db.applied is False and sup_db.suppression_reason == "within_deadband"

            ok_sel = director.adjust_selection_weights(
                conn,
                company_id=cid,
                worker_epoch=1,
                control_key="doc_review_rate",
                tool_name="publish_document",
                observed_ratio=0.10,
                target_ratio=0.60,  # gap 0.50 clamped to +0.20 -> new_weight 1.2!
                operator_or_rule="ctrl:v1",
                reason="Under-producing written deliverables",
                expected_effect="Gently raise document authoring preference",
                command_id="sel:fixed_cmd_1",
            )
            assert ok_sel.applied is True and ok_sel.replayed is False
            assert ok_sel.details["new_weight"] == pytest.approx(1.2)

            # Exact command_id retry replays idempotently WITHOUT tripping cooldown!
            rep_sel = director.adjust_selection_weights(
                conn,
                company_id=cid,
                worker_epoch=1,
                control_key="doc_review_rate",
                tool_name="publish_document",
                observed_ratio=0.10,
                target_ratio=0.60,
                operator_or_rule="ctrl:v1",
                reason="Under-producing written deliverables",
                expected_effect="Gently raise document authoring preference",
                command_id="sel:fixed_cmd_1",
            )
            assert rep_sel.applied is True and rep_sel.replayed is True
            assert rep_sel.commit_seq == ok_sel.commit_seq

            # Mutated retry on same command_id raises CommandConflictError!
            with pytest.raises(CommandConflictError):
                director.adjust_selection_weights(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    control_key="doc_review_rate",
                    tool_name="publish_document",
                    observed_ratio=0.10,
                    target_ratio=0.90,
                    operator_or_rule="ctrl:v1",
                    reason="Tampered retry",
                    expected_effect="Conflict",
                    command_id="sel:fixed_cmd_1",
                )

            # Distinct new adjustment inside 120-min cooldown -> cleanly suppressed!
            sup_cd = director.adjust_selection_weights(
                conn,
                company_id=cid,
                worker_epoch=1,
                control_key="doc_review_rate",
                tool_name="publish_document",
                observed_ratio=0.15,
                target_ratio=0.60,
                operator_or_rule="ctrl:v1",
                reason="Too soon",
                expected_effect="Suppressed by cooldown",
            )
            assert sup_cd.applied is False and sup_cd.suppression_reason == "cooldown_active"

            # --- Part B: Supply Control Stimulus + Full M3 Scheduler & Barrier E2E Run! ---
            stim = director.inject_external_arrival_stimulus(
                conn,
                company_id=cid,
                worker_epoch=1,
                flow=_rush_flow(),
                occurrence_time=T1000,
                operator_or_rule="director:rush_scenario",
                reason="Introduce approved Q4 client rush addendum",
                expected_effect="Claire authors email; Daniel updates delivery plan",
                command_id="stim:rush_1",
            )
            assert stim.applied is True and stim.commit_seq is not None

            # Idempotent stimulus retry works cleanly even after commit_seq advanced!
            stim_rep = director.inject_external_arrival_stimulus(
                conn,
                company_id=cid,
                worker_epoch=1,
                flow=_rush_flow(),
                occurrence_time=T1000,
                operator_or_rule="director:rush_scenario",
                reason="Introduce approved Q4 client rush addendum",
                expected_effect="Claire authors email; Daniel updates delivery plan",
                command_id="stim:rush_1",
            )
            assert stim_rep.replayed is True and stim_rep.commit_seq == stim.commit_seq

            # Verify immutable control_interventions row + control_plane origin + non-measurable
            intervs = list_control_interventions(conn, company_id=cid)
            assert len(intervs) == 3  # design launch + selection weight + rush stimulus
            rush_int = next(i for i in intervs if i.intervention_id == stim.intervention_id)
            assert rush_int.lifecycle_phase == "running"
            assert rush_int.operator_or_rule == "director:rush_scenario"
            assert "flow:rush_order" in rush_int.target_refs

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT origin_kind FROM events WHERE company_id = %s AND commit_seq = %s",
                    (cid, stim.commit_seq),
                )
                assert cur.fetchone() == ("control_plane",)
                cur.execute(
                    "SELECT is_measurable_act FROM action_ledger "
                    "WHERE company_id = %s AND command_id = 'stim:rush_1'",
                    (cid,),
                )
                assert cur.fetchone() == (False,)

        # --- Part C: Run M3 Scheduler + Barrier end-to-end on the injected stimulus! ---
        def _m3_decider(ctx: BarrierDecisionContext) -> ActionProposal:
            if ctx.event.event_kind == "external_arrival_author":
                assert ctx.actor_id == "actor:ext_claire"
                return ActionProposal.tool_call(
                    "send_message",
                    {
                        "message_id": "msg:claire_rush_email",
                        "recipients": list(ctx.event.payload["recipients"]),
                        "subject": "Urgent Q4 Addendum",
                        "body": "Please update our Q4 schedule for the Nov 12 steering review.",
                    },
                )
            if ctx.actor_id == "actor:daniel":
                return ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:rush_response",
                        "title": "Q4 Rush Addendum Plan",
                        "body": "Updated plan incorporating Claire's Nov 12 addendum.",
                        "visibility": "internal",
                    },
                )
            return ActionProposal.wait("no_actionable_work")

        sched = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=reg,
            decider=StubBarrierDecider(_m3_decider),
            phase0_handlers={"arrival_deadline_check": build_arrival_deadline_phase0_handler()},
            phase2_handlers={
                "arrival_trigger": build_arrival_phase2_handler(org_name=spec.org_name),
                "routine_due": build_routine_phase2_handler(),
            },
        )
        # Wake Daniel at T1100 to react to Claire's T1000 email
        sched.enqueue_event(
            scheduled_time=T1100,
            phase=PHASE_DECISION,
            event_kind="inbox_review",
            actor_id="actor:daniel",
            dedup_token="m3:daniel_react",
        )
        run_res = asyncio.run(sched.run_until(until=T1400))
        assert run_res.timestamps_processed >= 2

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                row_final = cur.fetchone()
                assert row_final is not None
                final_seq = int(row_final[0])

                # Daniel's autonomous doc is measurable; Director stimulus is non-measurable!
                cur.execute(
                    "SELECT tool_name, is_measurable_act FROM action_ledger "
                    "WHERE company_id = %s AND tool_name IN ('director_inject_stimulus', "
                    "'publish_document') ORDER BY action_id ASC",
                    (cid,),
                )
                assert cur.fetchall() == [
                    ("director_inject_stimulus", False),
                    ("publish_document", True),
                ]

            # Acceptance #3: Actor observe() NEVER exposes origin_kind or control_plane tags!
            for actor_id in ("actor:daniel", "actor:ext_claire"):
                env = observe(
                    conn,
                    company_id=cid,
                    principal_id=actor_id,
                    snapshot_seq=final_seq,
                    as_of=T1400,
                )
                assert len(env.records) >= 1
                for rec in env.records:
                    assert not hasattr(rec, "origin_kind")
                    assert "origin_kind" not in rec.metadata
                    assert "control_plane" not in str(rec.metadata)

            # Causal timeline surfaces full audit trail including the Director intervention!
            tl = inspect_causal_timeline(conn, company_id=cid, entity_id="actor:daniel")
            assert any(e.entry_kind == "control_intervention" for e in tl.entries)
    finally:
        company_purger(cid)
