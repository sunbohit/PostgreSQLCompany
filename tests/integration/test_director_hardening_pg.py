"""Live PG 17 adversarial hardening tests for TC-18 Director (Probes 2-5, 8-10, 13, 15)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    ArrivalFlowSpec,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    OutcomeBootstrapSpec,
    WorkScheduleSpec,
)
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import CommandConflictError, StaleEpochError
from pgcompany.contracts.operations import InterventionResult
from pgcompany.contracts.simulation import PHASE_DECISION
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.domains import build_default_registry
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.operations.director import Director
from pgcompany.operations.inspector import inspect_causal_timeline, list_control_interventions
from pgcompany.simulation.bootstrap import bootstrap_company
from pgcompany.store import sim_queue_repo
from pgcompany.store.snapshot_fork import fork_company

T0900 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
T1000 = datetime(2026, 11, 2, 10, 0, tzinfo=UTC)
T1030 = datetime(2026, 11, 2, 10, 30, tzinfo=UTC)
T1100 = datetime(2026, 11, 2, 11, 0, tzinfo=UTC)
T1600 = datetime(2026, 11, 2, 16, 0, tzinfo=UTC)
T1800 = datetime(2026, 11, 2, 18, 0, tzinfo=UTC)


def _spec_two_externals() -> CompanyBootstrapSpec:
    return CompanyBootstrapSpec(
        org_name="Hardened Control Org",
        domain_pack="knowledge_collab",
        root_seed="tc18-hard",
        start_time=T0900,
        horizon_end=T0900 + timedelta(days=5),
        expected_internal_headcount=2,
        expected_external_count=2,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="VP",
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
                actor_id="actor:ext_client_a",
                actor_kind="external",
                display_name="Client A",
                role_title="Client",
            ),
            ActorBootstrapSpec(
                actor_id="actor:ext_vendor_b",
                actor_kind="external",
                display_name="Vendor B",
                role_title="Vendor",
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Hardened Charter."),
        outcomes=(
            OutcomeBootstrapSpec(
                obligation_id="ob:healthy_task",
                owner_id="actor:daniel",
                requester_id="actor:helena",
                due_at=T0900 + timedelta(days=4),
                required_artifact="doc:deliverable",
                estimated_effort_minutes=60.0,
            ),
        ),
    )


@pytest.mark.pg_integration
def test_harden_tc18_off_shift_reasonable_wait_per_counterparty_and_historical_isolation(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Probes 2, 5, 10 & 15:
    1. Probe 2: Healthy off-shift / normally occupied employee -> Step 4 reasonable_wait
       (should_intervene=False), NEVER Step 3 false bottleneck alarm!
    2. Probe 10: Unrelated email from ext_vendor_b NEVER clears Daniel's wait on ext_client_a!
    3. Probes 5 & 15: Historical diagnose_blockages(seq0, T0900) leaks ZERO future obligations
       and ZERO future missed events / action_ledger rows!"""
    reg = build_default_registry()
    director = Director(registry=reg)
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres = bootstrap_company(conn, _spec_two_externals(), registry=reg)
    cid = bres.company_id
    seq0 = bres.tick0_commit_seq

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Probe 2: 18:00 UTC off-shift on healthy non-overdue task -> reasonable_wait, NO act!
            rep_sleep = director.diagnose_blockages(
                conn, company_id=cid, snapshot_seq=seq0, as_of=T1800
            )
            assert rep_sleep.overall_category == "reasonable_wait"
            assert rep_sleep.should_intervene is False
            assert rep_sleep.obligation_diagnoses[0].evidence["outside_working_hours"] is True

            # Probe 10: Daniel emails ext_client_a at T1000; unrelated ext_vendor_b emails Daniel
            # at T1030 -> at T1600 (6h later), Daniel is STILL waiting on ext_client_a!
            r_to_a = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="p10:to_a",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq0,
                    as_of=T1000,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:to_client_a",
                        "recipients": ["actor:ext_client_a"],
                        "subject": "Need Client A sign-off",
                        "body": "Please confirm acceptance.",
                    },
                ),
                registry=reg,
            )
            assert r_to_a.status == "committed" and r_to_a.commit_seq is not None

            r_from_b = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="p10:from_b",
                    worker_epoch=1,
                    actor_id="actor:ext_vendor_b",
                    observed_seq=r_to_a.commit_seq,
                    as_of=T1030,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:vendor_promo",
                        "recipients": ["actor:daniel"],
                        "subject": "Quarterly Newsletter",
                        "body": "Unrelated vendor promo.",
                    },
                ),
                registry=reg,
            )
            assert r_from_b.status == "committed" and r_from_b.commit_seq is not None
            seq = r_from_b.commit_seq

            rep_p10 = director.diagnose_blockages(
                conn, company_id=cid, snapshot_seq=seq, as_of=T1600
            )
            assert rep_p10.overall_category == "reasonable_wait"
            assert rep_p10.should_intervene is False
            assert rep_p10.obligation_diagnoses[0].evidence["waiting_on_external"] == [
                "actor:ext_client_a"
            ]

            # Probe 5: Create a FUTURE obligation at seq+1 (T1100) citing msg:fut_p5
            r_fut_ob = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="p5:fut_ob",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1100,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:fut_p5",
                        "recipients": ["actor:daniel"],
                        "subject": "Future Task",
                        "body": "New afternoon task.",
                        "delegated_obligation": {
                            "obligation_id": "ob:fut_p5",
                            "owner_id": "actor:daniel",
                            "required_artifact": "doc:fut_p5",
                        },
                    },
                ),
                registry=reg,
            )
            assert r_fut_ob.status == "committed" and r_fut_ob.commit_seq is not None

            # Probe 15: Record a FUTURE missed queue event at T1600 on Daniel
            with conn.transaction(), conn.cursor() as cur:
                ev_fut = sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=T1600,
                    phase=PHASE_DECISION,
                    event_kind="workday_check",
                    actor_id="actor:daniel",
                    dedup_token="p15:future_missed",
                )
                cur.execute(
                    "UPDATE sim_event_queue SET status = 'missed' "
                    "WHERE company_id = %s AND dedup_token = %s",
                    (cid, ev_fut.dedup_token),
                )

            # Diagnose historical slice (seq0, T0900): ZERO future obligation & ZERO future missed!
            rep_hist = director.diagnose_blockages(
                conn, company_id=cid, snapshot_seq=seq0, as_of=T0900
            )
            assert [d.obligation_id for d in rep_hist.obligation_diagnoses] == ["ob:healthy_task"]
            assert rep_hist.overall_category == "healthy"
            assert rep_hist.should_intervene is False
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_harden_tc18_fork_no_future_intervention_fencing_replay_horizon_dedup_and_ab_rollback(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Probes 3, 4, 8, 9 & 13:
    1. Probe 3: Historical fork_company(seq0) does NOT leak commit_seq=seq0+1 intervention
       (while fork_company(seq0+1) DOES include it; timeline shows real commit_seq);
    2. Probe 4: Idempotent retry checks worker_epoch FIRST (StaleEpochError) and full payload
       digest (CommandConflictError on recipient or scenario_brief tampering);
    3. Probe 8: create_counterfactual_ab_pair() rolls back BOTH child companies on error;
    4. Probes 9 & 13: Past horizon_end rejected; two stimuli with same flow_id & distinct
       command_id succeed cleanly without raw UniqueViolation!"""
    reg = build_default_registry()
    director = Director(registry=reg)
    created: list[uuid.UUID] = []

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres = bootstrap_company(conn, _spec_two_externals(), registry=reg)
        cid = bres.company_id
        created.append(cid)
        seq0 = bres.tick0_commit_seq

    def _flow(
        *,
        flow_id: str = "flow:probe_rush",
        recipient: str = "actor:daniel",
        brief: str = "Original brief",
    ) -> ArrivalFlowSpec:
        return ArrivalFlowSpec(
            flow_id=flow_id,
            title="Rush",
            channel="external_written",
            sender_actor_id="actor:ext_client_a",
            recipient_actor_ids=(recipient,),
            mean_interval_minutes=1_440.0,
            scenario_brief=brief,
        )

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Probe 9: Injecting past horizon_end raises ValueError!
            with pytest.raises(ValueError, match="horizon_end"):
                director.inject_external_arrival_stimulus(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    flow=_flow(),
                    occurrence_time=T0900 + timedelta(days=30),
                    operator_or_rule="op",
                    reason="Past horizon",
                    expected_effect="Should fail",
                )

            # Commit stimulus #1 at commit_seq = seq0 + 1 (observed_seq = seq0)
            s1 = director.inject_external_arrival_stimulus(
                conn,
                company_id=cid,
                worker_epoch=1,
                flow=_flow(recipient="actor:daniel", brief="Original brief"),
                occurrence_time=T1000,
                operator_or_rule="op:v1",
                reason="Stimulus 1",
                expected_effect="Wake client A",
                command_id="p4:cmd1",
            )
            assert s1.applied and s1.commit_seq == seq0 + 1

            # Probe 3: Fork BEFORE stimulus (seq0) MUST have 0 control_interventions!
            f_before = fork_company(
                conn,
                parent_company_id=cid,
                fork_snapshot_seq=seq0,
                sim_clock=T0900,
                record_pre_fork_snapshot=False,
            )
            created.append(f_before.child_company_id)
            assert list_control_interventions(conn, company_id=f_before.child_company_id) == ()

            # Fork AT stimulus (seq0 + 1) MUST include the intervention!
            f_at = fork_company(
                conn,
                parent_company_id=cid,
                fork_snapshot_seq=s1.commit_seq,
                sim_clock=T0900,
                record_pre_fork_snapshot=False,
            )
            created.append(f_at.child_company_id)
            assert len(list_control_interventions(conn, company_id=f_at.child_company_id)) == 1

            # Timeline displays real commit_seq (seq0 + 1), NOT observed_seq (seq0)!
            tl = inspect_causal_timeline(conn, company_id=cid, entity_id="actor:daniel")
            int_entries = [e for e in tl.entries if e.entry_kind == "control_intervention"]
            assert len(int_entries) == 1
            assert int_entries[0].commit_seq == s1.commit_seq
            assert int_entries[0].details["observed_seq"] == seq0

            # Probe 4a: Stale worker_epoch=99 replaying existing command_id -> StaleEpochError!
            with pytest.raises(StaleEpochError):
                director.inject_external_arrival_stimulus(
                    conn,
                    company_id=cid,
                    worker_epoch=99,
                    flow=_flow(recipient="actor:daniel", brief="Original brief"),
                    occurrence_time=T1000,
                    operator_or_rule="op:v1",
                    reason="Stimulus 1",
                    expected_effect="Wake client A",
                    command_id="p4:cmd1",
                )

            # Probe 4b: Valid epoch=1 replaying same command_id with TAMPERED recipient or brief
            #           -> CommandConflictError!
            for bad_flow in (
                _flow(recipient="actor:helena", brief="Original brief"),
                _flow(recipient="actor:daniel", brief="TAMPERED BRIEF"),
            ):
                with pytest.raises(CommandConflictError):
                    director.inject_external_arrival_stimulus(
                        conn,
                        company_id=cid,
                        worker_epoch=1,
                        flow=bad_flow,
                        occurrence_time=T1000,
                        operator_or_rule="op:v1",
                        reason="Stimulus 1",
                        expected_effect="Wake client A",
                        command_id="p4:cmd1",
                    )

            # Probe 13: Second stimulus on SAME flow_id with default occurrence_index=1 and a
            #           distinct command_id commits cleanly (ZERO UniqueViolation)!
            s2 = director.inject_external_arrival_stimulus(
                conn,
                company_id=cid,
                worker_epoch=1,
                flow=_flow(recipient="actor:daniel", brief="Follow-up stimulus"),
                occurrence_time=T1100,
                operator_or_rule="op:v1",
                reason="Stimulus 2",
                expected_effect="Second client touchpoint",
                command_id="p13:cmd2",
            )
            assert s2.applied and s2.commit_seq == seq0 + 2
            assert s2.details["dedup_token"] != s1.details["dedup_token"]

            # Probe 8: Failing treatment_fn in create_counterfactual_ab_pair() leaks 0 orphans!
            orphan_ctrl = uuid.uuid4()
            orphan_treat = uuid.uuid4()

            def _boom(
                _d: Director, _c: psycopg.Connection[object], _tid: uuid.UUID
            ) -> InterventionResult:
                raise RuntimeError("injected treatment failure")

            with pytest.raises(RuntimeError, match="injected treatment failure"):
                director.create_counterfactual_ab_pair(
                    conn,
                    parent_company_id=cid,
                    fork_snapshot_seq=s2.commit_seq,
                    control_company_id=orphan_ctrl,
                    treatment_company_id=orphan_treat,
                    treatment_fn=_boom,
                )
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM companies WHERE company_id = ANY(%s)",
                    ([orphan_ctrl, orphan_treat],),
                )
                assert cur.fetchone() == (0,), "Failed A/B pair leaked orphan child companies!"
    finally:
        for comp_id in created:
            company_purger(comp_id)
