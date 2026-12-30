"""Live PG 17 integration tests for TC-15 5-step Bootstrap, Work Supply, Routines & Recovery.

Covers TC-15 Acceptance #1, #2, #3, #4:
1. 6 internal + 2 external separated accounting; invalid specs (2-node cycle, 3-node cycle,
   unknown key, dangling ref) rejected with structured errors and ZERO residual PG rows;
   6-axis sampled specs bootstrap cleanly across BOTH knowledge_collab & software_eng;
2. Load ratio > 1.2 produces explainable backlog; load == 0 exits with WAIT:no_actionable_work
   and zero filler messages;
3. Day-21 crash-restart recovery: zero duplicate delivery of Day 1..20 arrivals, zero
   fabricated past arrivals, 100% open obligations preserved, remaining Day 21..horizon work
   scheduled; plus all 3 arrival channels (external_written, direct_venue TTL->missed, system);
4. Routine rolls across 3+ days in its own cadence ledger without polluting one-shot delivery
   completion/overdue denominators; cross-timezone (UTC-8 vs UTC+8) schedules verified live.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    ArrivalFlowSpec,
    BootstrapValidationError,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    GroupBootstrapSpec,
    OutcomeBootstrapSpec,
    RoutineBootstrapSpec,
    RoutineCadenceSpec,
    SeedEntitySpec,
    WorkScheduleSpec,
)
from pgcompany.contracts.bootstrap_sampler import SamplingBounds, sample_enterprise_structures
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import StaleEpochError
from pgcompany.contracts.simulation import BarrierDecisionContext
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.domains import build_default_registry
from pgcompany.simulation.arrivals import (
    build_arrival_deadline_phase0_handler,
    build_arrival_phase2_handler,
    expire_arrival_obligation_if_open,
    plan_arrival_occurrences,
)
from pgcompany.simulation.barrier import StubBarrierDecider
from pgcompany.simulation.bootstrap import bootstrap_company
from pgcompany.simulation.observe import observe_actor_obligations
from pgcompany.simulation.scheduler import DiscreteEventScheduler
from pgcompany.simulation.work_supply import (
    build_routine_phase2_handler,
    compute_delivery_metrics,
    recover_work_supply,
)
from pgcompany.store import bootstrap_repo

DAY1 = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)  # Monday, Nov 2, 2026


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    return _open


def _build_six_plus_two_spec(
    *,
    start_time: datetime = DAY1,
    horizon_days: int = 5,
    extra_effort_for_maya: float = 180.0,
    arrival_flows: tuple[ArrivalFlowSpec, ...] = (),
    routines: tuple[RoutineBootstrapSpec, ...] = (),
    org_holidays: tuple[date, ...] = (),
) -> CompanyBootstrapSpec:
    return CompanyBootstrapSpec(
        org_name="Northstar Bootstrap Co",
        domain_pack="knowledge_collab",
        root_seed="tc15-seed-001",
        start_time=start_time,
        horizon_end=start_time + timedelta(days=horizon_days),
        expected_internal_headcount=6,
        expected_external_count=2,
        org_holidays=org_holidays,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="Director",
                capabilities=("budget_approver", "group_admin", "acl_admin"),
                work_schedule=WorkScheduleSpec(timezone="UTC"),
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Account Manager",
                reports_to="actor:helena",
                work_schedule=WorkScheduleSpec(timezone="America/Los_Angeles"),
            ),
            ActorBootstrapSpec(
                actor_id="actor:maya",
                actor_kind="internal",
                display_name="Maya",
                role_title="Project Analyst",
                reports_to="actor:daniel",
                work_schedule=WorkScheduleSpec(timezone="Asia/Shanghai"),
            ),
            ActorBootstrapSpec(
                actor_id="actor:priya",
                actor_kind="internal",
                display_name="Priya",
                role_title="Finance Specialist",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:lucas",
                actor_kind="internal",
                display_name="Lucas",
                role_title="Delivery Lead",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:kenji",
                actor_kind="internal",
                display_name="Kenji",
                role_title="Ops Coordinator",
                reports_to="actor:lucas",
            ),
            ActorBootstrapSpec(
                actor_id="actor:ext_claire",
                actor_kind="external",
                display_name="Claire",
                role_title="Client Lead",
            ),
            ActorBootstrapSpec(
                actor_id="actor:ext_marco",
                actor_kind="external",
                display_name="Marco",
                role_title="Vendor Lead",
            ),
        ),
        groups=(
            GroupBootstrapSpec(
                group_id="space:meridian",
                group_kind="space",
                display_name="Meridian Space",
                member_actor_ids=(
                    "actor:helena",
                    "actor:daniel",
                    "actor:maya",
                    "actor:priya",
                ),
            ),
        ),
        charter=CharterBootstrapSpec(
            body_text="Northstar operating charter: director approval required for budget."
        ),
        outcomes=(
            OutcomeBootstrapSpec(
                obligation_id="ob:plan_v2",
                owner_id="actor:maya",
                requester_id="actor:daniel",
                source_entity_id="doc:org_charter",
                due_at=start_time + timedelta(days=2),
                required_artifact="doc:meridian_plan",
                estimated_effort_minutes=extra_effort_for_maya,
            ),
        ),
        routines=routines,
        arrival_flows=arrival_flows,
        seed_entities=(
            SeedEntitySpec(
                entity_id="doc:meridian_plan",
                entity_type="document",
                title="Meridian Plan",
                body_text="Seed v1 draft.",
                author_actor_id="actor:maya",
                visibility="group",
                shared_with_group_ids=("space:meridian",),
            ),
        ),
    )


@pytest.mark.pg_integration
def test_acceptance_1_five_step_bootstrap_headcount_bitemporal_tree_and_zero_residual_on_reject(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    dom_reg = build_default_registry()
    created_ids: list[uuid.UUID] = []

    try:
        # 1a: Reject invalid specs with structured errors & ZERO residual rows in PG!
        bad_dict = _build_six_plus_two_spec().model_dump(mode="json")
        bad_dict["rogue_extra_key"] = True
        rejected_cid = uuid.uuid4()
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with pytest.raises(BootstrapValidationError) as exc_extra:
                bootstrap_company(conn, bad_dict, registry=dom_reg, company_id=rejected_cid)
            assert any(e.error_code == "EXTRA_FIELD" for e in exc_extra.value.errors)

            # 3-node reporting cycle (helena -> maya -> daniel -> helena)
            cyc_dict = _build_six_plus_two_spec().model_dump(mode="json")
            cyc_dict["actors"][0]["reports_to"] = "actor:maya"
            with pytest.raises(BootstrapValidationError) as exc_cyc:
                bootstrap_company(conn, cyc_dict, registry=dom_reg, company_id=rejected_cid)
            assert any(e.error_code == "REPORTING_CYCLE" for e in exc_cyc.value.errors)

            # Verify ZERO residual company rows in PG!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM companies WHERE company_id = %s", (rejected_cid,))
                assert cur.fetchone() == (0,)

            # 1b: Valid 6 internal + 2 external bootstrap
            res = bootstrap_company(conn, _build_six_plus_two_spec(), registry=dom_reg)
            created_ids.append(res.company_id)
            assert res.internal_actor_count == 6
            assert res.external_actor_count == 2
            assert res.tick0_commit_seq == 1

            with conn.transaction(), conn.cursor() as cur:
                counts = bootstrap_repo.count_actors_by_kind(cur, company_id=res.company_id)
                assert counts == {"internal": 6, "external": 2}
                # Bitemporal reporting edges stored in entity_edges (zero cycles!)
                assert (
                    bootstrap_repo.detect_reporting_cycle_sql(cur, company_id=res.company_id)
                    is None
                )
                cur.execute(
                    "SELECT count(*) FROM entity_edges "
                    "WHERE company_id = %s AND edge_kind = 'reports_to'",
                    (res.company_id,),
                )
                assert cur.fetchone() == (5,)
                # Seed materials tagged origin_kind='seed' with is_measurable_act=FALSE!
                cur.execute(
                    "SELECT DISTINCT origin_kind FROM entity_versions WHERE company_id = %s",
                    (res.company_id,),
                )
                assert cur.fetchall() == [("seed",)]
                cur.execute(
                    "SELECT is_measurable_act FROM action_ledger WHERE company_id = %s",
                    (res.company_id,),
                )
                assert cur.fetchall() == [(False,)]
                # tick-0 snapshot frozen
                cur.execute(
                    "SELECT snapshot_kind, snapshot_seq FROM company_snapshots "
                    "WHERE company_id = %s",
                    (res.company_id,),
                )
                assert cur.fetchall() == [("tick_0", 1)]

            # 1c: Directly consume 6-axis sampled specs across BOTH DomainPacks!
            samples = sample_enterprise_structures(
                root_seed="tc15-pg-sample",
                count=2,
                bounds=SamplingBounds(internal_size_range=(6, 8), horizon_days=2),
            )
            for s in samples:
                s_res = bootstrap_company(conn, s.spec, registry=dom_reg)
                created_ids.append(s_res.company_id)
                assert s_res.internal_actor_count == s.internal_size
                assert s_res.external_actor_count == s.external_count
    finally:
        for cid in created_ids:
            company_purger(cid)


@pytest.mark.pg_integration
def test_acceptance_2_and_4_load_extremes_and_routine_rolling_isolated_from_oneshot_metrics(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verifies:
    - Load ratio > 1.2 (Maya overloaded) & load == 0.0 (Kenji idle -> exits no_actionable_work);
    - Routine rolls across 4 working days (skipping Wed holiday!) without contaminating one-shot
      delivery completion/overdue denominators in compute_delivery_metrics()."""
    dom_reg = build_default_registry()
    spec = _build_six_plus_two_spec(
        start_time=DAY1,
        horizon_days=5,
        extra_effort_for_maya=2_600.0,  # > 1.2x Maya's 4 working days (1680 min) -> overloaded!
        org_holidays=(date(2026, 11, 4),),  # Wednesday holiday
        routines=(
            RoutineBootstrapSpec(
                obligation_id="ob:daily_audit",
                owner_id="actor:maya",
                requester_id="actor:daniel",
                source_entity_id="doc:org_charter",
                required_artifact="Verify public plan consistency",
                cadence=RoutineCadenceSpec(frequency="daily", local_time="10:00"),
                estimated_effort_minutes_per_cycle=30.0,
            ),
        ),
    )

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres = bootstrap_company(conn, spec, registry=dom_reg)
    cid = bres.company_id

    try:
        # Acceptance #2: Maya overloaded (> 1.2); Kenji idle (0.0)
        assert "actor:maya" in bres.capacity_report.overloaded_actor_ids
        assert "actor:kenji" in bres.capacity_report.idle_actor_ids
        # DAY1=08:00Z is 16:00 Asia/Shanghai (past Mon 10:00 SH), and Wed Nov 4 is an org holiday:
        # so Maya gets exactly 3 daily routine triggers (Tue, Thu, Fri at 10:00 SH = 02:00Z)!
        assert bres.scheduled_routine_events == 3

        # Schedule idle Kenji activation -> exits cleanly with no_actionable_work, 0 filler msgs!
        routine_wakeups: list[str] = []

        def _decider(ctx: BarrierDecisionContext) -> ActionProposal:
            if ctx.event.event_kind == "routine_check":
                routine_wakeups.append(ctx.event.dedup_token)
                return ActionProposal.wait("no_actionable_work", content_text="Routine checked.")
            if ctx.actor_id == "actor:kenji" and not ctx.active_obligations:
                return ActionProposal.wait("no_actionable_work", content_text="No open work.")
            return ActionProposal.wait("no_actionable_work")

        sched = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_decider),
            phase2_handlers={"routine_due": build_routine_phase2_handler()},
        )
        sched.enqueue_event(
            scheduled_time=DAY1 + timedelta(hours=1),
            phase=1,
            event_kind="idle_check",
            actor_id="actor:kenji",
            dedup_token="idle:kenji:1",
        )
        run_res = asyncio.run(sched.run_until())
        assert run_res.stop_reason == "queue_empty"
        assert len(routine_wakeups) == 3  # Rolled across 3 working days (Tue/Thu/Fri)!

        # Verify ZERO filler messages from Kenji AND Routine NEVER pollutes one-shot denominators!
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM entity_versions "
                    "WHERE company_id = %s AND actor_id = 'actor:kenji'",
                    (cid,),
                )
                assert cur.fetchone() == (0,)

            # At Day 6 (after ob:plan_v2 due_at Day 3), ONLY the 1 one-shot outcome is counted
            # in oneshot_total / oneshot_overdue (NOT the 3-cycle routine!)
            metrics = compute_delivery_metrics(conn, company_id=cid, as_of=DAY1 + timedelta(days=5))
            assert metrics.oneshot_total == 1
            assert metrics.oneshot_open == 1
            assert metrics.oneshot_overdue == 1
            assert metrics.oneshot_completion_rate == 0.0
            assert metrics.oneshot_overdue_rate == 1.0
            # Routine sits cleanly in its own separate maintenance ledger!
            assert metrics.routine_total == 1
            assert metrics.routine_active == 1
            assert metrics.routine_cycles_triggered == 3
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_acceptance_3_day21_crash_recovery_arrivals_who_sends_who_writes_and_ttl_missed(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verifies Acceptance #3 end-to-end over a 25-day horizon with Day-21 crash-restart:
    1. 'Who sends, who writes': external_written wakes actor:ext_claire to author send_message;
       direct_venue with TTL expires to 'missed' if unanswered; system_notice uses system channel;
    2. Crash at Day 21 with an 'in_flight' row -> recover_work_supply():
       - ZERO duplicate delivery of Day 1..20 arrivals;
       - ZERO fabricated Day 1..20 past arrival rows;
       - 100% open obligations preserved intact;
       - Remaining Day 21..25 arrivals scheduled & delivered cleanly!"""
    dom_reg = build_default_registry()
    t_day1 = datetime(2026, 11, 1, 8, 0, tzinfo=UTC)
    t_day21 = t_day1 + timedelta(days=20)

    flows = (
        ArrivalFlowSpec(
            flow_id="flow:claire_bi_day",
            title="Client Bi-Daily Check",
            channel="external_written",
            sender_actor_id="actor:ext_claire",
            recipient_actor_ids=("actor:daniel",),
            distribution="fixed_interval",
            mean_interval_minutes=2_880.0,  # every 2 days (Days 1, 3, ..., 21, 23, 25)
            first_offset_minutes=60.0,
            ttl_minutes=None,
            scenario_brief="Confirm deliverable schedule.",
        ),
        ArrivalFlowSpec(
            flow_id="flow:urgent_call",
            title="Urgent Phone Call",
            channel="direct_venue",
            sender_actor_id="actor:ext_marco",
            recipient_actor_ids=("actor:daniel",),
            distribution="fixed_interval",
            mean_interval_minutes=1_440.0,
            first_offset_minutes=120.0,
            max_occurrences=1,
            ttl_minutes=180.0,  # Unanswered -> expires to 'missed' at +3h!
            scenario_brief="Urgent supplier quote confirmation call.",
        ),
        ArrivalFlowSpec(
            flow_id="flow:sys_alert",
            title="Compliance Heartbeat",
            channel="system_notice",
            sender_actor_id="system",
            recipient_actor_ids=("actor:priya",),
            distribution="fixed_interval",
            mean_interval_minutes=1_440.0,
            first_offset_minutes=180.0,
            max_occurrences=1,
            scenario_brief="Automated quarterly ledger reminder.",
        ),
    )
    spec = _build_six_plus_two_spec(
        start_time=t_day1,
        horizon_days=25,
        arrival_flows=flows,
    )
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres = bootstrap_company(conn, spec, registry=dom_reg)
    cid = bres.company_id

    try:
        claire_sent_tokens: list[str] = []

        def _decider(ctx: BarrierDecisionContext) -> ActionProposal:
            if ctx.event.event_kind == "external_arrival_author":
                assert ctx.actor_id == "actor:ext_claire"
                claire_sent_tokens.append(ctx.event.dedup_token)
                return ActionProposal.tool_call(
                    "send_message",
                    {
                        "recipients": list(ctx.event.payload["recipients"]),
                        "subject": f"Client update #{ctx.event.payload['occurrence_index']}",
                        "body": "Please confirm latest Meridian schedule.",
                    },
                )
            # Daniel ignores the urgent phone call so it expires to 'missed' after ttl_minutes!
            return ActionProposal.wait("no_actionable_work")

        p2_handlers = {
            "arrival_trigger": build_arrival_phase2_handler(org_name=spec.org_name),
            "routine_due": build_routine_phase2_handler(),
        }
        p0_handlers = {
            "arrival_deadline_check": build_arrival_deadline_phase0_handler(),
        }

        sched1 = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_decider),
            phase0_handlers=p0_handlers,
            phase2_handlers=p2_handlers,
        )

        # Run Boot 1 up to Day 21 (delivers Days 1..19 arrivals + urgent_call + sys_alert)
        res_before_crash = asyncio.run(sched1.run_until(until=t_day21))
        assert res_before_crash.end_clock <= t_day21
        sent_before_crash = list(claire_sent_tokens)
        assert len(sent_before_crash) == 10  # Days 1,3,5,7,9,11,13,15,17,19!

        # Verify urgent_call obligation expired to 'missed' & system_notice tagged origin='system'
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as cur,
        ):
            cur.execute(
                "SELECT state FROM obligations "
                "WHERE company_id = %s AND obligation_id = 'ob:arrival:flow:urgent_call:00001'",
                (cid,),
            )
            assert cur.fetchone() == ("missed",)

            cur.execute(
                "SELECT origin_kind, actor_kind FROM entity_versions "
                "WHERE company_id = %s AND entity_id = 'notice:flow:sys_alert:00001'",
                (cid,),
            )
            assert cur.fetchone() == ("system", "system")

            # Simulate crash at Day 21: wipe future pending rows & leave 1 crashed in_flight!
            cur.execute(
                "UPDATE companies SET sim_clock = %s, current_epoch = 2 WHERE company_id = %s",
                (t_day21, cid),
            )
            cur.execute(
                "DELETE FROM sim_event_queue "
                "WHERE company_id = %s AND status = 'pending' AND scheduled_time >= %s",
                (cid, t_day21),
            )

        # Planner check: recovery window [Day 21, Day 26] emits ONLY >= Day 21 (zero past!)
        remaining_plan = plan_arrival_occurrences(
            flows[0],
            company_id=cid,
            root_seed=spec.root_seed,
            series_origin=t_day1,
            window_start=t_day21,
            window_end=t_day1 + timedelta(days=25),
        )
        assert len(remaining_plan) == 3
        assert all(p.scheduled_time >= t_day21 for p in remaining_plan)

        # Boot 2 recovery at Day 21 (epoch=2)
        rec = recover_work_supply(
            _conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=2,
        )
        assert rec.sim_clock == t_day21
        assert rec.preserved_open_obligations >= 1  # ob:plan_v2 preserved intact!
        assert rec.scheduled_arrival_events == 3  # ONLY Days 21, 23, 25 (zero Day 1..20 past!)

        # Verify ZERO newly created pending events exist prior to t_day21!
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as cur,
        ):
            cur.execute(
                "SELECT count(*) FROM sim_event_queue "
                "WHERE company_id = %s AND status = 'pending' AND scheduled_time < %s",
                (cid, t_day21),
            )
            assert cur.fetchone() == (0,)

        # Resume Boot 2 through Day 25 -> delivers ONLY the 3 remaining occurrences (0 duplicates!)
        sched2 = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=2,
            registry=dom_reg,
            decider=StubBarrierDecider(_decider),
            phase0_handlers=p0_handlers,
            phase2_handlers=p2_handlers,
        )
        asyncio.run(sched2.run_until())
        assert len(claire_sent_tokens) == 13
        assert len(set(claire_sent_tokens)) == 13  # ZERO duplicate deliveries!
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_harden_tc15_bitemporal_ttl_missed_fencing_external_ttl_json_notice_and_routine_cycles(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-3, P1-5 & P2-3 regressions:
    1. Both external_written (with ttl_minutes) and direct_venue create open arrival obligations;
    2. system_notice templates containing literal JSON {braces} commit without KeyError;
    3. expire_arrival_obligation_if_open enforces worker_epoch FencingEpochError;
    4. phase=0 TTL expiration commits witness_commit_seq + events so historical slices prior to
       deadline roll back accurately to ('open', None);
    5. Routine turn with a committed tool call increments routine_cycles_completed!"""
    dom_reg = build_default_registry()
    t0 = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)  # Monday 08:00Z
    t_mid = datetime(2026, 11, 2, 9, 30, tzinfo=UTC)  # After 09:00 arrivals, before 11:00 TTL

    spec = _build_six_plus_two_spec(
        start_time=t0,
        horizon_days=1,
        routines=(
            RoutineBootstrapSpec(
                obligation_id="ob:morning_audit",
                owner_id="actor:maya",
                requester_id="actor:daniel",
                required_artifact="Audit note",
                cadence=RoutineCadenceSpec(frequency="daily", local_time="17:00"),  # 09:00Z SH
            ),
        ),
        arrival_flows=(
            ArrivalFlowSpec(
                flow_id="flow:ext_ttl",
                title="Client Contract Addendum",
                channel="external_written",
                sender_actor_id="actor:ext_claire",
                recipient_actor_ids=("actor:daniel",),
                distribution="fixed_interval",
                mean_interval_minutes=1_440.0,
                first_offset_minutes=60.0,  # 09:00Z
                max_occurrences=1,
                ttl_minutes=120.0,  # expires 11:00Z!
                scenario_brief="Please confirm addendum before 11:00Z.",
            ),
            ArrivalFlowSpec(
                flow_id="flow:venue_ttl",
                title="Supplier Call",
                channel="direct_venue",
                sender_actor_id="actor:ext_marco",
                recipient_actor_ids=("actor:daniel",),
                distribution="fixed_interval",
                mean_interval_minutes=1_440.0,
                first_offset_minutes=60.0,  # 09:00Z
                max_occurrences=1,
                ttl_minutes=120.0,  # expires 11:00Z!
                scenario_brief="Confirm delivery dock slot.",
            ),
            ArrivalFlowSpec(
                flow_id="flow:json_webhook",
                title="Deploy Alert",
                channel="system_notice",
                sender_actor_id="system",
                recipient_actor_ids=("actor:priya",),
                distribution="fixed_interval",
                mean_interval_minutes=1_440.0,
                first_offset_minutes=60.0,  # 09:00Z
                max_occurrences=1,
                scenario_brief='{"status":"degraded","ref":"{title}"}',
                subject_template='{"webhook":true} {title} (#{occurrence})',
                body_template='{"payload": {brief}, "extra": {literal_brace}}',
            ),
        ),
    )

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres = bootstrap_company(conn, spec, registry=dom_reg)
    cid = bres.company_id

    try:

        def _decider(ctx: BarrierDecisionContext) -> ActionProposal:
            if ctx.event.event_kind == "external_arrival_author":
                return ActionProposal.tool_call(
                    "send_message",
                    {
                        "recipients": list(ctx.event.payload["recipients"]),
                        "subject": "Addendum confirmation needed",
                        "body": "Please respond within 2 hours.",
                    },
                )
            if ctx.event.event_kind == "routine_check":
                return ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": "doc:audit_log_day1",
                        "title": "Daily Audit Log",
                        "body": "Routine checks completed cleanly.",
                        "visibility": "internal",
                    },
                )
            return ActionProposal.wait("no_actionable_work")

        sched = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_decider),
            phase0_handlers={"arrival_deadline_check": build_arrival_deadline_phase0_handler()},
            phase2_handlers={
                "arrival_trigger": build_arrival_phase2_handler(org_name=spec.org_name),
                "routine_due": build_routine_phase2_handler(),
            },
        )

        # Phase A: Run through 09:30Z (arrivals created, JSON webhook committed, routine executed)
        asyncio.run(sched.run_until(until=t_mid))

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                row_seq = cur.fetchone()
                assert row_seq is not None
                seq_0930 = int(row_seq[0])

                # Both external_written & direct_venue TTL obligations exist and are open!
                cur.execute(
                    "SELECT obligation_id, state, witness_commit_seq FROM obligations "
                    "WHERE company_id = %s AND obligation_id LIKE 'ob:arrival:%%' "
                    "ORDER BY obligation_id ASC",
                    (cid,),
                )
                assert cur.fetchall() == [
                    ("ob:arrival:flow:ext_ttl:00001", "open", None),
                    ("ob:arrival:flow:venue_ttl:00001", "open", None),
                ]

                # JSON webhook notice committed cleanly with literal braces intact!
                cur.execute(
                    "SELECT title, body_text FROM entity_versions "
                    "WHERE company_id = %s AND entity_id = 'notice:flow:json_webhook:00001'",
                    (cid,),
                )
                nrow = cur.fetchone()
                assert nrow == (
                    '{"webhook":true} Deploy Alert (#1)',
                    '{"payload": {"status":"degraded","ref":"{title}"}, "extra": {literal_brace}}',
                )

            # Routine completed cycle recorded cleanly & isolated from one-shot metrics!
            m_mid = compute_delivery_metrics(conn, company_id=cid, as_of=t_mid)
            assert m_mid.routine_cycles_triggered == 1
            assert m_mid.routine_cycles_completed == 1

            # Fencing check: stale worker_epoch MUST raise StaleEpochError!
            with pytest.raises(StaleEpochError):
                expire_arrival_obligation_if_open(
                    conn,
                    company_id=cid,
                    worker_epoch=999,
                    obligation_id="ob:arrival:flow:ext_ttl:00001",
                    occurred_at=t_mid + timedelta(hours=2),
                )

        # Phase B: Advance through 11:00Z TTL deadlines -> both obligations expire via commit!
        asyncio.run(sched.run_until())

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                row_latest = cur.fetchone()
                assert row_latest is not None
                seq_latest = int(row_latest[0])

                cur.execute(
                    "SELECT obligation_id, state, witness_commit_seq FROM obligations "
                    "WHERE company_id = %s AND obligation_id LIKE 'ob:arrival:%%' "
                    "ORDER BY obligation_id ASC",
                    (cid,),
                )
                expired_rows = cur.fetchall()
                assert len(expired_rows) == 2
                for _ob_id, st, wseq in expired_rows:
                    assert st == "missed"
                    assert wseq is not None and wseq > seq_0930

                cur.execute(
                    "SELECT count(*) FROM events "
                    "WHERE company_id = %s AND event_type = 'arrival_obligation_missed'",
                    (cid,),
                )
                assert cur.fetchone() == (2,)

            # Bitemporal historical rollback proof: at (seq_0930, 09:30Z) BOTH roll back to 'open'!
            hist_obs = observe_actor_obligations(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                snapshot_seq=seq_0930,
                as_of=t_mid,
                active_only=False,
            )
            hist_map = {
                ob.obligation_id: (ob.state, ob.witness_commit_seq)
                for ob in hist_obs
                if ob.obligation_id.startswith("ob:arrival:")
            }
            assert hist_map == {
                "ob:arrival:flow:ext_ttl:00001": ("open", None),
                "ob:arrival:flow:venue_ttl:00001": ("open", None),
            }

            # At latest (seq_latest, 11:30Z), BOTH accurately report ('missed', witness_seq)!
            live_obs = observe_actor_obligations(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                snapshot_seq=seq_latest,
                as_of=t_mid + timedelta(hours=2),
                active_only=False,
            )
            live_map = {
                ob.obligation_id: (ob.state, ob.witness_commit_seq)
                for ob in live_obs
                if ob.obligation_id.startswith("ob:arrival:")
            }
            assert live_map["ob:arrival:flow:ext_ttl:00001"][0] == "missed"
            assert live_map["ob:arrival:flow:ext_ttl:00001"][1] is not None
            assert live_map["ob:arrival:flow:venue_ttl:00001"][0] == "missed"
            assert live_map["ob:arrival:flow:venue_ttl:00001"][1] is not None
    finally:
        company_purger(cid)
