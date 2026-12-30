"""Offline unit tests for TC-15 BootstrapSpec, LocalClock, Load Arithmetic & 6-axis LHS."""

from __future__ import annotations

import random
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    GroupBootstrapSpec,
    OutcomeBootstrapSpec,
    RoutineBootstrapSpec,
    RoutineCadenceSpec,
    SeedEntitySpec,
    WorkScheduleSpec,
)
from pgcompany.contracts.bootstrap_sampler import (
    SamplingBounds,
    sample_enterprise_structures,
)
from pgcompany.domains import build_default_registry
from pgcompany.prompts import load_prompt_template
from pgcompany.simulation._bootstrap_validate import (
    render_actor_role_brief,
    validate_bootstrap_spec,
)
from pgcompany.simulation.arrivals import (
    render_external_arrival_prompt,
    render_notice_template,
)
from pgcompany.simulation.local_clock import ActorLocalClock
from pgcompany.simulation.work_supply import compute_company_capacity_report

T0 = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)  # Monday, Nov 2, 2026 (PST = UTC-8, Shanghai = UTC+8)


def _valid_six_plus_two_spec_dict() -> dict[str, Any]:
    """6 internal employees + 2 external clients with acyclic reporting tree."""
    return {
        "schema_version": 1,
        "org_name": "Northstar Advisory",
        "domain_pack": "knowledge_collab",
        "start_time": T0.isoformat(),
        "horizon_end": (T0 + timedelta(days=5)).isoformat(),
        "expected_internal_headcount": 6,
        "expected_external_count": 2,
        "org_holidays": ["2026-11-04"],
        "actors": [
            {
                "actor_id": "actor:helena",
                "actor_kind": "internal",
                "display_name": "Helena",
                "role_title": "Director",
                "reports_to": None,
                "capabilities": ["budget_approver", "group_admin"],
                "work_schedule": {"timezone": "UTC", "shift_start": "09:00", "shift_end": "17:00"},
            },
            {
                "actor_id": "actor:daniel",
                "actor_kind": "internal",
                "display_name": "Daniel",
                "role_title": "Account Manager",
                "reports_to": "actor:helena",
                "work_schedule": {
                    "timezone": "America/Los_Angeles",
                    "shift_start": "09:00",
                    "shift_end": "17:00",
                },
            },
            {
                "actor_id": "actor:maya",
                "actor_kind": "internal",
                "display_name": "Maya",
                "role_title": "Analyst",
                "reports_to": "actor:daniel",
                "work_schedule": {
                    "timezone": "Asia/Shanghai",
                    "shift_start": "09:00",
                    "shift_end": "17:00",
                },
            },
            {
                "actor_id": "actor:priya",
                "actor_kind": "internal",
                "display_name": "Priya",
                "role_title": "Finance",
                "reports_to": "actor:helena",
            },
            {
                "actor_id": "actor:lucas",
                "actor_kind": "internal",
                "display_name": "Lucas",
                "role_title": "Delivery",
                "reports_to": "actor:helena",
            },
            {
                "actor_id": "actor:kenji",
                "actor_kind": "internal",
                "display_name": "Kenji",
                "role_title": "Ops",
                "reports_to": "actor:lucas",
            },
            {
                "actor_id": "actor:ext_claire",
                "actor_kind": "external",
                "display_name": "Claire",
                "role_title": "Client Lead",
            },
            {
                "actor_id": "actor:ext_vendor",
                "actor_kind": "external",
                "display_name": "Marco",
                "role_title": "Supplier Rep",
            },
        ],
        "groups": [
            {
                "group_id": "space:meridian",
                "group_kind": "space",
                "display_name": "Meridian Space",
                "member_actor_ids": [
                    "actor:helena",
                    "actor:daniel",
                    "actor:maya",
                    "actor:priya",
                ],
            }
        ],
        "charter": {
            "entity_id": "doc:org_charter",
            "title": "Northstar Charter",
            "body_text": "Budget requests require Director approval.",
        },
        "outcomes": [
            {
                "obligation_id": "ob:plan_v2",
                "owner_id": "actor:maya",
                "requester_id": "actor:daniel",
                "source_entity_id": "doc:org_charter",
                "due_at": (T0 + timedelta(days=2)).isoformat(),
                "required_artifact": "doc:meridian_plan",
                "estimated_effort_minutes": 180.0,
            }
        ],
        "routines": [
            {
                "obligation_id": "ob:daily_sync",
                "owner_id": "actor:maya",
                "requester_id": "actor:daniel",
                "source_entity_id": "doc:org_charter",
                "required_artifact": "Daily plan verification",
                "cadence": {"frequency": "daily", "local_time": "10:00"},
                "estimated_effort_minutes_per_cycle": 30.0,
            }
        ],
        "arrival_flows": [
            {
                "flow_id": "flow:claire_updates",
                "title": "Client Updates",
                "channel": "external_written",
                "sender_actor_id": "actor:ext_claire",
                "recipient_actor_ids": ["actor:daniel"],
                "distribution": "fixed_interval",
                "mean_interval_minutes": 480.0,
                "first_offset_minutes": 60.0,
                "max_occurrences": 4,
                "ttl_minutes": 240.0,
                "estimated_handling_minutes": 45.0,
                "scenario_brief": "Client requests review date confirmation.",
            }
        ],
        "seed_entities": [
            {
                "entity_id": "doc:meridian_plan",
                "entity_type": "document",
                "title": "Meridian Plan",
                "body_text": "Draft v1 awaiting review date.",
                "author_actor_id": "actor:maya",
                "visibility": "group",
                "shared_with_group_ids": ["space:meridian"],
            }
        ],
    }


def test_validate_bootstrap_spec_catches_cycles_unknown_keys_headcount_and_dangling_refs() -> None:
    reg = build_default_registry()

    # Valid baseline passes cleanly
    valid = validate_bootstrap_spec(_valid_six_plus_two_spec_dict(), registry=reg)
    assert valid.is_valid is True and valid.spec is not None and valid.errors == ()

    # 1. Unknown extra key -> EXTRA_FIELD with exact path
    bad_extra = _valid_six_plus_two_spec_dict()
    bad_extra["unknown_kpi_field"] = 42
    res_extra = validate_bootstrap_spec(bad_extra, registry=reg)
    assert not res_extra.is_valid
    assert any(
        e.error_code == "EXTRA_FIELD" and e.field_path == "unknown_kpi_field"
        for e in res_extra.errors
    )

    # 2. Internal vs external headcount separation (cannot pad internal count with externals!)
    bad_hc = _valid_six_plus_two_spec_dict()
    bad_hc["expected_internal_headcount"] = 8  # 6 internal + 2 external != 8 internal!
    res_hc = validate_bootstrap_spec(bad_hc, registry=reg)
    assert not res_hc.is_valid
    assert any(e.error_code == "HEADCOUNT_MISMATCH" for e in res_hc.errors)

    # 3. 2-node reporting cycle (A -> B -> A)
    bad_cyc2 = _valid_six_plus_two_spec_dict()
    bad_cyc2["actors"][0]["reports_to"] = "actor:daniel"  # helena -> daniel -> helena!
    res_cyc2 = validate_bootstrap_spec(bad_cyc2, registry=reg)
    assert not res_cyc2.is_valid
    assert any(e.error_code == "REPORTING_CYCLE" for e in res_cyc2.errors)

    # 4. 3-node long reporting cycle (helena -> maya -> daniel -> helena)
    bad_cyc3 = _valid_six_plus_two_spec_dict()
    bad_cyc3["actors"][0]["reports_to"] = "actor:maya"
    res_cyc3 = validate_bootstrap_spec(bad_cyc3, registry=reg)
    assert not res_cyc3.is_valid
    assert any(e.error_code == "REPORTING_CYCLE" for e in res_cyc3.errors)

    # 5. Dangling references across group, seed_entity, outcome, and unknown timezone / pack
    bad_refs = _valid_six_plus_two_spec_dict()
    bad_refs["domain_pack"] = "nonexistent_pack"
    bad_refs["actors"][1]["work_schedule"]["timezone"] = "Mars/Olympus"
    bad_refs["groups"][0]["member_actor_ids"].append("actor:ghost")
    bad_refs["outcomes"][0]["source_entity_id"] = "doc:missing_source"
    res_refs = validate_bootstrap_spec(bad_refs, registry=reg)
    assert not res_refs.is_valid
    codes = {e.error_code for e in res_refs.errors}
    assert {"UNKNOWN_DOMAIN_PACK", "INVALID_TIMEZONE", "DANGLING_REFERENCE"} <= codes


def test_cross_timezone_local_clock_utc_minus_8_vs_utc_plus_8_and_holidays() -> None:
    """Acceptance #4 timezone check: PST (UTC-8) vs Shanghai (UTC+8) + org & personal holidays."""
    org_hol = (date(2026, 11, 4),)  # Wednesday holiday
    clk_la = ActorLocalClock.from_schedule(
        WorkScheduleSpec(
            timezone="America/Los_Angeles",
            shift_start="09:00",
            shift_end="17:00",
            daily_meeting_overhead_minutes=60.0,
        ),
        org_holidays=org_hol,
    )
    clk_sh = ActorLocalClock.from_schedule(
        WorkScheduleSpec(
            timezone="Asia/Shanghai",
            shift_start="09:00",
            shift_end="17:00",
            personal_days_off=(date(2026, 11, 5),),
            daily_meeting_overhead_minutes=60.0,
        ),
        org_holidays=org_hol,
    )

    # 2026-11-02 02:00 UTC == 10:00 Shanghai (in shift!) == Nov 1 18:00 LA (Sunday off-hours!)
    t_sh_morning = datetime(2026, 11, 2, 2, 0, tzinfo=UTC)
    assert clk_sh.is_working_time(t_sh_morning) is True
    assert clk_la.is_working_time(t_sh_morning) is False
    win_sh = clk_sh.current_working_window(t_sh_morning)
    assert win_sh.is_working_hours is True
    # 7 hours left = 420 min, minus prorated 7/8 * 60 = 52.5 min -> 367.5 min
    assert win_sh.remaining_work_minutes == pytest.approx(367.5)

    # 2026-11-02 18:00 UTC == 10:00 LA (PST = UTC-8, in shift!) == Nov 3 02:00 Shanghai (off!)
    t_la_morning = datetime(2026, 11, 2, 18, 0, tzinfo=UTC)
    assert clk_la.is_working_time(t_la_morning) is True
    assert clk_sh.is_working_time(t_la_morning) is False

    # Wednesday Nov 4 is an org holiday in BOTH timezones!
    assert clk_la.is_working_time(datetime(2026, 11, 4, 18, 0, tzinfo=UTC)) is False
    assert clk_sh.is_working_time(datetime(2026, 11, 4, 2, 0, tzinfo=UTC)) is False

    # Mon Nov 2 .. Fri Nov 6 (5 weekdays): LA has 4 workdays (4*420=1680 min);
    # Shanghai has 3 workdays (Wed org holiday + Thu personal off -> 3*420=1260 min).
    week_start = datetime(2026, 11, 2, 0, 0, tzinfo=UTC)
    week_end = datetime(2026, 11, 7, 12, 0, tzinfo=UTC)
    assert clk_la.available_work_minutes(week_start, week_end) == pytest.approx(1680.0)
    assert clk_sh.available_work_minutes(week_start, week_end) == pytest.approx(1260.0)

    # Daily routine at 10:00 local time skips Wed Nov 4 holiday (LA: 4 triggers; SH: 3 triggers)
    daily = RoutineCadenceSpec(frequency="daily", local_time="10:00", respect_holidays=True)
    la_occs = clk_la.iter_routine_occurrences(daily, week_start, week_end)
    sh_occs = clk_sh.iter_routine_occurrences(daily, week_start, week_end)
    assert len(la_occs) == 4
    assert len(sh_occs) == 3
    # Every LA occurrence converts to exact 18:00Z (10:00 PST = UTC-8); SH converts to 02:00Z!
    assert all(dt.hour == 18 for dt in la_occs)
    assert all(dt.hour == 2 for dt in sh_occs)


def test_capacity_load_arithmetic_detects_overloaded_and_idle_actors() -> None:
    spec = CompanyBootstrapSpec(
        org_name="Capacity Test Co",
        start_time=datetime(2026, 11, 2, 8, 0, tzinfo=UTC),
        horizon_end=datetime(2026, 11, 3, 18, 0, tzinfo=UTC),  # 2 workdays = 2 * 420 = 840 min
        expected_internal_headcount=2,
        expected_external_count=0,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:busy",
                actor_kind="internal",
                display_name="Busy",
                role_title="Lead",
            ),
            ActorBootstrapSpec(
                actor_id="actor:idle",
                actor_kind="internal",
                display_name="Idle",
                role_title="Analyst",
                reports_to="actor:busy",
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Standard charter."),
        outcomes=(
            OutcomeBootstrapSpec(
                obligation_id="ob:heavy",
                owner_id="actor:busy",
                requester_id="actor:busy",
                due_at=datetime(2026, 11, 3, 17, 0, tzinfo=UTC),
                required_artifact="doc:heavy",
                estimated_effort_minutes=1_050.0,  # 1050 / 840 = 1.25 (> 1.2 overloaded!)
            ),
        ),
        routines=(
            RoutineBootstrapSpec(
                obligation_id="ob:r1",
                owner_id="actor:busy",
                requester_id="actor:busy",
                required_artifact="Daily check",
                cadence=RoutineCadenceSpec(frequency="daily", local_time="10:00"),
                estimated_effort_minutes_per_cycle=30.0,  # +60 min -> 1110 / 840 = 1.3214
            ),
        ),
        seed_entities=(
            SeedEntitySpec(
                entity_id="doc:heavy",
                entity_type="document",
                title="Heavy",
                body_text="Placeholder",
                author_actor_id="actor:busy",
            ),
        ),
        groups=(
            GroupBootstrapSpec(
                group_id="space:all",
                group_kind="space",
                display_name="All",
                member_actor_ids=("actor:busy", "actor:idle"),
            ),
        ),
        arrival_flows=(),
    )
    report = compute_company_capacity_report(spec)
    by_actor = {e.actor_id: e for e in report.actor_entries}
    assert by_actor["actor:busy"].status == "overloaded"
    assert by_actor["actor:busy"].load_ratio > 1.2
    assert "actor:busy" in report.overloaded_actor_ids

    assert by_actor["actor:idle"].status == "idle"
    assert by_actor["actor:idle"].load_ratio == 0.0
    assert "actor:idle" in report.idle_actor_ids


def test_six_axis_lhs_enterprise_sampler_and_externalized_tc15_prompts() -> None:
    reg = build_default_registry()
    global_before = random.getstate()

    samples_a = sample_enterprise_structures(
        root_seed="curriculum-batch-1",
        count=6,
        bounds=SamplingBounds(internal_size_range=(6, 12), horizon_days=3),
    )
    samples_b = sample_enterprise_structures(
        root_seed="curriculum-batch-1",
        count=6,
        bounds=SamplingBounds(internal_size_range=(6, 12), horizon_days=3),
    )
    assert random.getstate() == global_before, "Sampler must NEVER touch global random!"
    assert [s.spec.model_dump(mode="json") for s in samples_a] == [
        s.spec.model_dump(mode="json") for s in samples_b
    ]

    # Orthogonal coverage: spans both packs, multiple visibility postures & timezone spreads
    assert {s.domain_pack for s in samples_a} == {"knowledge_collab", "software_eng"}
    assert len({s.visibility_posture for s in samples_a}) >= 2
    assert len({s.timezone_spread for s in samples_a}) >= 2
    for sample in samples_a:
        vres = validate_bootstrap_spec(sample.spec, registry=reg)
        assert vres.is_valid, f"Sample {sample.sample_index} invalid: {vres.errors}"

    # Verify new TC-15 externalized prompts load, render cleanly, and stay timestamp-free
    assert len(load_prompt_template("agents/role_work_profile").template_sha256) == 64
    assert len(load_prompt_template("agents/external_arrival_author").template_sha256) == 64

    role_text, role_sha = render_actor_role_brief(samples_a[0].spec.actors[0])
    assert len(role_sha) == 64
    assert "Authority Boundaries" in role_text
    assert "Communication & Work Conventions" in role_text

    ext_text, ext_sha = render_external_arrival_prompt(
        sender_display_name="Claire Bennett",
        sender_role_title="Client Lead",
        org_name="Northstar Advisory",
        sim_time=T0,
        flow_title="Review Reschedule",
        recipients=("actor:daniel",),
        scenario_brief="Confirm 2026-09-28 client review.",
        ttl_minutes=120.0,
    )
    assert len(ext_sha) == 64
    assert "Claire Bennett" in ext_text
    assert "120 simulated minutes" in ext_text
    assert "send_message" in ext_text


def test_lhs_sampler_true_orthogonality_across_30_samples() -> None:
    """P1-1 regression: every sampled axis must occupy its own LHS coordinate (zero reuse)."""
    samples = sample_enterprise_structures(
        root_seed="orthogonality-probe-30",
        count=30,
        bounds=SamplingBounds(
            internal_size_range=(6, 18),
            hierarchy_depth_range=(2, 4),
            external_count_range=(1, 4),
            horizon_days=3,
        ),
    )
    depth_vis_pairs = {(s.hierarchy_depth, s.visibility_posture) for s in samples}
    ext_tz_pairs = {(s.external_count, s.timezone_spread) for s in samples}

    # Previously u[1] coupled depth<->visibility (3/9 pairs) and u[2] coupled ext<->tz (6/12 pairs)
    assert len(depth_vis_pairs) >= 7, f"Axis collision on depth/visibility: {depth_vis_pairs}"
    assert len(ext_tz_pairs) >= 9, f"Axis collision on external/timezone: {ext_tz_pairs}"


def test_biweekly_routine_series_origin_no_drift_and_safe_notice_template_braces() -> None:
    """P2-1 & P1-5b regressions: pinned biweekly week parity + literal JSON braces in notices."""
    clk = ActorLocalClock.from_schedule(
        WorkScheduleSpec(timezone="UTC", shift_start="09:00", shift_end="17:00")
    )
    cadence = RoutineCadenceSpec(frequency="biweekly", local_time="10:00", weekday=0)
    origin = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)  # Monday
    day8_recovery = datetime(2026, 11, 9, 8, 0, tzinfo=UTC)  # Odd Monday
    horizon = datetime(2026, 12, 1, 17, 0, tzinfo=UTC)

    full_dates = [
        dt.date().isoformat()
        for dt in clk.iter_routine_occurrences(cadence, origin, horizon, series_origin=origin)
    ]
    assert full_dates == ["2026-11-02", "2026-11-16", "2026-11-30"]

    recovered_dates = [
        dt.date().isoformat()
        for dt in clk.iter_routine_occurrences(
            cadence, day8_recovery, horizon, series_origin=origin
        )
    ]
    assert recovered_dates == ["2026-11-16", "2026-11-30"]

    # Safe single-pass substitution: literal JSON braces & nested placeholders never raise KeyError
    rendered = render_notice_template(
        '{"svc":"billing","raw":{unmapped}} {title} (#{occurrence}): {brief}',
        {
            "title": "Outage",
            "occurrence": "3",
            "brief": '{"detail": "{title}", "code": 500}',
        },
    )
    assert rendered == (
        '{"svc":"billing","raw":{unmapped}} Outage (#3): {"detail": "{title}", "code": 500}'
    )
