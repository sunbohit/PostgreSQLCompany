"""Pure ``READ ONLY`` Five-Step Blockage Diagnostic Engine for Director (TC-18 / Chapter 11).

Deterministic, zero-LLM 5-step diagnosis hierarchy:
- **Step 1 (Feasibility)**: owner missing/departed, impossible nonexistent source, zero
  remaining working minutes before horizon, or pending approval targeting inactive approver;
- **Step 2 (Information & ACL)**: calls ``explain_visibility_gap_on_cursor()`` on both
  ``source_entity_id`` and its active ``attaches`` targets;
- **Step 3 (Capacity / Working Hours / Approval Bottleneck)**: clogged internal approval
  queue, owner remaining ``load_ratio > 1.2``, or owner off-shift / actively occupied when not
  waiting on an external counterparty;
- **Step 4 (Reasonable Wait — ZERO intervention!)**: obligation ``waiting``, unanswered
  outbound message to an ``external`` actor within grace window, or pending future long-action
  completion event (``meeting_completed`` / ``venue_action_completed``);
- **Step 5 (Actor Stall / Model Fault)**: disclosed ``missed`` decision events (``OQ-02``),
  repeated consecutive rejections, or prolonged working-time zero-progress stall.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.bootstrap import CompanyBootstrapSpec
from pgcompany.contracts.operations import (
    BlockageCategory,
    DiagnosisThresholds,
    FiveStepDiagnosisReport,
    LaunchGatePolicy,
    LaunchGateReport,
    ObligationDiagnosis,
    classify_director_phase,
)
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.operations._visibility_gap import explain_visibility_gap_on_cursor
from pgcompany.simulation.bootstrap import validate_bootstrap_spec
from pgcompany.simulation.local_clock import ActorLocalClock
from pgcompany.simulation.work_supply import compute_company_capacity_report
from pgcompany.store import _director_diag_queries, inspector_queries, readonly


def evaluate_design_launch_gate(
    raw_or_spec: CompanyBootstrapSpec | Mapping[str, Any],
    *,
    human_confirmed: bool,
    policy: LaunchGatePolicy,
    registry: DomainPackRegistry | None = None,
) -> LaunchGateReport:
    """Deterministically check spec validity, capacity load, and explicit human approval."""
    val = validate_bootstrap_spec(raw_or_spec, registry=registry)
    blocking: list[str] = []
    warnings: list[str] = []

    if policy.require_human_confirmation and not human_confirmed:
        blocking.append("Explicit human confirmation is required before launching a company.")

    if not val.is_valid or val.spec is None:
        blocking.append(f"Bootstrap spec failed validation with {len(val.errors)} error(s).")
        return LaunchGateReport(
            approved=False,
            human_confirmed=human_confirmed,
            spec_validation=val,
            capacity_report=None,
            blocking_reasons=tuple(blocking),
            warnings=tuple(warnings),
        )

    cap = compute_company_capacity_report(val.spec)
    if cap.company_load_ratio > policy.max_company_load_ratio:
        msg = (
            f"Company load_ratio={cap.company_load_ratio:.2f} exceeds "
            f"max_company_load_ratio={policy.max_company_load_ratio:.2f}."
        )
        if policy.allow_overloaded_override:
            warnings.append(msg)
        else:
            blocking.append(msg)

    n_internal = max(1, len(cap.actor_entries))
    overloaded_frac = len(cap.overloaded_actor_ids) / n_internal
    if overloaded_frac > policy.max_overloaded_actor_fraction:
        msg = (
            f"Overloaded actor fraction {overloaded_frac:.2f} "
            f"({len(cap.overloaded_actor_ids)}/{n_internal}) exceeds limit "
            f"{policy.max_overloaded_actor_fraction:.2f}."
        )
        if policy.allow_overloaded_override:
            warnings.append(msg)
        else:
            blocking.append(msg)

    return LaunchGateReport(
        approved=not blocking,
        human_confirmed=human_confirmed,
        spec_validation=val,
        capacity_report=cap,
        blocking_reasons=tuple(blocking),
        warnings=tuple(warnings),
    )


def _trailing_rejection_streak(
    actions: list[tuple[str, str, bool, datetime]],
) -> int:
    streak = 0
    for _tool, status, is_meas, _at in reversed(actions):
        if status == "rejected":
            streak += 1
        elif status in ("committed", "scheduled") and is_meas:
            break
    return streak


def _has_unanswered_external_wait(
    *,
    owner_id: str,
    since_time: datetime | None,
    as_of: datetime,
    grace_hours: float,
    outbound_by_actor: dict[str, list[tuple[str, datetime, tuple[str, ...]]]],
    latest_reply_by_pair: dict[tuple[str, str], datetime],
) -> tuple[str, datetime, tuple[str, ...]] | None:
    """Return latest outbound message still awaiting reply from its SPECIFIC external target(s)."""
    sent_list = outbound_by_actor.get(owner_id, [])
    if not sent_list:
        return None
    for msg_id, sent_at, ext_targets in reversed(sent_list):
        if since_time is not None and sent_at < since_time:
            continue
        still_waiting = tuple(
            ext_id
            for ext_id in ext_targets
            if (rep_t := latest_reply_by_pair.get((owner_id, ext_id))) is None or rep_t < sent_at
        )
        if not still_waiting:
            continue
        waited_hours = (as_of - sent_at.astimezone(UTC)).total_seconds() / 3600.0
        if waited_hours <= grace_hours:
            return msg_id, sent_at, still_waiting
    return None


def diagnose_company_blockages(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    snapshot_seq: int | None = None,
    as_of: datetime | None = None,
    thresholds: DiagnosisThresholds | None = None,
) -> FiveStepDiagnosisReport:
    """Run deterministic 5-step blockage diagnosis inside a single ``READ ONLY`` transaction."""
    th = thresholds or DiagnosisThresholds()
    if as_of is not None and as_of.tzinfo is None:
        raise ValueError("diagnose_company_blockages() requires timezone-aware as_of")

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        overview = inspector_queries.fetch_company_overview(cur, company_id=company_id)
        if overview is None:
            raise ValueError(f"Company {company_id} does not exist")
        (
            _org_name,
            _pack,
            lifecycle_state,
            _epoch,
            cur_seq,
            cur_clock,
            horizon_end,
            cfg,
        ) = overview
        eff_seq = cur_seq if snapshot_seq is None else snapshot_seq
        eff_time = (cur_clock if as_of is None else as_of).astimezone(UTC)
        director_phase = classify_director_phase(lifecycle_state)

        ws_cfg = cfg.get("work_supply", {}) if isinstance(cfg.get("work_supply"), dict) else {}
        org_holidays: list[date] = []
        if isinstance(ws_cfg.get("org_holidays"), list):
            org_holidays = [date.fromisoformat(str(d)) for d in ws_cfg["org_holidays"]]

        actors = _director_diag_queries.fetch_actors_for_diagnosis(cur, company_id=company_id)
        clocks: dict[str, ActorLocalClock] = {}
        for aid, (_akind, is_act, tz_name, ws_json, _prof) in actors.items():
            if is_act:
                clocks[aid] = ActorLocalClock.from_work_schedule_json(
                    ws_json, default_timezone=tz_name, org_holidays=org_holidays
                )

        open_obs = _director_diag_queries.fetch_active_obligations_for_diagnosis(
            cur, company_id=company_id, snapshot_seq=eff_seq, as_of=eff_time
        )
        pending_approvals = _director_diag_queries.fetch_pending_approvals_at_slice(
            cur, company_id=company_id, snapshot_seq=eff_seq, as_of=eff_time
        )
        occupied_resources = _director_diag_queries.fetch_occupied_resources_at_time(
            cur, company_id=company_id, snapshot_seq=eff_seq, at_time=eff_time
        )
        outbound_ext, latest_ext_reply_by_pair = _director_diag_queries.fetch_external_wait_signals(
            cur, company_id=company_id, snapshot_seq=eff_seq, as_of=eff_time
        )
        missed_by_actor, future_comp, actions_by_actor = (
            _director_diag_queries.fetch_queue_and_action_signals(
                cur, company_id=company_id, snapshot_seq=eff_seq, as_of=eff_time
            )
        )

        # Precompute approver backlogs & remaining effort minutes per owner
        approver_backlog: dict[str, int] = {}
        approvals_by_requester: dict[str, list[tuple[str, str | None]]] = {}
        for req_eid, req_actor, req_approver, _meta in pending_approvals:
            approvals_by_requester.setdefault(req_actor, []).append((req_eid, req_approver))
            if req_approver is not None:
                approver_backlog[req_approver] = approver_backlog.get(req_approver, 0) + 1

        remaining_effort_by_owner: dict[str, float] = {}
        for _oid, owner_id, _req, _src, _kind, _st, _due, cad, _s_avail in open_obs:
            est = cad.get("estimated_effort_minutes") if isinstance(cad, dict) else None
            mins = float(est) if isinstance(est, (int, float)) else 60.0
            remaining_effort_by_owner[owner_id] = (
                remaining_effort_by_owner.get(owner_id, 0.0) + mins
            )

        diagnoses: list[ObligationDiagnosis] = []
        step_counts: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

        for (
            ob_id,
            owner_id,
            requester_id,
            source_eid,
            ob_kind,
            ob_state,
            due_at,
            _cad,
            source_first_avail,
        ) in open_obs:
            owner_info = actors.get(owner_id)
            owner_clock = clocks.get(owner_id)
            owner_approvals = approvals_by_requester.get(owner_id, [])

            # --- Step 1: Structural Feasibility ---
            if owner_info is None or not owner_info[1]:
                step_counts[1] += 1
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="infeasible_constraints",
                        matched_step=1,
                        should_intervene=True,
                        summary=f"Owner {owner_id!r} is missing or deactivated/departed.",
                        evidence={"owner_exists": owner_info is not None, "owner_active": False},
                    )
                )
                continue

            src_gap = explain_visibility_gap_on_cursor(
                cur,
                company_id=company_id,
                principal_id=owner_id,
                entity_id=source_eid,
                snapshot_seq=eff_seq,
                as_of=eff_time,
            )
            if src_gap.reason == "NOT_FOUND":
                step_counts[1] += 1
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="infeasible_constraints",
                        matched_step=1,
                        should_intervene=True,
                        summary=f"Source entity {source_eid!r} does not exist in company.",
                        evidence={"visibility_gap": src_gap.reason},
                    )
                )
                continue

            inactive_approver = next(
                (
                    (aeid, app_id)
                    for aeid, app_id in owner_approvals
                    if app_id is not None and (app_id not in actors or not actors[app_id][1])
                ),
                None,
            )
            if inactive_approver is not None:
                step_counts[1] += 1
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="infeasible_constraints",
                        matched_step=1,
                        should_intervene=True,
                        summary=(
                            f"Pending approval {inactive_approver[0]!r} requires inactive "
                            f"approver {inactive_approver[1]!r}."
                        ),
                        evidence={
                            "pending_approval_id": inactive_approver[0],
                            "inactive_approver_id": inactive_approver[1],
                        },
                    )
                )
                continue

            rem_avail_min = (
                owner_clock.available_work_minutes(eff_time, horizon_end)
                if owner_clock is not None and horizon_end > eff_time
                else 0.0
            )
            if (
                owner_clock is not None
                and horizon_end > eff_time
                and rem_avail_min <= 0.0
                and due_at is not None
                and due_at <= horizon_end
            ):
                step_counts[1] += 1
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="infeasible_constraints",
                        matched_step=1,
                        should_intervene=True,
                        summary=(
                            f"Owner {owner_id!r} has 0 remaining working minutes before horizon."
                        ),
                        evidence={"remaining_available_minutes": rem_avail_min},
                    )
                )
                continue

            # --- Step 2: Information & ACL Gap (via explain_visibility_gap) ---
            if src_gap.reason != "VISIBLE":
                step_counts[2] += 1
                ev_map: dict[str, Any] = {
                    "blocked_entity_id": source_eid,
                    "visibility_gap": src_gap.reason,
                    "explanation": src_gap.explanation,
                }
                if src_gap.revocation_evidence is not None:
                    ev_map["revocation_kind"] = src_gap.revocation_evidence.revocation_kind
                    ev_map["revoked_group_id"] = src_gap.revocation_evidence.group_id
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="information_or_acl_gap",
                        matched_step=2,
                        should_intervene=True,
                        summary=(
                            f"Owner {owner_id!r} cannot access source {source_eid!r}: "
                            f"{src_gap.reason}."
                        ),
                        evidence=ev_map,
                    )
                )
                continue

            # Check attached source materials for ACL denial
            att_map = readonly.fetch_attachment_edges_at_slice(
                cur,
                company_id=company_id,
                src_entity_ids=(source_eid,),
                snapshot_seq=eff_seq,
                as_of=eff_time,
            )
            blocked_att_gap = None
            for att_dst, _pver in att_map.get(source_eid, ()):
                agap = explain_visibility_gap_on_cursor(
                    cur,
                    company_id=company_id,
                    principal_id=owner_id,
                    entity_id=att_dst,
                    snapshot_seq=eff_seq,
                    as_of=eff_time,
                )
                if agap.reason != "VISIBLE":
                    blocked_att_gap = agap
                    break
            if blocked_att_gap is not None:
                step_counts[2] += 1
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="information_or_acl_gap",
                        matched_step=2,
                        should_intervene=True,
                        summary=(
                            f"Owner {owner_id!r} lacks access to attachment "
                            f"{blocked_att_gap.entity_id!r}: {blocked_att_gap.reason}."
                        ),
                        evidence={
                            "blocked_entity_id": blocked_att_gap.entity_id,
                            "visibility_gap": blocked_att_gap.reason,
                            "explanation": blocked_att_gap.explanation,
                        },
                    )
                )
                continue

            # --- Step 3: True Structural Bottlenecks (Approval Backlog or Capacity Overload) ---
            clogged_approval = next(
                (
                    (aeid, app_id, approver_backlog.get(app_id, 0))
                    for aeid, app_id in owner_approvals
                    if app_id is not None
                    and approver_backlog.get(app_id, 0) >= th.approval_queue_bottleneck_count
                ),
                None,
            )
            if clogged_approval is not None:
                step_counts[3] += 1
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="capacity_or_approval_bottleneck",
                        matched_step=3,
                        should_intervene=True,
                        summary=(
                            f"Blocked on approval {clogged_approval[0]!r} queued at approver "
                            f"{clogged_approval[1]!r} (backlog={clogged_approval[2]})."
                        ),
                        evidence={
                            "pending_approval_id": clogged_approval[0],
                            "approver_id": clogged_approval[1],
                            "approver_backlog": clogged_approval[2],
                        },
                    )
                )
                continue

            rem_effort = remaining_effort_by_owner.get(owner_id, 0.0)
            rem_ratio = (rem_effort / rem_avail_min) if rem_avail_min > 0.0 else 0.0
            if rem_ratio > th.overload_ratio_threshold:
                step_counts[3] += 1
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="capacity_or_approval_bottleneck",
                        matched_step=3,
                        should_intervene=True,
                        summary=(
                            f"Owner {owner_id!r} is overloaded "
                            f"(remaining_load_ratio={rem_ratio:.2f})."
                        ),
                        evidence={
                            "remaining_load_ratio": round(rem_ratio, 3),
                        },
                    )
                )
                continue

            # --- Step 4: Reasonable Wait (External Reply / In-Flight Long Action / Normal Sleep)
            ext_wait = _has_unanswered_external_wait(
                owner_id=owner_id,
                since_time=source_first_avail,
                as_of=eff_time,
                grace_hours=th.external_wait_grace_hours,
                outbound_by_actor=outbound_ext,
                latest_reply_by_pair=latest_ext_reply_by_pair,
            )
            pending_long = [
                (ek, st)
                for ek, st in future_comp.get(owner_id, [])
                if ek in ("meeting_completed", "venue_action_completed")
            ]
            is_overdue = due_at is not None and eff_time > due_at
            is_off_shift = (
                owner_clock is not None
                and not owner_clock.current_working_window(eff_time).is_working_hours
            )
            is_occupied = owner_id in occupied_resources
            normal_pending_approval = (
                owner_approvals[0] if owner_approvals and not is_overdue else None
            )

            if (
                ob_state == "waiting"
                or ext_wait is not None
                or pending_long
                or normal_pending_approval is not None
                or (not is_overdue and (is_off_shift or is_occupied))
            ):
                step_counts[4] += 1
                w_ev: dict[str, Any] = {"obligation_state": ob_state}
                if ext_wait is not None:
                    w_ev["outbound_message_id"] = ext_wait[0]
                    w_ev["sent_at"] = ext_wait[1].isoformat()
                    w_ev["waiting_on_external"] = list(ext_wait[2])
                    w_summary = (
                        f"Reasonably waiting on external reply from {list(ext_wait[2])} "
                        f"(sent {ext_wait[0]!r}); DO NOT intervene."
                    )
                elif pending_long:
                    w_ev["pending_long_action"] = pending_long[0][0]
                    w_ev["completes_at"] = pending_long[0][1].isoformat()
                    w_summary = (
                        f"Waiting on scheduled {pending_long[0][0]} completing at "
                        f"{pending_long[0][1].isoformat()}; DO NOT intervene."
                    )
                elif normal_pending_approval is not None:
                    w_ev["pending_approval_id"] = normal_pending_approval[0]
                    w_ev["approver_id"] = normal_pending_approval[1]
                    w_summary = (
                        f"Waiting on normal single approval {normal_pending_approval[0]!r}; "
                        "DO NOT intervene."
                    )
                elif is_off_shift or is_occupied:
                    w_ev["outside_working_hours"] = is_off_shift
                    w_ev["currently_occupied"] = is_occupied
                    w_summary = (
                        f"Owner {owner_id!r} is off-shift or in a scheduled booking "
                        "(not overloaded/overdue); DO NOT intervene."
                    )
                else:
                    w_summary = (
                        f"Obligation {ob_id!r} is explicitly in 'waiting' state; DO NOT intervene."
                    )
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="reasonable_wait",
                        matched_step=4,
                        should_intervene=False,
                        summary=w_summary,
                        evidence=w_ev,
                    )
                )
                continue

            # --- Step 5: Actor Decision Stall / Loop / Model Fault ---
            actor_actions = actions_by_actor.get(owner_id, [])
            missed_cnt = missed_by_actor.get(owner_id, 0)
            rej_streak = _trailing_rejection_streak(actor_actions)
            since_start = source_first_avail.astimezone(UTC) if source_first_avail else eff_time
            recent_commits = [
                a
                for a in actor_actions
                if a[1] in ("committed", "scheduled")
                and a[2]
                and a[3].astimezone(UTC) >= since_start
            ]
            last_commit_at = max((a[3].astimezone(UTC) for a in recent_commits), default=None)
            replied_ext_times = [
                rep_t
                for _mid, sent_at, targets in outbound_ext.get(owner_id, [])
                for ext_id in targets
                if (rep_t := latest_ext_reply_by_pair.get((owner_id, ext_id))) is not None
                and rep_t >= sent_at
            ]
            ext_reply_at = max(replied_ext_times, default=None)
            idle_anchor = since_start
            if last_commit_at is not None and last_commit_at > idle_anchor:
                idle_anchor = last_commit_at
            if ext_reply_at is not None and ext_reply_at.astimezone(UTC) > idle_anchor:
                idle_anchor = ext_reply_at.astimezone(UTC)

            worked_idle_hours = (
                owner_clock.available_work_minutes(idle_anchor, eff_time) / 60.0
                if owner_clock is not None and eff_time > idle_anchor
                else 0.0
            )
            has_progress_since_anchor = last_commit_at is not None and last_commit_at >= idle_anchor
            is_overdue_idle = (
                due_at is not None
                and eff_time > due_at
                and (not recent_commits or not has_progress_since_anchor)
            )
            if (
                missed_cnt > 0
                or rej_streak >= th.stall_rejection_threshold
                or (worked_idle_hours >= th.stall_idle_hours)
                or is_overdue_idle
            ):
                step_counts[5] += 1
                diagnoses.append(
                    ObligationDiagnosis(
                        obligation_id=ob_id,
                        owner_id=owner_id,
                        requester_id=requester_id,
                        source_entity_id=source_eid,
                        obligation_kind=ob_kind,
                        state=ob_state,
                        due_at=due_at,
                        category="actor_stall_or_model_fault",
                        matched_step=5,
                        should_intervene=True,
                        summary=(
                            f"Owner {owner_id!r} appears stalled or hit model faults "
                            f"(missed_events={missed_cnt}, rejection_streak={rej_streak}, "
                            f"idle_work_hours={worked_idle_hours:.1f})."
                        ),
                        evidence={
                            "missed_decision_events": missed_cnt,
                            "consecutive_rejections": rej_streak,
                            "idle_working_hours": round(worked_idle_hours, 2),
                            "overdue_without_progress": is_overdue_idle,
                        },
                    )
                )
                continue

            # Healthy active work in progress
            diagnoses.append(
                ObligationDiagnosis(
                    obligation_id=ob_id,
                    owner_id=owner_id,
                    requester_id=requester_id,
                    source_entity_id=source_eid,
                    obligation_kind=ob_kind,
                    state=ob_state,
                    due_at=due_at,
                    category="healthy",
                    matched_step=None,
                    should_intervene=False,
                    summary=f"Obligation {ob_id!r} is progressing normally.",
                )
            )

    # Aggregate overall verdict strictly honoring Step 4 (reasonable_wait -> ZERO intervention!)
    priority_order: tuple[tuple[int, BlockageCategory], ...] = (
        (1, "infeasible_constraints"),
        (2, "information_or_acl_gap"),
        (3, "capacity_or_approval_bottleneck"),
        (5, "actor_stall_or_model_fault"),
    )
    overall: BlockageCategory = "healthy"
    for step_num, cat in priority_order:
        if step_counts[step_num] > 0:
            overall = cat
            break
    if overall == "healthy" and step_counts[4] > 0:
        overall = "reasonable_wait"
    should_intervene = any(d.should_intervene for d in diagnoses)

    recs: list[str] = []
    if step_counts[1] > 0:
        recs.append("Resolve structural infeasibility via approved continuation/fork.")
    if step_counts[2] > 0:
        recs.append(
            "Inspect ACL/visibility gaps via explain_visibility_gap(); do not leak secrets."
        )
    if step_counts[3] > 0:
        recs.append("Consider authorized supply control (backup approver or shift capacity).")
    if step_counts[5] > 0:
        recs.append("Check LLM provider health or apply bounded selection-weight nudge.")

    return FiveStepDiagnosisReport(
        company_id=company_id,
        lifecycle_state=lifecycle_state,
        director_phase=director_phase,
        snapshot_seq=eff_seq,
        sim_clock=eff_time,
        overall_category=overall,
        should_intervene=should_intervene,
        step_counts=step_counts,
        obligation_diagnoses=tuple(diagnoses),
        recommended_interventions=tuple(recs),
    )


__all__ = ["diagnose_company_blockages", "evaluate_design_launch_gate"]
