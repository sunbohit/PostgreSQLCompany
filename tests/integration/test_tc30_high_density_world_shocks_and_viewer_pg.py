"""Live PG 17 acceptance tests for TC-30: Work-Burst, 5 Shocks, Auto Memory & Story Viewer."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    ObligationWrite,
)
from pgcompany.contracts.shocks import (
    ActorDepartureShockSpec,
    BusinessShockSchedule,
    ExternalCallbackConfig,
    ExternalReversalShockSpec,
    GroupRevocationShockSpec,
    MemoryDistillationConfig,
    QuotaTighteningShockSpec,
    RichArtifactShockSpec,
    WorkBurstConfig,
)
from pgcompany.contracts.simulation import PHASE_DECISION, BarrierDecisionContext
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor
from pgcompany.domains import build_default_registry
from pgcompany.evaluation.health_report import generate_company_health_report
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.operations.story_viewer import export_company_story_html
from pgcompany.simulation._barrier_deciders import StubBarrierDecider
from pgcompany.simulation.facade import arun_company_simulation, create_company
from pgcompany.simulation.observe import observe
from pgcompany.simulation.scheduler import DiscreteEventScheduler
from pgcompany.store import bootstrap_repo, sim_queue_repo
from pgcompany.store.snapshot_fork import fork_company

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10) as conn:
            yield conn

    return _open


def test_tc30_15_actor_7_day_high_density_world_shocks_fork_and_story_viewer(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Full TC-30 end-to-end live PG 17 acceptance covering:
    1. 15-internal + 2-external actor x 7-day company with all 5 Business Shock classes,
       Work-Burst self-continuation (including workload-minute offset & <10m window_exhausted),
       External Promises Callback, and $0 post-barrier actor_memories distillation:
       entity_versions>=100, multiversion>=5 (incl. v1->v2->v3), dynamic revocations>=2,
       departed>=1 (0 @internal residue), long_docs>=3, invalidated_memories>=1,
       external committed replies>=1, and direct TC-24 pass (S1-S5==0, R1-R5 ok, 0 PATHO-04/07).
    2. Departed-actor evaluation contract (is_active=False write session refused; pre/post
       bitemporal observe() and successor handoff work cleanly) + historical fork_company()
       zero future shock leak + authentic events/command_receipts trails.
    3. Zero-build white-box HTML Story Viewer: anti-whitewashing top panels (rejected calls,
       missed items, TC-24 red flags), dual-actor observe() diff, multi-version unified diffs,
       rollouts.jsonl failed-step locator, strict XSS escaping, zero CDN, and slicing caps.
    """
    asyncio.run(_run_tc30_e2e_acceptance(db_cfg, company_purger, tmp_path))


async def _run_tc30_e2e_acceptance(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    created_ids: list[uuid.UUID] = []
    reg = build_default_registry()
    factory = _conn_factory(db_cfg.direct_dsn)
    t_start = datetime(2026, 10, 12, 9, 0, tzinfo=UTC)  # Monday 09:00 UTC

    try:
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=15,
                external_actors=2,
                days=7,
                seed="tc30-15x7-high-density",
                visibility_posture="need_to_know",
                split_tag="train",
                start_time=t_start,
                registry=reg,
            )
            cid = boot.company_id
            created_ids.append(cid)

            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT actor_id, actor_kind
                      FROM actors
                     WHERE company_id = %s
                     ORDER BY actor_kind ASC, actor_id ASC
                    """,
                    (cid,),
                )
                all_actors = [(str(r[0]), str(r[1])) for r in cur.fetchall()]
                cur.execute(
                    """
                    SELECT src_entity_id, dst_entity_id
                      FROM entity_edges
                     WHERE company_id = %s
                       AND edge_kind = 'reports_to'
                       AND is_active = TRUE
                     ORDER BY src_entity_id ASC
                    """,
                    (cid,),
                )
                rep_edges = [(str(r[0]), str(r[1])) for r in cur.fetchall()]
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                crow = cur.fetchone()
                assert crow is not None
                base_seq = int(crow[0])

            internals = [aid for aid, kind in all_actors if kind == "internal"]
            externals = [aid for aid, kind in all_actors if kind == "external"]
            assert len(internals) == 15
            assert len(externals) == 2

            # Pick a mid-level manager (has a manager AND >= 1 direct report) to depart on Day 4
            managers_with_subs = {dst for _src, dst in rep_edges}
            has_mgr = {src for src, _dst in rep_edges}
            mid_managers = sorted(managers_with_subs & has_mgr)
            departing_actor = mid_managers[0] if mid_managers else internals[1]
            root_exec = internals[0]
            successor_actor = next(a for a in internals if a not in (departing_actor, root_exec))
            revoke_actor_1 = next(
                a for a in internals if a not in (departing_actor, root_exec, successor_actor)
            )
            revoke_actor_2 = next(
                a
                for a in internals
                if a not in (departing_actor, root_exec, successor_actor, revoke_actor_1)
            )
            ext_vendor = externals[0]

            # Add departing_actor & revoke actors to space:restricted_exec before Day 1
            # so they can legitimately read restricted docs, distill memories, and later trigger
            # authentic strict_revoke memory invalidation on Day 3 & Day 4!
            r_add = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc30:seed:exec_members",
                    worker_epoch=1,
                    actor_id="system",
                    actor_kind="system",
                    origin_kind="seed",
                    observed_seq=base_seq,
                    occurred_at=t_start + timedelta(minutes=1),
                    tool_name="seed_exec_members",
                    expected_versions={},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "space:restricted_exec",
                            departing_actor,
                            "actor",
                            True,
                            t_start + timedelta(minutes=1),
                        ),
                        GroupMembershipWrite(
                            "space:restricted_exec",
                            revoke_actor_1,
                            "actor",
                            True,
                            t_start + timedelta(minutes=1),
                        ),
                        GroupMembershipWrite(
                            "space:restricted_exec",
                            revoke_actor_2,
                            "actor",
                            True,
                            t_start + timedelta(minutes=1),
                        ),
                    ),
                    events=(EventSpec(event_type="seed_exec_members", payload={}),),
                    is_measurable_act=False,
                ),
            )
            assert r_add.commit_seq is not None

            # Give departing_actor a future meeting reservation on Day 5 to test cancellation!
            day5_meet = t_start + timedelta(days=4, hours=2)
            m_rcpt = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc30:seed:future_meeting",
                    worker_epoch=1,
                    actor_id=departing_actor,
                    observed_seq=r_add.commit_seq,
                    as_of=t_start + timedelta(minutes=2),
                    tool_name="schedule_meeting",
                    arguments={
                        "title": "Day-5 Architecture Review",
                        "attendees": [departing_actor, successor_actor],
                        "start_at": day5_meet.isoformat(),
                        "end_at": (day5_meet + timedelta(minutes=45)).isoformat(),
                    },
                ),
                registry=reg,
            )
            assert m_rcpt.status == "scheduled"

            # Enqueue a near-shift-end activation on Day 1 (16:54 UTC -> 6 min left < 10 min)
            # to exercise the deterministic <10 min window_exhausted Work-Burst boundary!
            with conn.transaction(), conn.cursor() as cur:
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid,
                    worker_epoch=1,
                    scheduled_time=t_start + timedelta(hours=7, minutes=54),
                    phase=PHASE_DECISION,
                    event_kind="late_shift_check",
                    actor_id=successor_actor,
                    dedup_token="tc30:late_shift_boundary",
                    payload={"summary": "End-of-shift status wrap-up"},
                )

        # Build complete 5-class BusinessShockSchedule across the 7-day horizon
        day1_10 = t_start + timedelta(hours=1)
        day2_10 = t_start + timedelta(days=1, hours=1)
        day2_14 = t_start + timedelta(days=1, hours=5)
        day3_10 = t_start + timedelta(days=2, hours=1)
        day3_14 = t_start + timedelta(days=2, hours=5)
        day4_10 = t_start + timedelta(days=3, hours=1)
        day5_10 = t_start + timedelta(days=4, hours=1)

        shocks = BusinessShockSchedule(
            # Shock #5: 3 long policy manuals (>5k chars -> R1>=3) + SKU quote + PR diff
            rich_artifacts=(
                RichArtifactShockSpec(
                    shock_id="rich_pol_1",
                    scheduled_time=day1_10,
                    author_actor_id=root_exec,
                    entity_id="doc:policy_exec_treasury",
                    entity_type="document",
                    template_kind="policy_manual_long",
                    title="Restricted Executive Treasury Policy Manual",
                    topic="executive treasury controls",
                    visibility="group",
                    parent_entity_id="space:restricted_exec",
                    shared_with_group_ids=("space:restricted_exec",),
                    create_obligation_id="ob:review_exec_treasury",
                    obligation_owner_id=departing_actor,
                    wake_actor_ids=(departing_actor, revoke_actor_1, revoke_actor_2),
                ),
                RichArtifactShockSpec(
                    shock_id="rich_pol_2",
                    scheduled_time=day1_10 + timedelta(minutes=10),
                    author_actor_id=root_exec,
                    entity_id="doc:policy_ops_compliance",
                    entity_type="document",
                    template_kind="policy_manual_long",
                    title="Enterprise Operations Compliance Handbook",
                    topic="quarterly operations compliance",
                    visibility="internal",
                    wake_actor_ids=(internals[3], internals[4]),
                ),
                RichArtifactShockSpec(
                    shock_id="rich_pol_3",
                    scheduled_time=day2_10,
                    author_actor_id=successor_actor,
                    entity_id="doc:policy_vendor_sla",
                    entity_type="document",
                    template_kind="policy_manual_long",
                    title="Global Vendor SLA & Escalation Manual",
                    topic="vendor escalation governance",
                    visibility="internal",
                    wake_actor_ids=(internals[5], internals[6]),
                ),
                RichArtifactShockSpec(
                    shock_id="rich_quote_1",
                    scheduled_time=day2_10 + timedelta(minutes=15),
                    author_actor_id=internals[7],
                    entity_id="quote:q4_actuators",
                    entity_type="vendor_quote",
                    template_kind="sku_tax_quote",
                    title="Q4 Multi-SKU Precision Actuator Quotation",
                    topic="Q4 hardware sourcing",
                    visibility="internal",
                    wake_actor_ids=(internals[8],),
                ),
                RichArtifactShockSpec(
                    shock_id="rich_pr_1",
                    scheduled_time=day2_14,
                    author_actor_id=internals[9],
                    entity_id="pr:rate_limit_fix",
                    entity_type="pull_request",
                    template_kind="pr_unified_diff_testlog",
                    title="Fix HTTP 429 Retry-After=0 Backoff Floor",
                    topic="gateway resilience",
                    visibility="internal",
                    wake_actor_ids=(internals[10],),
                ),
            ),
            # Shock #3: External requirement reversal driving real v1 -> v2 -> v3 + callback
            external_reversals=(
                ExternalReversalShockSpec(
                    shock_id="ext_rev_v1",
                    scheduled_time=day1_10 + timedelta(minutes=30),
                    external_actor_id=ext_vendor,
                    target_entity_id="doc:client_scope_change",
                    entity_type="document",
                    title="Client Scope Specification v1",
                    revised_body_text=(
                        "Initial client scope specification requesting standard Q4 delivery "
                        "across 3 regional warehouses with baseline packaging compliance."
                    ),
                    recipient_actor_ids=(internals[11],),
                    obligation_id="ob:client_scope_ack",
                    follow_up_delay_minutes=180,
                ),
                ExternalReversalShockSpec(
                    shock_id="ext_rev_v2",
                    scheduled_time=day2_14 + timedelta(minutes=30),
                    external_actor_id=ext_vendor,
                    target_entity_id="doc:client_scope_change",
                    entity_type="document",
                    title="Client Scope Specification v2 (Requirement Reversal)",
                    revised_body_text=(
                        "URGENT REVERSAL: Client cancelled standard tier and switched to "
                        "cold-chain certified delivery with 14-day expedited SLA penalty clause."
                    ),
                    metadata_patch={"revision_reason": "cold_chain_reversal"},
                    recipient_actor_ids=(internals[11], internals[12]),
                ),
                ExternalReversalShockSpec(
                    shock_id="ext_rev_v3",
                    scheduled_time=day4_10 + timedelta(hours=1),
                    external_actor_id=ext_vendor,
                    target_entity_id="doc:client_scope_change",
                    entity_type="document",
                    title="Client Scope Specification v3 (Breach Re-Sourcing Addendum)",
                    revised_body_text=(
                        "FINAL ADDENDUM v3: Primary sub-carrier breached SLA; switching to "
                        "dual-sourced backup corridor with revised $84,200 cap and weekly audits."
                    ),
                    metadata_patch={"revision_reason": "breach_resourcing"},
                    recipient_actor_ids=(internals[11], successor_actor),
                ),
            ),
            # Shock #4: Budget quota tightening driving v1 -> v2 on org charter / budget doc
            quota_tightenings=(
                QuotaTighteningShockSpec(
                    shock_id="quota_cut_1",
                    scheduled_time=day3_10,
                    author_actor_id=root_exec,
                    target_entity_id="doc:org_charter",
                    entity_type="charter",
                    title="Organization Charter (Q4 Budget Tightening Addendum)",
                    revised_body_text=(
                        "MID-QUARTER BUDGET TIGHTENING DIRECTIVE: All discretionary department "
                        "spending ceilings are reduced by 18% effective immediately, and single "
                        "requisitions above $12,000 require documented controller sign-off prior "
                        "to vendor award commitment. Archive all variance worksheets."
                    ),
                    metadata_patch={"budget_cut_pct": 18, "new_threshold_usd": 12000},
                    wake_actor_ids=(internals[13], internals[14]),
                ),
            ),
            # Shock #2: Dynamic group ACL revocation (2 members removed + entity tightened -> R3!)
            group_revocations=(
                GroupRevocationShockSpec(
                    shock_id="acl_revoke_1",
                    scheduled_time=day3_14,
                    group_id="space:restricted_exec",
                    remove_actor_ids=(revoke_actor_1, revoke_actor_2),
                    tighten_entity_ids=("doc:policy_exec_treasury",),
                    tighten_to_group_id="space:restricted_exec",
                    wake_actor_ids=(root_exec, successor_actor),
                ),
            ),
            # Shock #1: Mid-run key approver departure on Day 4 (atomic offboarding + reassignment!)
            departures=(
                ActorDepartureShockSpec(
                    shock_id="depart_mgr_1",
                    scheduled_time=day4_10,
                    actor_id=departing_actor,
                    reassign_subordinates_to=root_exec,
                    reassign_open_obligations_to=successor_actor,
                    wake_actor_ids=(root_exec, successor_actor),
                    summary=f"Handover alert: {departing_actor} departed; obligations reassigned.",
                ),
            ),
        )

        # Deterministic stub decider producing diverse multi-carrier records, reads (for $0 memory
        # distillation & shown receipts), obligation closures, v1->v2 edits, and external replies!
        actor_steps: dict[str, int] = {}
        pre_shock_seq: int | None = None
        sent_to_external = False
        external_replies_attempted = 0

        def _stub_handler(ctx: BarrierDecisionContext) -> list[ActionProposal]:
            nonlocal pre_shock_seq, sent_to_external, external_replies_attempted
            aid = ctx.actor_id
            step_n = actor_steps.get(aid, 0) + 1
            actor_steps[aid] = step_n

            # Record a clean historical snapshot_seq before Day-3 revocation & Day-4 departure
            if ctx.barrier_time < day3_14 and (
                pre_shock_seq is None or ctx.snapshot_seq > pre_shock_seq
            ):
                pre_shock_seq = ctx.snapshot_seq

            # External actor replies when woken by external_promise_callback or arrival
            if ctx.actor is not None and ctx.actor.actor_kind == "external":
                external_replies_attempted += 1
                target_int = str(ctx.event.payload.get("internal_actor_id") or internals[11])
                return [
                    ActionProposal.tool_call(
                        "send_message",
                        {
                            "recipients": [target_int],
                            "subject": f"Vendor Follow-Up #{external_replies_attempted}",
                            "body": (
                                "Confirming revised delivery schedule and compliance paperwork "
                                f"for turn #{external_replies_attempted}; awaiting sign-off "
                                "from internal procurement operations."
                            ),
                            "message_kind": "email",
                        },
                    )
                ]

            proposals: list[ActionProposal] = []
            # Read restricted policy doc on early turns so $0 memory distillation binds
            # source_entity_refs=('doc:policy_exec_treasury',) -> invalidated on Day 3 & Day 4!
            visible_ids = {r.entity_id for r in ctx.observation.records}
            if step_n == 1 and "doc:policy_exec_treasury" in visible_ids:
                proposals.append(
                    ActionProposal.tool_call(
                        "read_record", {"entity_id": "doc:policy_exec_treasury"}
                    )
                )
            elif step_n == 1 and "doc:policy_ops_compliance" in visible_ids:
                proposals.append(
                    ActionProposal.tool_call(
                        "read_record", {"entity_id": "doc:policy_ops_compliance"}
                    )
                )

            owned_obs = [
                ob
                for ob in ctx.active_obligations
                if ob.owner_id == aid and ob.state in ("open", "waiting")
            ]
            non_routine_ob = next((o for o in owned_obs if o.obligation_kind != "routine"), None)
            close_id = non_routine_ob.obligation_id if non_routine_ob is not None else None

            # Trigger real internal -> external message once to test Promises Callback auto-wakeup!
            if not sent_to_external and aid == internals[11] and step_n == 1:
                sent_to_external = True
                proposals.append(
                    ActionProposal.tool_call(
                        "send_message",
                        {
                            "recipients": [ext_vendor],
                            "subject": "Requesting Expedited Vendor Confirmation",
                            "body": (
                                "Please confirm updated cold-chain surcharge breakdown and exact "
                                "dock delivery slot for the Q4 actuator shipment."
                            ),
                            "message_kind": "email",
                            "close_obligation_id": close_id,
                        },
                    )
                )
                return proposals

            # Diversify across publish_document (creating & revising v1->v2) and send_message
            idx_num = internals.index(aid) if aid in internals else 0
            # Reuse an earlier deliverable doc on step 3/4 to build natural v1->v2 chains
            if step_n in (3, 4) and idx_num < 8:
                prev_doc_id = f"doc:deliverable_{idx_num:02d}_01"
                cur_rec = next(
                    (r for r in ctx.observation.records if r.entity_id == prev_doc_id),
                    None,
                )
                if cur_rec is not None:
                    proposals.append(
                        ActionProposal.tool_call(
                            "publish_document",
                            {
                                "entity_id": prev_doc_id,
                                "title": f"Workstream {idx_num:02d} (Rev v{cur_rec.version + 1})",
                                "body": (
                                    f"Updated operational deliverable for workstream {idx_num:02d} "
                                    f"at {ctx.barrier_time.isoformat()}: reconciled compliance "
                                    f"checklists, updated budget forecasts, and logged peer review "
                                    f"sign-off notes for step {step_n}."
                                ),
                                "expected_version": cur_rec.version,
                                "visibility": "internal",
                                "close_obligation_id": close_id,
                            },
                        )
                    )
                    return proposals

            if (idx_num + step_n) % 3 == 0:
                peer = internals[(idx_num + 1) % len(internals)]
                if peer in (departing_actor, aid):
                    peer = root_exec if aid != root_exec else successor_actor
                proposals.append(
                    ActionProposal.tool_call(
                        "send_message",
                        {
                            "recipients": [peer],
                            "subject": f"Workstream {idx_num:02d} Handoff Update #{step_n}",
                            "body": (
                                f"Sharing verified status summary for workstream {idx_num:02d} "
                                f"(iteration {step_n}) at {ctx.barrier_time.isoformat()}; "
                                "all prerequisite audit checks and milestone reviews are logged."
                            ),
                            "message_kind": "email",
                            "close_obligation_id": close_id,
                        },
                    )
                )
            else:
                unique_doc = f"doc:deliverable_{idx_num:02d}_{step_n:02d}"
                proposals.append(
                    ActionProposal.tool_call(
                        "publish_document",
                        {
                            "entity_id": unique_doc,
                            "title": f"Workstream {idx_num:02d} Deliverable #{step_n}",
                            "body": (
                                f"Substantive operational report for workstream {idx_num:02d} "
                                f"(delivery #{step_n}, {ctx.barrier_time.isoformat()}). Summarizes "
                                "verified milestones, cross-team dependencies, audit evidence, "
                                "and resource allocation checkpoints for quarterly review."
                            ),
                            "visibility": "internal",
                            "close_obligation_id": close_id,
                        },
                    )
                )
            return proposals

        # Run full 7-day simulation with Work-Burst + Promises Callback + $0 Memory + 5 Shocks!
        sim_res = await arun_company_simulation(
            factory,
            company_id=cid,
            decider=StubBarrierDecider(_stub_handler),
            work_burst_config=WorkBurstConfig(
                enabled=True,
                max_bursts_per_actor_per_day=3,
                min_remaining_work_minutes=10.0,
            ),
            external_callback_config=ExternalCallbackConfig(
                enabled=True,
                min_delay_minutes=120,
                max_delay_minutes=240,
                max_callbacks_per_actor_per_day=3,
            ),
            memory_distillation_config=MemoryDistillationConfig(
                enabled=True,
                max_memories_per_barrier_per_actor=4,
            ),
            shock_schedule=shocks,
            max_ticks=300,
            mark_finished=False,
            registry=reg,
        )
        sr = sim_res.scheduler_result
        assert sr.work_bursts_enqueued >= 1
        assert sr.window_exhausted_stops >= 1
        assert sr.external_callbacks_enqueued >= 1
        assert sr.memories_distilled >= 5

        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*)::int FROM entity_versions WHERE company_id = %s", (cid,)
                )
                ev_cnt = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    """
                    SELECT COUNT(*)::int FROM (
                        SELECT entity_id FROM entity_versions
                         WHERE company_id = %s
                         GROUP BY entity_id HAVING MAX(version) >= 2
                    ) t
                    """,
                    (cid,),
                )
                mv_cnt = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT MAX(version)::int FROM entity_versions "
                    "WHERE company_id = %s AND entity_id = 'doc:client_scope_change'",
                    (cid,),
                )
                v3_ver = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT COUNT(*)::int FROM group_memberships "
                    "WHERE company_id = %s AND is_active = FALSE",
                    (cid,),
                )
                rev_cnt = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT COUNT(*)::int FROM actors "
                    "WHERE company_id = %s AND actor_kind = 'internal' AND is_active = FALSE",
                    (cid,),
                )
                dep_cnt = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT COALESCE(token_ids, ARRAY[]::int[]) FROM principal_token_sets "
                    "WHERE company_id = %s AND principal_id = %s",
                    (cid, departing_actor),
                )
                dep_toks = list((cur.fetchone() or ([],))[0])
                cur.execute(
                    "SELECT COUNT(*)::int FROM entity_versions "
                    "WHERE company_id = %s AND superseded_seq IS NULL "
                    "AND char_length(body_text) > 4000",
                    (cid,),
                )
                long_cnt = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT COUNT(*)::int FROM actor_memories "
                    "WHERE company_id = %s AND invalidated_at_seq IS NOT NULL",
                    (cid,),
                )
                inv_mem_cnt = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT COUNT(*)::int FROM action_ledger "
                    "WHERE company_id = %s AND actor_kind = 'external' "
                    "AND action_status IN ('committed', 'scheduled')",
                    (cid,),
                )
                ext_reply_cnt = int((cur.fetchone() or (0,))[0])
                # Verify all 5 shock classes left authentic events + command_receipts audit rows
                cur.execute(
                    "SELECT DISTINCT event_type FROM events "
                    "WHERE company_id = %s AND event_type LIKE 'business_shock_%%'",
                    (cid,),
                )
                shock_ev_types = {str(r[0]) for r in cur.fetchall()}
                cur.execute(
                    "SELECT COUNT(*)::int FROM command_receipts "
                    "WHERE company_id = %s AND command_id LIKE 'shock:%%'",
                    (cid,),
                )
                shock_rcpt_cnt = int((cur.fetchone() or (0,))[0])
                # Verify departed actor's Day-5 future reservation was cancelled
                cur.execute(
                    "SELECT COUNT(*)::int FROM resource_reservations "
                    "WHERE company_id = %s AND resource_id = %s AND is_active = TRUE "
                    "AND upper(occupied_range) > %s",
                    (cid, departing_actor, day4_10),
                )
                rem_dep_res = int((cur.fetchone() or (0,))[0])

            assert ev_cnt >= 100, f"Expected entity_versions >= 100, got {ev_cnt}"
            assert mv_cnt >= 5, f"Expected multi-version chains >= 5, got {mv_cnt}"
            assert v3_ver == 3, f"Expected doc:client_scope_change v1->v2->v3, got v{v3_ver}"
            assert rev_cnt >= 2, f"Expected dynamic revocations >= 2, got {rev_cnt}"
            assert dep_cnt >= 1, f"Expected departed internal actors >= 1, got {dep_cnt}"
            assert dep_toks == [], f"Departed actor retained ACL tokens: {dep_toks}"
            assert long_cnt >= 3, f"Expected long docs (>4000 chars) >= 3, got {long_cnt}"
            assert inv_mem_cnt >= 1, f"Expected invalidated actor_memories >= 1, got {inv_mem_cnt}"
            assert ext_reply_cnt >= 1, f"Expected external replies >= 1, got {ext_reply_cnt}"
            assert rem_dep_res == 0, "Departed actor still has active future reservation!"
            assert shock_ev_types == {
                "business_shock_actor_departure",
                "business_shock_acl_revocation",
                "business_shock_external_reversal",
                "business_shock_quota_tightening",
                "business_shock_rich_artifact",
            }
            assert shock_rcpt_cnt >= 10

            # Direct TC-24 Five-Dimensional Health Report verification
            conn.rollback()
            health = generate_company_health_report(conn, company_id=cid)
            for s_reading in health.structural_health:
                assert s_reading.value == 0, f"Structural invariant failed: {s_reading}"
            assert health.rlvr_readiness.long_doc_count >= 3
            assert health.rlvr_readiness.multiversion_or_future_count >= 5
            assert health.rlvr_readiness.dynamic_revocation_count >= 2
            assert health.rlvr_readiness.departed_actor_count >= 1
            assert health.rlvr_readiness.invalidated_memory_count >= 1
            assert health.rlvr_readiness.live_entity_count >= 50
            flag_ids = {f.flag_id for f in health.pathological_flags}
            assert "PATHO-04" not in flag_ids
            assert "PATHO-07" not in flag_ids

            # Acceptance #2: Historical fork_company() BEFORE Day-3 revocation & Day-4 departure
            # MUST contain ZERO future shocks, departed actor stays active with @internal!
            assert pre_shock_seq is not None and pre_shock_seq > 0
            conn.rollback()
            fork_res = fork_company(
                conn,
                parent_company_id=cid,
                fork_snapshot_seq=pre_shock_seq,
                org_name="Historical Pre-Shock Fork",
                lifecycle_state="running",
            )
            fork_cid = fork_res.child_company_id
            created_ids.append(fork_cid)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT is_active FROM actors WHERE company_id = %s AND actor_id = %s",
                    (fork_cid, departing_actor),
                )
                assert bool((cur.fetchone() or (False,))[0]) is True
                cur.execute(
                    "SELECT COUNT(*)::int FROM events "
                    "WHERE company_id = %s AND event_type = 'business_shock_actor_departure'",
                    (fork_cid,),
                )
                assert int((cur.fetchone() or (0,))[0]) == 0
            fork_obs = observe(
                conn,
                company_id=fork_cid,
                principal_id=revoke_actor_1,
                snapshot_seq=pre_shock_seq,
                as_of=day2_14,
            )
            assert any(r.entity_id == "doc:policy_exec_treasury" for r in fork_obs.records)

        # Departed-actor evaluation contract: active write session MUST fail closed;
        # read-only bitemporal observe() pre vs post departure & successor session work cleanly!
        dep_session = LocalEnvSession(factory, registry=reg, session_id="dep-check")
        with pytest.raises(ValueError, match="inactive"):
            await dep_session.reset(
                TaskAnchor(
                    company_id=cid,
                    principal_id=departing_actor,
                    snapshot_seq=sim_res.final_commit_seq,
                    as_of=day5_10,
                    split_tag="train",
                )
            )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            obs_before = observe(
                conn,
                company_id=cid,
                principal_id=departing_actor,
                snapshot_seq=pre_shock_seq,
                as_of=day2_14,
            )
            obs_after = observe(
                conn,
                company_id=cid,
                principal_id=departing_actor,
                snapshot_seq=sim_res.final_commit_seq,
                as_of=day5_10,
            )
            assert any(r.entity_id == "doc:policy_exec_treasury" for r in obs_before.records)
            assert len(obs_after.records) == 0

            # Acceptance #3: Inject 1 multi-version XSS payload entity (restricted to exec space
            # so it renders in BOTH Panel 3 dual-actor diff AND Panel 4 multi-version diff!)
            # + 1 rejected tool call + rollouts.jsonl, then verify white-box HTML Story Viewer!
            conn.rollback()
            cur_seq = sim_res.final_commit_seq
            xss_v1 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc30:xss:doc:v1",
                    worker_epoch=1,
                    actor_id=root_exec,
                    observed_seq=cur_seq,
                    as_of=day5_10,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:xss_probe",
                        "title": "<script>alert('xss_title')</script>",
                        "body": "Initial body <script>evil_v1()</script>.",
                        "space_id": "space:restricted_exec",
                        "visibility": "container",
                    },
                ),
                registry=reg,
            )
            assert xss_v1.status == "committed" and xss_v1.commit_seq is not None
            xss_rcpt = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc30:xss:doc:v2",
                    worker_epoch=1,
                    actor_id=root_exec,
                    observed_seq=xss_v1.commit_seq,
                    as_of=day5_10 + timedelta(seconds=30),
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:xss_probe",
                        "title": "<script>alert('xss_title')</script>",
                        "body": (
                            "Updated body <img src=x onerror=alert(1)> and <script>evil()</script>."
                        ),
                        "space_id": "space:restricted_exec",
                        "expected_version": 1,
                        "visibility": "container",
                    },
                ),
                registry=reg,
            )
            assert xss_rcpt.status == "committed" and xss_rcpt.commit_seq is not None

            # Trigger an authentic rejected tool call (non-existent entity read / invalid args)
            rej_rcpt = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc30:rej:probe",
                    worker_epoch=1,
                    actor_id=successor_actor,
                    observed_seq=xss_rcpt.commit_seq,
                    as_of=day5_10 + timedelta(minutes=1),
                    tool_name="approve_request",
                    arguments={"request_entity_id": "req:nonexistent_999", "decision": "approved"},
                ),
                registry=reg,
            )
            assert rej_rcpt.status == "rejected"

            # Trigger one authentic missed arrival obligation (distinct from departure cleanup)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*)::int FROM sim_event_queue "
                    "WHERE company_id = %s AND actor_id = %s "
                    "AND status = 'done' "
                    "AND COALESCE((payload_json->>'suppressed_by_departure')::boolean, FALSE)",
                    (cid, departing_actor),
                )
                suppressed_cnt = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT COUNT(*)::int FROM sim_event_queue "
                    "WHERE company_id = %s AND actor_id = %s AND status = 'missed'",
                    (cid, departing_actor),
                )
                dep_missed_cnt = int((cur.fetchone() or (0,))[0])
            assert suppressed_cnt >= 1 and dep_missed_cnt == 0
            conn.rollback()
            commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc30:authentic:missed_ob",
                    worker_epoch=1,
                    actor_id="system",
                    actor_kind="system",
                    origin_kind="system",
                    observed_seq=xss_rcpt.commit_seq,
                    occurred_at=day5_10 + timedelta(minutes=2),
                    tool_name="expire_arrival_obligation",
                    expected_versions={},
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:missed_sla_probe",
                            owner_id=successor_actor,
                            requester_id=ext_vendor,
                            source_entity_id="doc:client_scope_change",
                            obligation_kind="task",
                            state="missed",
                            due_at=day5_10,
                            required_artifact="Missed SLA response on client scope change",
                            close_with_witness=True,
                        ),
                    ),
                    events=(EventSpec(event_type="arrival_obligation_missed", payload={}),),
                    is_measurable_act=False,
                ),
            )

            rollouts_file = tmp_path / "rollouts.jsonl"
            rollouts_file.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "task_id": "task:ok:1",
                                "trajectory_id": "traj-ok",
                                "verification": {"overall_passed": True},
                            }
                        ),
                        json.dumps(
                            {
                                "task_id": "task:fail:1",
                                "trajectory_id": "traj-fail-01",
                                "verification": {
                                    "overall_passed": False,
                                    "collateral_damage": ["Closed ob:unrelated"],
                                },
                                "turns": [
                                    {
                                        "role": "tool",
                                        "tool_receipt": {
                                            "canonical_tool_name": "read_record",
                                            "status": "rejected",
                                            "error_code": "RESOURCE_UNAVAILABLE",
                                            "message": "<script>bad()</script>",
                                        },
                                    }
                                ],
                            }
                        ),
                        "{not-valid-json",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            html_path = tmp_path / "story.html"
            viewer_res = export_company_story_html(
                conn,
                company_id=cid,
                output_path=html_path,
                compare_actors=(root_exec, revoke_actor_1),
                max_events=15,
                max_entities=12,
                rollouts_jsonl=rollouts_file,
                extra_pathological_flags=[
                    {
                        "flag_id": "PATHO-03",
                        "severity": "warning",
                        "prototype_name": "sample_injected_flag",
                        "observed_summary": "Injected red-flag display check",
                    }
                ],
            )
            assert html_path.exists()
            html_out = viewer_res.html_text
            assert viewer_res.rejected_action_count >= 1
            assert viewer_res.missed_item_count >= 1
            assert viewer_res.pathological_flag_count >= 1
            assert viewer_res.events_rendered <= 15
            assert viewer_res.entities_rendered <= 12
            assert viewer_res.rollout_failures_rendered == 2

            # Anti-whitewashing panel order + content checks
            assert html_out.index("id='panel-failures'") < html_out.index("id='panel-timeline'")
            assert html_out.index("id='panel-pathologies'") < html_out.index("id='panel-timeline'")
            assert "approve_request" in html_out
            assert "PATHO-03" in html_out
            assert "doc:policy_exec_treasury" in html_out  # dual-actor permission diff!
            assert "traj-fail-01" in html_out and "Closed ob:unrelated" in html_out

            # Strict XSS defense (title, body diff, and rollout message) + zero external CDN
            assert "<script" not in html_out.lower()
            assert "&lt;script&gt;alert(&#x27;xss_title&#x27;)&lt;/script&gt;" in html_out
            assert "&lt;script&gt;evil()&lt;/script&gt;" in html_out
            assert "&lt;script&gt;bad()&lt;/script&gt;" in html_out
            assert re.search(r"<(?:link|script)[^>]+https?://", html_out, flags=re.I) is None
    finally:
        for created_cid in created_ids:
            company_purger(created_cid)


def test_harden_tc30_p0_1_to_p2_2_adversarial_probes_live_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Live PG 17 regression suite locking ALL harden(tc-30) findings:
    P0-1 (resume/restart Work-Burst & External Callback DB counter),
    P0-2 (pre-commit departure cycle rejection with ZERO dirty DB state),
    P1-1 (reject external/inactive reassignment targets),
    P1-2 (revoked author loses access to tightened doc + missing group fails closed),
    P1-3 (send_message display-name recipient triggers Promises Callback),
    P1-4 (full-set dual-actor diff immune to max_entities truncation),
    P1-5 (Story Viewer surfaces Layer 1-3 PATHO-06),
    P2-2 (departed queue cleanup never pollutes missed_item_count).
    """
    asyncio.run(_run_harden_tc30_live_pg(db_cfg, company_purger, tmp_path))


async def _run_harden_tc30_live_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    created_ids: list[uuid.UUID] = []
    reg = build_default_registry()
    factory = _conn_factory(db_cfg.direct_dsn)
    t_start = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)

    try:
        # ------------------------------------------------------------------
        # Company A: P0-1 (resume restart), P1-3 (display-name callback),
        #            P0-2 (pre-commit cycle), P1-1 (external target),
        #            P1-2 (revoked author loses access), P2-2 (clean missed)
        # ------------------------------------------------------------------
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            boot_a = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=4,
                external_actors=1,
                days=3,
                seed="tc30-harden-comp-a",
                visibility_posture="need_to_know",
                split_tag="train",
                start_time=t_start,
                registry=reg,
            )
            cid_a = boot_a.company_id
            created_ids.append(cid_a)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT actor_id, actor_kind, display_name FROM actors "
                    "WHERE company_id = %s ORDER BY actor_kind ASC, actor_id ASC",
                    (cid_a,),
                )
                rows = [(str(r[0]), str(r[1]), str(r[2])) for r in cur.fetchall()]
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid_a,)
                )
                seq_a = int((cur.fetchone() or (0,))[0])

            ext_id, _, ext_display = next(r for r in rows if r[1] == "external")
            ints_a = [r[0] for r in rows if r[1] == "internal"]
            emp0, emp1, emp2, emp3 = ints_a[0], ints_a[1], ints_a[2], ints_a[3]

            # Build explicit chain emp3 -> emp2 -> emp1 -> emp0 & open obligation for emp0
            # + add emp1 to space:restricted_exec
            r_setup = commit_command(
                conn,
                KernelCommand(
                    company_id=cid_a,
                    command_id="tc30h:setup_a",
                    worker_epoch=1,
                    actor_id="system",
                    actor_kind="system",
                    origin_kind="seed",
                    observed_seq=seq_a,
                    occurred_at=t_start + timedelta(minutes=1),
                    tool_name="tc30h_setup",
                    expected_versions={},
                    edge_writes=(
                        EdgeWrite(emp1, "reports_to", emp0, t_start + timedelta(minutes=1), True),
                        EdgeWrite(emp2, "reports_to", emp1, t_start + timedelta(minutes=1), True),
                        EdgeWrite(emp3, "reports_to", emp2, t_start + timedelta(minutes=1), True),
                    ),
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "space:restricted_exec",
                            emp1,
                            "actor",
                            True,
                            t_start + timedelta(minutes=1),
                        ),
                    ),
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id="ob:burst_keep_open",
                            owner_id=emp0,
                            requester_id=emp1,
                            source_entity_id="doc:org_charter",
                            obligation_kind="task",
                            state="open",
                            due_at=t_start + timedelta(days=2),
                            required_artifact="Keep open for Work-Burst test",
                        ),
                    ),
                    events=(EventSpec(event_type="tc30h_setup", payload={}),),
                    is_measurable_act=False,
                ),
            )
            assert r_setup.commit_seq is not None

            # Enqueue 2 morning events for emp0 on the SAME day (09:10 and 09:50)
            with conn.transaction(), conn.cursor() as cur:
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid_a,
                    worker_epoch=1,
                    scheduled_time=t_start + timedelta(minutes=10),
                    phase=PHASE_DECISION,
                    event_kind="morning_1",
                    actor_id=emp0,
                    dedup_token="tc30h:m1",
                    payload={"summary": "Send message to external partner by display name"},
                )
                sim_queue_repo.enqueue_sim_event(
                    cur,
                    company_id=cid_a,
                    worker_epoch=1,
                    scheduled_time=t_start + timedelta(minutes=50),
                    phase=PHASE_DECISION,
                    event_kind="morning_2",
                    actor_id=emp0,
                    dedup_token="tc30h:m2",
                    payload={"summary": "Second write after restart/resume"},
                )

        # P0-1 & P1-3: Run timestamp 1 (sending to external by DISPLAY NAME!), then rebuild a
        # fresh DiscreteEventScheduler (simulating resume=True) and run timestamp 2 same day!
        msg_counter = 0

        def _burst_cb_stub(ctx: BarrierDecisionContext) -> list[ActionProposal]:
            nonlocal msg_counter
            if ctx.actor_id == ext_id:
                return [ActionProposal.wait("no_actionable_work", content_text="Ack")]
            msg_counter += 1
            return [
                ActionProposal.tool_call(
                    "send_message",
                    {
                        # P1-3: Use external DISPLAY NAME instead of raw actor_id!
                        "recipients": [ext_display],
                        "subject": f"Display-name inquiry #{msg_counter}",
                        "body": f"Checking vendor status via display name on turn {msg_counter}.",
                        "message_kind": "email",
                    },
                )
            ]

        sched_run1 = DiscreteEventScheduler(
            conn_factory=factory,
            company_id=cid_a,
            worker_epoch=1,
            registry=reg,
            decider=StubBarrierDecider(_burst_cb_stub),
            work_burst_config=WorkBurstConfig(enabled=True, max_bursts_per_actor_per_day=2),
            external_callback_config=ExternalCallbackConfig(
                enabled=True,
                min_delay_minutes=120,
                max_delay_minutes=120,
                max_callbacks_per_actor_per_day=2,
            ),
            root_seed="tc30h-resume",
        )
        res_run1 = await sched_run1.run_until(
            until=t_start + timedelta(minutes=11), max_timestamps=5
        )
        assert res_run1.work_bursts_enqueued == 1
        assert res_run1.external_callbacks_enqueued == 1  # P1-3 passed via display name!

        # Brand-new scheduler on SAME simulated day -> MUST NOT raise SimEventConflictError!
        sched_run2 = DiscreteEventScheduler(
            conn_factory=factory,
            company_id=cid_a,
            worker_epoch=1,
            registry=reg,
            decider=StubBarrierDecider(_burst_cb_stub),
            work_burst_config=WorkBurstConfig(enabled=True, max_bursts_per_actor_per_day=2),
            external_callback_config=ExternalCallbackConfig(
                enabled=True,
                min_delay_minutes=120,
                max_delay_minutes=120,
                max_callbacks_per_actor_per_day=2,
            ),
            root_seed="tc30h-resume",
        )
        res_run2 = await sched_run2.run_until(until=t_start + timedelta(hours=2), max_timestamps=10)
        # Daily cap=2 across restarts: run1 created #1, run2 creates #2 and stops at cap!
        assert res_run2.work_bursts_enqueued == 1
        assert res_run2.external_callbacks_enqueued == 1

        # P0-2: Departure shock targeting transitive subordinate emp3 MUST fail pre-commit (0 DB!)
        sched_cyc = DiscreteEventScheduler(
            conn_factory=factory,
            company_id=cid_a,
            worker_epoch=1,
            registry=reg,
            decider=StubBarrierDecider(lambda _ctx: [ActionProposal.wait("no_actionable_work")]),
            shock_schedule=BusinessShockSchedule(
                departures=(
                    ActorDepartureShockSpec(
                        shock_id="bad_cycle_dep",
                        scheduled_time=t_start + timedelta(hours=4),
                        actor_id=emp1,
                        reassign_subordinates_to=emp3,
                    ),
                )
            ),
        )
        with pytest.raises(ValueError, match="reporting cycle"):
            await sched_cyc.run_until(
                until=t_start + timedelta(hours=4, minutes=1), max_timestamps=5
            )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT is_active FROM actors WHERE company_id = %s AND actor_id = %s",
                    (cid_a, emp1),
                )
                assert bool((cur.fetchone() or (False,))[0]) is True  # ZERO dirty write!
                assert bootstrap_repo.detect_reporting_cycle_sql(cur, company_id=cid_a) is None
                # Remove failed shock row so we can test P1-1 cleanly on the same company
                cur.execute(
                    "DELETE FROM sim_event_queue WHERE company_id = %s "
                    "AND dedup_token = 'shock:depart:bad_cycle_dep'",
                    (cid_a,),
                )
            conn.commit()

        # P1-1: Departure shock reassigning subordinates/obligations to EXTERNAL actor MUST reject!
        sched_ext_tgt = DiscreteEventScheduler(
            conn_factory=factory,
            company_id=cid_a,
            worker_epoch=1,
            registry=reg,
            decider=StubBarrierDecider(lambda _ctx: [ActionProposal.wait("no_actionable_work")]),
            shock_schedule=BusinessShockSchedule(
                departures=(
                    ActorDepartureShockSpec(
                        shock_id="bad_ext_tgt",
                        scheduled_time=t_start + timedelta(hours=4, minutes=5),
                        actor_id=emp1,
                        reassign_subordinates_to=ext_id,
                        reassign_open_obligations_to=ext_id,
                    ),
                )
            ),
        )
        with pytest.raises(ValueError, match="active internal actor"):
            await sched_ext_tgt.run_until(
                until=t_start + timedelta(hours=4, minutes=6), max_timestamps=5
            )
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT is_active FROM actors WHERE company_id = %s AND actor_id = %s",
                    (cid_a, emp1),
                )
                assert bool((cur.fetchone() or (False,))[0]) is True
                cur.execute(
                    "DELETE FROM sim_event_queue WHERE company_id = %s "
                    "AND dedup_token = 'shock:depart:bad_ext_tgt'",
                    (cid_a,),
                )
            conn.commit()

        # P1-2: emp1 publishes doc:authored_by_revoked & distills memory -> group revocation shock
        # tightens doc to space:restricted_exec & removes emp1 -> emp1 MUST NOT see it anymore!
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid_a,)
                )
                cur_seq = int((cur.fetchone() or (0,))[0])
            conn.rollback()
            pub = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid_a,
                    command_id="tc30h:pub_by_revoked",
                    worker_epoch=1,
                    actor_id=emp1,
                    observed_seq=cur_seq,
                    as_of=t_start + timedelta(hours=4, minutes=10),
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:authored_by_revoked",
                        "title": "Sensitive Draft Authored by emp1",
                        "body": "Confidential executive reserve figures drafted before revocation.",
                        "visibility": "internal",
                    },
                ),
                registry=reg,
            )
            assert pub.status == "committed" and pub.commit_seq is not None
            record_actor_memory(
                conn,
                company_id=cid_a,
                actor_id=emp1,
                memory_kind="episodic",
                content_text="Drafted doc:authored_by_revoked.",
                observed_seq=pub.commit_seq,
                observed_at=t_start + timedelta(hours=4, minutes=10),
                source_entity_refs=("doc:authored_by_revoked",),
            )

        sched_rev = DiscreteEventScheduler(
            conn_factory=factory,
            company_id=cid_a,
            worker_epoch=1,
            registry=reg,
            decider=StubBarrierDecider(lambda _ctx: [ActionProposal.wait("no_actionable_work")]),
            shock_schedule=BusinessShockSchedule(
                group_revocations=(
                    GroupRevocationShockSpec(
                        shock_id="p1_2_revoke_author",
                        scheduled_time=t_start + timedelta(hours=4, minutes=15),
                        group_id="space:restricted_exec",
                        remove_actor_ids=(emp1,),
                        tighten_entity_ids=("doc:authored_by_revoked",),
                    ),
                )
            ),
        )
        await sched_rev.run_until(until=t_start + timedelta(hours=4, minutes=16), max_timestamps=5)
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid_a,)
                )
                post_rev_seq = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT COUNT(*)::int FROM actor_memories "
                    "WHERE company_id = %s AND actor_id = %s AND invalidated_at_seq IS NOT NULL",
                    (cid_a, emp1),
                )
                inv_cnt = int((cur.fetchone() or (0,))[0])
            conn.rollback()
            obs_emp1 = observe(
                conn,
                company_id=cid_a,
                principal_id=emp1,
                snapshot_seq=post_rev_seq,
                as_of=t_start + timedelta(hours=4, minutes=16),
            )
            obs_emp0 = observe(
                conn,
                company_id=cid_a,
                principal_id=emp0,
                snapshot_seq=post_rev_seq,
                as_of=t_start + timedelta(hours=4, minutes=16),
            )
            assert not any(r.entity_id == "doc:authored_by_revoked" for r in obs_emp1.records)
            assert any(r.entity_id == "doc:authored_by_revoked" for r in obs_emp0.records)
            assert inv_cnt >= 1

        # --- P2-2: Valid departure marks future pending queue rows done+suppressed_by_departure
        #           and NEVER pollutes Story Viewer missed_item_count! ---
        sched_p2_2 = DiscreteEventScheduler(
            conn_factory=factory,
            company_id=cid_a,
            worker_epoch=1,
            registry=reg,
            decider=StubBarrierDecider(lambda _ctx: [ActionProposal.wait("no_actionable_work")]),
            shock_schedule=BusinessShockSchedule(
                departures=(
                    ActorDepartureShockSpec(
                        shock_id="p2_2_clean_depart",
                        scheduled_time=t_start + timedelta(hours=4, minutes=18),
                        actor_id=emp3,
                        reassign_open_obligations_to=emp0,
                    ),
                )
            ),
        )
        await sched_p2_2.run_until(until=t_start + timedelta(hours=4, minutes=19), max_timestamps=5)
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*)::int FROM sim_event_queue "
                    "WHERE company_id = %s AND actor_id = %s AND status = 'done' "
                    "AND COALESCE((payload_json->>'suppressed_by_departure')::boolean, FALSE)",
                    (cid_a, emp3),
                )
                p2_2_sup = int((cur.fetchone() or (0,))[0])
                cur.execute(
                    "SELECT COUNT(*)::int FROM sim_event_queue "
                    "WHERE company_id = %s AND actor_id = %s AND status = 'missed'",
                    (cid_a, emp3),
                )
                p2_2_mis = int((cur.fetchone() or (0,))[0])
            conn.rollback()
            assert p2_2_sup >= 1 and p2_2_mis == 0
            art_a = export_company_story_html(conn, company_id=cid_a, max_entities=20)
            assert art_a.missed_item_count == 0

        # P1-2 missing tighten_to_group_id MUST raise ValueError instead of silently skipping
        sched_missing_grp = DiscreteEventScheduler(
            conn_factory=factory,
            company_id=cid_a,
            worker_epoch=1,
            registry=reg,
            decider=StubBarrierDecider(lambda _ctx: [ActionProposal.wait("no_actionable_work")]),
            shock_schedule=BusinessShockSchedule(
                group_revocations=(
                    GroupRevocationShockSpec(
                        shock_id="p1_2_missing_grp",
                        scheduled_time=t_start + timedelta(hours=4, minutes=20),
                        group_id="space:does_not_exist",
                        remove_actor_ids=(),
                        tighten_entity_ids=("doc:authored_by_revoked",),
                    ),
                )
            ),
        )
        with pytest.raises(ValueError, match="does not exist or has no acl_token_id"):
            await sched_missing_grp.run_until(
                until=t_start + timedelta(hours=4, minutes=21), max_timestamps=5
            )

        # ------------------------------------------------------------------
        # Company B: P1-4 (truncation-free dual-actor diff) & P1-5 (PATHO-06)
        # ------------------------------------------------------------------
        with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn:
            boot_b = create_company(
                conn,
                domain_pack="software_eng",
                actors=6,
                external_actors=0,
                days=2,
                seed="tc30-harden-comp-b",
                visibility_posture="need_to_know",
                split_tag="train",
                start_time=t_start,
                registry=reg,
            )
            cid_b = boot_b.company_id
            created_ids.append(cid_b)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s "
                    "AND actor_kind = 'internal' ORDER BY actor_id ASC",
                    (cid_b,),
                )
                ints_b = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid_b,)
                )
                seq_b = int((cur.fetchone() or (0,))[0])
            conn.rollback()

            b0, b1 = ints_b[0], ints_b[1]
            # b0 creates 1 private issue FIRST + 9 internal issues (5/6 employees silent!)
            r_priv = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid_b,
                    command_id="tc30h:b:priv",
                    worker_epoch=1,
                    actor_id=b0,
                    observed_seq=seq_b,
                    as_of=t_start,
                    tool_name="create_issue",
                    arguments={
                        "title": "Private Security Advisory",
                        "body": "Restricted strictly to b0.",
                        "is_security": True,
                        "visibility": "private",
                    },
                ),
                registry=reg,
            )
            assert r_priv.status == "committed" and r_priv.commit_seq is not None
            cur_b_seq = r_priv.commit_seq
            for i in range(9):
                r_pub = execute_tool(
                    conn,
                    ToolCallRequest(
                        company_id=cid_b,
                        command_id=f"tc30h:b:pub:{i}",
                        worker_epoch=1,
                        actor_id=b0,
                        observed_seq=cur_b_seq,
                        as_of=t_start,
                        tool_name="create_issue",
                        arguments={
                            "title": f"Shared Ticket #{i}",
                            "body": f"Public internal ticket #{i} visible to everyone.",
                        },
                    ),
                    registry=reg,
                )
                assert r_pub.status == "committed" and r_pub.commit_seq is not None
                cur_b_seq = r_pub.commit_seq

            # P1-4: With max_entities=5 (<10 total), b1 has ZERO exclusive records -> only_B=0,
            # and shared/only_A counts match full observe(limit=500) sets 100% identically!
            # P1-5: 5/6 silent internal actors -> Story Viewer MUST surface PATHO-06 like TC-24!
            health_b = generate_company_health_report(conn, company_id=cid_b)
            assert any(f.flag_id == "PATHO-06" for f in health_b.pathological_flags)

            full_a = {
                r.entity_id
                for r in observe(
                    conn,
                    company_id=cid_b,
                    principal_id=b0,
                    snapshot_seq=cur_b_seq,
                    as_of=t_start,
                    limit=500,
                ).records
            }
            full_b = {
                r.entity_id
                for r in observe(
                    conn,
                    company_id=cid_b,
                    principal_id=b1,
                    snapshot_seq=cur_b_seq,
                    as_of=t_start,
                    limit=500,
                ).records
            }
            exp_shared = len(full_a & full_b)
            exp_only_a = len(full_a - full_b)
            exp_only_b = len(full_b - full_a)
            assert exp_only_a >= 1 and exp_only_b == 0 and exp_shared >= 10

            res_b = export_company_story_html(
                conn,
                company_id=cid_b,
                output_path=tmp_path / "story_b.html",
                compare_actors=(b0, b1),
                max_entities=5,
            )
            assert f"shared={exp_shared}, only_A={exp_only_a}, only_B=0." in res_b.html_text
            assert "PATHO-06" in res_b.html_text
    finally:
        for created_cid in created_ids:
            company_purger(created_cid)
