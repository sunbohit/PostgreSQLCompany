"""M3 Seal Full-Stack Integration Tests: M2+M3 Complete Pipeline & software_eng Domain Neutrality.

Closes the two highest-value cross-milestone test gaps identified in the M3 Seal Audit:
1. **M2 + M3 Full-Stack E2E Closure**:
   ``Director.approve_and_launch_company()`` -> cross-timezone ``DiscreteEventScheduler`` +
   ``DecisionBarrier(LLMBarrierDecider + LLMRegistry/MockTransport)`` + context builder
   + ``ActorMemoryManager`` (recall + write-time ``strict_revoke`` invalidation) +
   ``LogSegmentWriter``/``LogSegmentReader`` (zstd spool archiving, zero-body PG & DEBUG logs)
   + ``TC-16`` carriers (comment ACL cascade + 3-stage meeting/transcript) ->
   ``Director.diagnose_blockages()`` -> ``continue_company()`` (departure revocation) ->
   ``Inspector.explain_visibility_gap()``!
2. **Domain-Neutral ``software_eng`` x M3**:
   Runs ``Director``, ``DiscreteEventScheduler``, ``DecisionBarrier``, ``adjust_selection_weights``,
   and ``Inspector.explain_visibility_gap`` end-to-end on a ``software_eng`` company (issue
   embargo disclosure + PR open -> review -> merge), proving zero ``knowledge_collab`` assumptions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pytest
from psycopg import sql

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    ActorDepartureSpec,
    ArrivalFlowSpec,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    ContinuationDelta,
    ContinuationSpec,
    GroupBootstrapSpec,
    OutcomeBootstrapSpec,
    RoutineBootstrapSpec,
    RoutineCadenceSpec,
    SeedEntitySpec,
    WorkScheduleSpec,
)
from pgcompany.contracts.config import DatabaseConfig, LLMConfig
from pgcompany.contracts.operations import (
    ERR_DIRECTOR_RULE_RELAXATION,
    DirectorPermissionError,
)
from pgcompany.contracts.simulation import PHASE_DECISION, BarrierDecisionContext
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.domains import build_default_registry
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.llm import LLMRegistry
from pgcompany.operations.director import Director
from pgcompany.operations.inspector import (
    explain_visibility_gap,
    inspect_causal_timeline,
    list_control_interventions,
)
from pgcompany.simulation.arrivals import (
    build_arrival_deadline_phase0_handler,
    build_arrival_phase2_handler,
)
from pgcompany.simulation.barrier import LLMBarrierDecider, StubBarrierDecider
from pgcompany.simulation.observe import observe
from pgcompany.simulation.scheduler import DiscreteEventScheduler
from pgcompany.simulation.work_supply import build_routine_phase2_handler
from pgcompany.store.log_segments import (
    LocalLogObjectStore,
    LogSegmentReader,
    LogSegmentWriter,
    assert_zero_body_diagnostic_logs,
    build_llm_audit_hook,
)

T_START = datetime(2026, 11, 2, 1, 0, tzinfo=UTC)  # Monday 09:00 Asia/Shanghai


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    return _open


def _mock_llm_cfg(env_var: str) -> LLMConfig:
    return LLMConfig.model_validate(
        {
            "providers": {
                "mock_openai": {
                    "dialect": "openai_chat",
                    "base_url": "https://mock.m3-seal.local/v1",
                    "max_retries": 0,
                    "auth": {"kind": "env_api_key", "env_var": env_var},
                }
            },
            "profiles": {
                "actor_default": {
                    "provider": "mock_openai",
                    "model": "mock-m3-model",
                    "capabilities": {"supports_prompt_cache_key": True},
                    "pricing_per_1m_usd": {"input": 1.0, "output": 2.0},
                }
            },
        }
    )


@pytest.mark.pg_integration
def test_m3_seal_fullstack_m2_memory_logs_scheduler_carriers_director_and_continuation(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-stack M2+M3 seal test exercising every major seam in one realistic simulation."""
    secret_key = f"sk-m3seal-{uuid.uuid4().hex[:10]}"
    env_var = f"PGC_M3_SEAL_{uuid.uuid4().hex[:8].upper()}"
    monkeypatch.setenv(env_var, secret_key)
    raw_canary = "M3_SEAL_CANARY_9914_NEVER_IN_PG"
    dom_reg = build_default_registry()
    director = Director(registry=dom_reg)
    created: list[uuid.UUID] = []

    spec = CompanyBootstrapSpec(
        org_name="M3 Seal Fullstack Co",
        domain_pack="knowledge_collab",
        root_seed="m3-seal-full",
        start_time=T_START,
        horizon_end=T_START + timedelta(days=3),
        expected_internal_headcount=3,
        expected_external_count=1,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="VP",
                capabilities=("budget_approver", "group_admin", "acl_admin"),
                work_schedule=WorkScheduleSpec(
                    timezone="Asia/Shanghai", shift_start="09:00", shift_end="18:00"
                ),
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Lead",
                reports_to="actor:helena",
                work_schedule=WorkScheduleSpec(
                    timezone="Asia/Shanghai", shift_start="09:00", shift_end="18:00"
                ),
            ),
            ActorBootstrapSpec(
                actor_id="actor:maya",
                actor_kind="internal",
                display_name="Maya",
                role_title="Analyst",
                reports_to="actor:daniel",
                work_schedule=WorkScheduleSpec(
                    timezone="America/Los_Angeles", shift_start="09:00", shift_end="17:00"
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
        groups=(
            GroupBootstrapSpec(
                group_id="space:ops",
                group_kind="space",
                display_name="Ops Space",
                member_actor_ids=("actor:helena", "actor:daniel", "actor:maya"),
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Fullstack Seal Charter."),
        seed_entities=(
            SeedEntitySpec(
                entity_id="doc:pricing_draft",
                entity_type="document",
                title="Pricing Draft",
                body_text="Initial pricing draft with margin floor 40%.",
                author_actor_id="actor:helena",
                visibility="internal",
            ),
        ),
        outcomes=(
            OutcomeBootstrapSpec(
                obligation_id="ob:q4_pricing",
                owner_id="actor:daniel",
                requester_id="actor:helena",
                due_at=T_START + timedelta(days=2),
                required_artifact="doc:pricing_final",
            ),
        ),
        routines=(
            RoutineBootstrapSpec(
                obligation_id="ob:daily_sync",
                owner_id="actor:daniel",
                requester_id="actor:helena",
                required_artifact="Daily status note",
                cadence=RoutineCadenceSpec(frequency="daily", local_time="10:00"),  # 02:00Z SH
            ),
        ),
    )

    # 1. Design launch gate via Director -> atomic company + design intervention row
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres, gate, _launch_int = director.approve_and_launch_company(
            conn, spec, human_confirmed=True, operator_or_rule="ops:m3_seal"
        )
        cid = bres.company_id
        created.append(cid)
        assert gate.approved is True

        # Seed Maya's subjective memory referencing doc:pricing_draft (TC-12!)
        record_actor_memory(
            conn,
            company_id=cid,
            actor_id="actor:maya",
            memory_kind="belief",
            content_text="Pricing draft says margin floor 40%.",
            observed_seq=bres.tick0_commit_seq,
            observed_at=T_START,
            source_entity_refs=("doc:pricing_draft",),
        )

        # Director injects an approved external arrival stimulus at T_START + 30m (01:30Z)
        director.inject_external_arrival_stimulus(
            conn,
            company_id=cid,
            worker_epoch=1,
            flow=ArrivalFlowSpec(
                flow_id="flow:claire_seal",
                title="Client Pricing Question",
                channel="external_written",
                sender_actor_id="actor:ext_claire",
                recipient_actor_ids=("actor:daniel",),
                mean_interval_minutes=1_440.0,
                scenario_brief="Ask Daniel to finalize Q4 pricing.",
            ),
            occurrence_time=T_START + timedelta(minutes=30),
            operator_or_rule="director:m3_seal",
            reason="Trigger client arrival in fullstack test",
            expected_effect="Claire writes email; Daniel acts on routine & Helena revokes draft",
        )

    # 2. Wire M2 LogSegmentWriter + build_llm_audit_hook + MockTransport LLMRegistry
    obj_store = LocalLogObjectStore(tmp_path / "log_store")
    log_writer = LogSegmentWriter(
        spool_dir=tmp_path / "log_spool",
        writer_id="m3-seal-worker",
        object_store=obj_store,
    )
    llm_call_count = 0

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal llm_call_count
        llm_call_count += 1
        payload = json.loads(request.content.decode("utf-8"))
        msgs = payload.get("messages", [])
        sys_txt = str(msgs[0].get("content", "")) if msgs else ""
        user_txt = str(msgs[-1].get("content", "")) if msgs else ""
        has_tool_res = any(m.get("role") == "tool" for m in msgs)

        # Claire authors external email ("who sends, who writes")
        if "actor:ext_claire" in sys_txt:
            return httpx.Response(
                200,
                json={
                    "id": f"m3-{llm_call_count}",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"tc-{llm_call_count}",
                                        "type": "function",
                                        "function": {
                                            "name": "send_message",
                                            "arguments": json.dumps(
                                                {
                                                    "message_id": "msg:claire_seal",
                                                    "recipients": ["actor:daniel"],
                                                    "subject": "Q4 Pricing Check",
                                                    "body": "Please share final Q4 pricing.",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                },
            )

        # Helena at 02:30Z: adds comment on doc:pricing_draft then revokes ACL -> private!
        if "actor:helena" in sys_txt and "REVOKE_PRICING" in user_txt:
            return httpx.Response(
                200,
                json={
                    "id": f"m3-{llm_call_count}",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"tc-{llm_call_count}a",
                                        "type": "function",
                                        "function": {
                                            "name": "comment_on_document",
                                            "arguments": json.dumps(
                                                {
                                                    "target_entity_id": "doc:pricing_draft",
                                                    "comment_id": "comment:helena_priv",
                                                    "body": "Locking down pricing draft.",
                                                    "mentions": ["actor:maya"],
                                                }
                                            ),
                                        },
                                    },
                                    {
                                        "id": f"tc-{llm_call_count}b",
                                        "type": "function",
                                        "function": {
                                            "name": "update_document_acl",
                                            "arguments": json.dumps(
                                                {
                                                    "entity_id": "doc:pricing_draft",
                                                    "visibility": "private",
                                                }
                                            ),
                                        },
                                    },
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 45},
                },
            )

        # Daniel at 02:00Z routine: in-barrier read_record FIRST, then publish doc:pricing_final!
        if "actor:daniel" in sys_txt and not has_tool_res:
            return httpx.Response(
                200,
                json={
                    "id": f"m3-{llm_call_count}",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"tc-{llm_call_count}",
                                        "type": "function",
                                        "function": {
                                            "name": "read_record",
                                            "arguments": json.dumps(
                                                {"entity_id": "doc:pricing_draft"}
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 140, "completion_tokens": 20},
                },
            )
        if "actor:daniel" in sys_txt and has_tool_res:
            return httpx.Response(
                200,
                json={
                    "id": f"m3-{llm_call_count}",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"tc-{llm_call_count}",
                                        "type": "function",
                                        "function": {
                                            "name": "publish_document",
                                            "arguments": json.dumps(
                                                {
                                                    "entity_id": "doc:pricing_final",
                                                    "title": "Q4 Pricing Final",
                                                    "body": "Finalized Q4 pricing per Claire.",
                                                    "visibility": "internal",
                                                    "close_obligation_id": "ob:q4_pricing",
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 180, "completion_tokens": 40},
                },
            )

        # Maya (off-shift in LA) emits WAIT carrying raw_canary (archived ONLY in log_segments!)
        return httpx.Response(
            200,
            json={
                "id": f"m3-{llm_call_count}",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"WAIT:no_actionable_work ({raw_canary})",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 110, "completion_tokens": 15},
            },
        )

    async def _run_sim() -> None:
        audit_hook = build_llm_audit_hook(log_writer, default_company_id=cid)
        async with LLMRegistry(
            _mock_llm_cfg(env_var),
            transport=httpx.MockTransport(_mock_handler),
            audit_hook=audit_hook,
        ) as llm_reg:
            decider = LLMBarrierDecider(llm_reg.provider, profile_id="actor_default")
            sched = DiscreteEventScheduler(
                conn_factory=_conn_factory(db_cfg.pooled_dsn),
                company_id=cid,
                worker_epoch=1,
                registry=dom_reg,
                decider=decider,
                phase0_handlers={"arrival_deadline_check": build_arrival_deadline_phase0_handler()},
                phase2_handlers={
                    "arrival_trigger": build_arrival_phase2_handler(org_name=spec.org_name),
                    "routine_due": build_routine_phase2_handler(),
                },
            )
            sched.enqueue_event(
                scheduled_time=T_START + timedelta(minutes=90),  # 02:30Z
                phase=PHASE_DECISION,
                event_kind="governance_review",
                actor_id="actor:helena",
                dedup_token="seal:helena_revoke",
                payload={"summary": "REVOKE_PRICING draft after Daniel's final version."},
            )
            sched.enqueue_event(
                scheduled_time=T_START + timedelta(minutes=120),  # 03:00Z
                phase=PHASE_DECISION,
                event_kind="check_in",
                actor_id="actor:maya",
                dedup_token="seal:maya_check",
                payload={"summary": "Quick check-in."},
            )
            await sched.run_until(until=T_START + timedelta(hours=3))

    try:
        with caplog.at_level(logging.DEBUG, logger="pgcompany"):
            asyncio.run(_run_sim())

        # 3. Seal & upload zstd log segments -> verify canary ONLY in log_segments, 0 in PG/DEBUG!
        up = log_writer.flush()
        assert up.uploaded_new >= 2 and up.failed_count == 0
        reader = LogSegmentReader(obj_store)
        body_recs = list(reader.iter_records(company_id=cid, stream_kinds=("audit_body",)))
        usage_recs = list(reader.iter_records(company_id=cid, stream_kinds=("llm_usage",)))
        assert len(usage_recs) == llm_call_count and llm_call_count >= 5
        assert any(raw_canary in json.dumps(r.payload) for r in body_recs)
        assert_zero_body_diagnostic_logs(
            [r.getMessage() for r in caplog.records],
            forbidden_markers=(secret_key, raw_canary),
        )

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                # Zero raw canary bytes leaked into ANY public PostgreSQL table!
                cur.execute(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public' AND tablename <> 'alembic_version'"
                )
                for (tname,) in cur.fetchall():
                    cur.execute(
                        sql.SQL(
                            "SELECT count(*) FROM {} WHERE row_to_json({})::text LIKE %s"
                        ).format(sql.Identifier(tname), sql.Identifier(tname)),
                        (f"%{raw_canary}%",),
                    )
                    assert cur.fetchone() == (0,), f"Raw LLM canary leaked into PG table {tname}!"

                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                seq_row = cur.fetchone()
                assert seq_row is not None
                final_seq = int(seq_row[0])

            # 4. Verify TC-12 memory invalidation + TC-16 comment ACL cascade + Inspector diff!
            t_end = T_START + timedelta(hours=3)
            maya_obs = observe(
                conn,
                company_id=cid,
                principal_id="actor:maya",
                snapshot_seq=final_seq,
                as_of=t_end,
            )
            assert maya_obs.memories == ()  # strict_revoke invalidated doc:pricing_draft memory!
            assert all(
                r.entity_id not in ("doc:pricing_draft", "comment:helena_priv")
                for r in maya_obs.records
            )

            gap_doc = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:maya",
                entity_id="doc:pricing_draft",
                snapshot_seq=final_seq,
                as_of=t_end,
            )
            assert gap_doc.reason == "ACL_DENIED"
            assert gap_doc.revocation_evidence is not None
            assert gap_doc.revocation_evidence.revocation_kind == "entity_acl_shrunk"

            # 5. Director 5-step diagnosis sees clean 'healthy' company (ob:q4_pricing closed!)
            diag = director.diagnose_blockages(
                conn, company_id=cid, snapshot_seq=final_seq, as_of=t_end
            )
            assert diag.overall_category == "healthy"
            assert diag.should_intervene is False

            # 6. Mark terminal & continue_company() with Maya offboarding -> Inspector explains!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'finished', sim_clock = %s "
                    "WHERE company_id = %s",
                    (t_end, cid),
                )
            q2 = director.continue_from_terminal(
                conn,
                parent_company_id=cid,
                from_snapshot_seq=final_seq,
                continuation_spec=ContinuationSpec(
                    start_time=t_end + timedelta(days=1),
                    horizon_end=t_end + timedelta(days=5),
                    delta=ContinuationDelta(
                        departures=(ActorDepartureSpec(actor_id="actor:maya"),)
                    ),
                ),
            )
            created.append(q2.child_company_id)

            gap_dep = explain_visibility_gap(
                conn,
                company_id=q2.child_company_id,
                principal_id="actor:maya",
                entity_id="doc:pricing_final",
                snapshot_seq=q2.tick0_commit_seq,
                as_of=t_end + timedelta(days=1),
            )
            assert gap_dep.reason == "ACL_DENIED"
            assert gap_dep.revocation_evidence is not None
            assert gap_dep.revocation_evidence.revocation_kind == "actor_departed"
    finally:
        log_writer.close()
        for comp_id in created:
            company_purger(comp_id)


@pytest.mark.pg_integration
def test_m3_seal_software_eng_domain_neutrality_across_scheduler_director_and_inspector(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Proves M3 (Director + Scheduler + Barrier + Inspector) is 100% domain-agnostic."""
    dom_reg = build_default_registry()
    director = Director(registry=dom_reg)
    t0 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)

    spec = CompanyBootstrapSpec(
        org_name="ForgeWorks Engineering",
        domain_pack="software_eng",
        root_seed="m3-seal-sweng",
        start_time=t0,
        horizon_end=t0 + timedelta(days=3),
        expected_internal_headcount=2,
        expected_external_count=0,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:alice",
                actor_kind="internal",
                display_name="Alice",
                role_title="Staff Engineer",
                capabilities=("release_manager", "security_officer"),
                work_schedule=WorkScheduleSpec(
                    timezone="UTC", shift_start="09:00", shift_end="17:00"
                ),
            ),
            ActorBootstrapSpec(
                actor_id="actor:bob",
                actor_kind="internal",
                display_name="Bob",
                role_title="Senior Engineer",
                reports_to="actor:alice",
                capabilities=("code_reviewer",),
                work_schedule=WorkScheduleSpec(
                    timezone="UTC", shift_start="09:00", shift_end="17:00"
                ),
            ),
        ),
        groups=(
            GroupBootstrapSpec(
                group_id="space:secops",
                group_kind="space",
                display_name="SecOps Vault",
                member_actor_ids=("actor:alice",),
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Software Engineering Release Policy."),
        outcomes=(
            OutcomeBootstrapSpec(
                obligation_id="ob:fix_cve",
                owner_id="actor:bob",
                requester_id="actor:alice",
                due_at=t0 + timedelta(days=2),
                required_artifact="pr:cve_fix",
            ),
        ),
    )

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres, gate, _launch = director.approve_and_launch_company(
            conn, spec, human_confirmed=True, operator_or_rule="ops:sweng_seal"
        )
    cid = bres.company_id
    assert gate.approved is True

    try:
        # 1. Run software_eng PR workflow & embargoed issue via M3 DiscreteEventScheduler!
        def _sweng_decider(ctx: BarrierDecisionContext) -> ActionProposal:
            if ctx.event.event_kind == "file_issue":
                return ActionProposal.tool_call(
                    "create_issue",
                    {
                        "issue_id": "issue:cve_99",
                        "title": "Embargoed Auth Bug",
                        "body": "Token validation bypass.",
                        "severity": "critical",
                        "visibility": "container",
                        "space_id": "space:secops",
                    },
                )
            if ctx.event.event_kind == "open_pr":
                return ActionProposal.tool_call(
                    "open_pull_request",
                    {
                        "pr_id": "pr:cve_fix",
                        "title": "Fix auth token validation",
                        "body": "Adds strict signature check.",
                        "source_branch": "fix/cve-99",
                        "head_sha": "a" * 40,
                        "visibility": "internal",
                    },
                )
            if ctx.event.event_kind == "review_pr":
                return ActionProposal.tool_call(
                    "submit_code_review",
                    {
                        "pr_id": "pr:cve_fix",
                        "decision": "approved",
                        "body": "Verified signature fix.",
                    },
                )
            if ctx.event.event_kind == "merge_pr":
                return ActionProposal.tool_call(
                    "merge_pull_request",
                    {
                        "pr_id": "pr:cve_fix",
                        "merge_note": "Merging approved CVE fix.",
                        "close_obligation_id": "ob:fix_cve",
                    },
                )
            return ActionProposal.wait("no_actionable_work")

        sched = DiscreteEventScheduler(
            conn_factory=_conn_factory(db_cfg.pooled_dsn),
            company_id=cid,
            worker_epoch=1,
            registry=dom_reg,
            decider=StubBarrierDecider(_sweng_decider),
        )
        sched.enqueue_event(
            scheduled_time=t0 + timedelta(minutes=10),
            phase=PHASE_DECISION,
            event_kind="file_issue",
            actor_id="actor:alice",
            dedup_token="sw:1:issue",
        )
        sched.enqueue_event(
            scheduled_time=t0 + timedelta(minutes=20),
            phase=PHASE_DECISION,
            event_kind="open_pr",
            actor_id="actor:bob",
            dedup_token="sw:2:pr",
        )
        sched.enqueue_event(
            scheduled_time=t0 + timedelta(minutes=30),
            phase=PHASE_DECISION,
            event_kind="review_pr",
            actor_id="actor:alice",
            dedup_token="sw:3:review",
        )
        sched.enqueue_event(
            scheduled_time=t0 + timedelta(minutes=40),
            phase=PHASE_DECISION,
            event_kind="merge_pr",
            actor_id="actor:bob",
            dedup_token="sw:4:merge",
        )
        run_res = asyncio.run(sched.run_until(until=t0 + timedelta(hours=1)))
        assert run_res.timestamps_processed == 4

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                srow = cur.fetchone()
                assert srow is not None
                cur_seq = int(srow[0])

            # 2. Inspector explain_visibility_gap works identically on software_eng entities!
            gap_bob = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:bob",
                entity_id="issue:cve_99",
                snapshot_seq=cur_seq,
                as_of=t0 + timedelta(hours=1),
            )
            assert gap_bob.reason == "ACL_DENIED"
            assert gap_bob.revocation_evidence is not None
            assert gap_bob.revocation_evidence.revocation_kind == "never_authorized"

            gap_pr = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:alice",
                entity_id="pr:cve_fix",
                snapshot_seq=cur_seq,
                as_of=t0 + timedelta(hours=1),
            )
            assert gap_pr.reason == "VISIBLE"

            # 3. Director selection control validates software_eng canonical tools!
            with pytest.raises(DirectorPermissionError) as e_rd:
                director.adjust_selection_weights(
                    conn,
                    company_id=cid,
                    worker_epoch=1,
                    control_key="sw_prep",
                    tool_name="read_record",
                    observed_ratio=0.1,
                    target_ratio=0.5,
                    operator_or_rule="director:sw",
                    reason="Bad prep boost",
                    expected_effect="Must fail",
                )
            assert e_rd.value.error_code == ERR_DIRECTOR_RULE_RELAXATION

            sel_ok = director.adjust_selection_weights(
                conn,
                company_id=cid,
                worker_epoch=1,
                control_key="sw_review",
                tool_name="submit_code_review",
                observed_ratio=0.2,
                target_ratio=0.6,
                operator_or_rule="director:sw",
                reason="Encourage timely PR reviews",
                expected_effect="Higher code review throughput",
            )
            assert sel_ok.applied is True

            # 4. Director 5-step diagnosis & causal timeline run cleanly on software_eng!
            diag = director.diagnose_blockages(
                conn, company_id=cid, snapshot_seq=cur_seq, as_of=t0 + timedelta(hours=1)
            )
            assert diag.overall_category == "healthy"
            assert diag.should_intervene is False
            assert len(list_control_interventions(conn, company_id=cid)) == 2
            pr_tl = inspect_causal_timeline(conn, company_id=cid, entity_id="pr:cve_fix")
            assert len(pr_tl.entries) >= 2
    finally:
        company_purger(cid)
