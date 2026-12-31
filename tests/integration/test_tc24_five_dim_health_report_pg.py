"""Live PostgreSQL 17 integration acceptance tests for TC-24 (A1–A5 + RLVR + quarantine)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.types.json import Jsonb

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.llm import LLMRequest, LLMResponse, LLMUsage
from pgcompany.contracts.operations import FiveStepDiagnosisReport
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.domains import build_default_registry
from pgcompany.evaluation._health_behavior import BEHAVIOR_CLASSIFIER_PROMPT
from pgcompany.evaluation._health_pathologies import assert_no_composite_score_keys
from pgcompany.evaluation.health_report import (
    InstrumentVersionMismatchError,
    agenerate_company_health_report,
    build_metric_trend_series,
    generate_company_health_report,
)
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.facade import create_company

pytestmark = pytest.mark.pg_integration


def _insert_verified_task_case(
    cur: psycopg.Cursor[Any],
    *,
    suite_id: uuid.UUID,
    case_index: int,
    company_id: uuid.UUID,
    task_id: str,
    cluster_id: str,
    shortcut_risk: str = "low",
    realism_band: str = "high",
    has_twin: bool = False,
    task_kind: str = "factual_qa",
) -> None:
    inp_sha = hashlib.sha256(f"{suite_id}:{case_index}:{task_id}".encode()).hexdigest()
    contract_json = {
        "task_id": task_id,
        "company_id": str(company_id),
        "task_kind": task_kind,
        "prompt": f"What is the latest status of workstream {task_id}?",
    }
    result_json = {
        "quality_facets": {
            "grounding_depth": {"evidence_cluster_id": cluster_id, "hop_count": 2},
            "shortcut_resistance": {"shortcut_risk": shortcut_risk},
            "realism_audit": {"realism_band": realism_band},
            "discriminability_and_balance": {"has_counterfactual_twin": has_twin},
        }
    }
    cur.execute(
        """
        INSERT INTO task_cases (
            suite_id, case_index, company_id, input_sha256, stage,
            contract_json, result_json
        ) VALUES (%s, %s, %s, %s, 'verified', %s, %s)
        """,
        (suite_id, case_index, company_id, inp_sha, Jsonb(contract_json), Jsonb(result_json)),
    )


def _insert_system_reminder_noise(
    conn: psycopg.Connection[Any],
    *,
    company_id: uuid.UUID,
    at_time: datetime,
    count: int = 100,
) -> None:
    """Inject ``count`` system entities + system action_ledger rows into a live company."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "SELECT current_commit_seq FROM companies WHERE company_id = %s FOR UPDATE",
            (company_id,),
        )
        base_seq = int(cur.fetchone()[0])  # type: ignore[index]
        for i in range(1, count + 1):
            seq = base_seq + i
            eid = f"msg:sys_reminder_{i:03d}"
            body = f"Automated system reminder #{i}: please submit your timesheet before Friday."
            sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
            cmd_id = f"sys-reminder-cmd-{i:03d}"
            cur.execute(
                """
                INSERT INTO events (
                    company_id, commit_seq, event_ordinal, event_type, command_id,
                    actor_id, observed_seq, origin_kind, payload_json, occurred_at
                ) VALUES (
                    %s, %s, 0, 'system_reminder', %s,
                    'actor:system', %s, 'system', '{}'::jsonb, %s
                )
                """,
                (company_id, seq, cmd_id, seq - 1, at_time),
            )
            cur.execute(
                """
                INSERT INTO entity_versions (
                    company_id, entity_id, version, entity_type, title, body_text,
                    metadata_json, content_sha256, acl_tokens, actor_id, actor_kind,
                    origin_kind, commit_seq, occurred_at, available_at, command_id
                ) VALUES (
                    %s, %s, 1, 'message', %s, %s,
                    '{}'::jsonb, %s, ARRAY[]::int4[], 'actor:system', 'system',
                    'system', %s, %s, %s, %s
                )
                """,
                (company_id, eid, f"System Reminder {i}", body, sha, seq, at_time, at_time, cmd_id),
            )
            cur.execute(
                """
                INSERT INTO action_ledger (
                    company_id, actor_id, actor_kind, tool_name, args_digest,
                    action_status, is_measurable_act, command_id, commit_seq, at_sim_time
                ) VALUES (
                    %s, 'actor:system', 'system', 'send_message', %s,
                    'committed', TRUE, %s, %s, %s
                )
                """,
                (company_id, sha, cmd_id, seq, at_time),
            )
        new_seq = base_seq + count
        cur.execute(
            "UPDATE companies SET current_commit_seq = %s WHERE company_id = %s",
            (new_seq, company_id),
        )
        cur.execute(
            "UPDATE company_index_watermarks SET bm25_seq = %s WHERE company_id = %s",
            (new_seq, company_id),
        )


def test_tc24_a1_a2_a3_a4_system_noise_clusters_b4_and_instrument_guard_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Acceptance A1, A2, A3, A4 on live PostgreSQL 17 (including Zero-DB-During-LLM proof)."""
    reg = build_default_registry()
    company_id: uuid.UUID | None = None
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=6,
                external_actors=1,
                days=7,
                seed="tc24-a1-a4",
                registry=reg,
            )
            company_id = boot.company_id
            assert company_id is not None

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT actor_id FROM actors
                     WHERE company_id = %s AND actor_kind = 'internal' AND is_active = TRUE
                     ORDER BY actor_id ASC
                    """,
                    (company_id,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT sim_clock, current_epoch, current_commit_seq "
                    "FROM companies WHERE company_id = %s",
                    (company_id,),
                )
                sim_clock, epoch, obs_seq = cur.fetchone()  # type: ignore[misc]

            # Record 10 real-people measurable acts (5 messages + 5 docs) via execute_tool
            for idx in range(10):
                actor = internals[idx % len(internals)]
                peer = internals[(idx + 1) % len(internals)]
                t_at = sim_clock + timedelta(minutes=15 * (idx + 1))
                if idx % 2 == 0:
                    rec = execute_tool(
                        conn,
                        ToolCallRequest(
                            company_id=company_id,
                            command_id=f"tc24-msg-{idx}",
                            worker_epoch=int(epoch),
                            actor_id=actor,
                            observed_seq=int(obs_seq),
                            as_of=t_at,
                            tool_name="send_message",
                            arguments={
                                "recipients": [peer],
                                "subject": f"Client Deliverable Update #{idx}",
                                "body": (
                                    f"Detailed update #{idx} covering Q4 staffing, budget "
                                    "variance, and sign-off schedule for the upcoming milestone."
                                ),
                                "message_kind": "email",
                            },
                        ),
                        registry=reg,
                    )
                else:
                    rec = execute_tool(
                        conn,
                        ToolCallRequest(
                            company_id=company_id,
                            command_id=f"tc24-doc-{idx}",
                            worker_epoch=int(epoch),
                            actor_id=actor,
                            observed_seq=int(obs_seq),
                            as_of=t_at,
                            tool_name="publish_document",
                            arguments={
                                "entity_id": f"doc:tc24_spec_{idx}",
                                "title": f"Workstream Spec #{idx}",
                                "body": (
                                    f"Comprehensive architecture and governance memo #{idx} "
                                    "outlining risk mitigations, delivery milestones, and reviews."
                                ),
                                "path": f"/specs/workstream_{idx}.md",
                                "visibility": "internal",
                            },
                        ),
                        registry=reg,
                    )
                assert rec.status == "committed", (
                    f"Tool call {idx} failed: {rec.error_code} {rec.message}"
                )
                if rec.commit_seq is not None:
                    obs_seq = rec.commit_seq

            # Sync bm25 watermark so S5 lag == 0
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE company_index_watermarks w
                       SET bm25_seq = c.current_commit_seq
                      FROM companies c
                     WHERE w.company_id = c.company_id
                       AND c.company_id = %s
                    """,
                    (company_id,),
                )

            # --- A1: Baseline B1a/B1b BEFORE injecting 100 system reminders ---
            r_before = generate_company_health_report(conn, company_id=company_id)
            b1a_before = r_before.get_metric("B1a_people_created_entity_mix")
            b1b_before = r_before.get_metric("B1b_people_measurable_action_mix")
            assert b1a_before.denominator == 10
            assert b1b_before.denominator == 10
            assert b1a_before.value == pytest.approx(0.5)
            assert b1b_before.value == pytest.approx(0.5)

            _insert_system_reminder_noise(
                conn,
                company_id=company_id,
                at_time=sim_clock + timedelta(hours=3),
                count=100,
            )

            # --- A2: Insert 20 verified task_cases sharing ONE evidence_cluster_id ---
            suite_id = uuid.uuid4()
            with conn.transaction(), conn.cursor() as cur:
                for i in range(20):
                    _insert_verified_task_case(
                        cur,
                        suite_id=suite_id,
                        case_index=i,
                        company_id=company_id,
                        task_id=f"task:dup_cluster_{i:02d}",
                        cluster_id="cluster:single_source_of_truth",
                        shortcut_risk="low" if i < 15 else "medium",
                        has_twin=(i < 4),
                    )

            # --- A3: Run sync B4 with 20% parse failure rate (2/10) ---
            call_count = 0

            def _clf_20pct_fail(_prompt: str) -> str:
                nonlocal call_count
                call_count += 1
                if call_count % 5 == 0:
                    return "<<<MALFORMED>>>"
                return json.dumps({"category": "artifact_delivery"})

            r_after = generate_company_health_report(
                conn,
                company_id=company_id,
                behavior_classifier=_clf_20pct_fail,
                behavior_classifier_id="det-20pct-fail",
            )

            # A1 assertion: EXACT zero delta after 100 system reminders!
            b1a_after = r_after.get_metric("B1a_people_created_entity_mix")
            b1b_after = r_after.get_metric("B1b_people_measurable_action_mix")
            assert b1a_after.numerator == b1a_before.numerator
            assert b1a_after.denominator == b1a_before.denominator
            assert b1a_after.value == b1a_before.value
            assert b1a_after.details["by_entity_type"] == b1a_before.details["by_entity_type"]
            assert b1b_after.numerator == b1b_before.numerator
            assert b1b_after.denominator == b1b_before.denominator
            assert b1b_after.value == b1b_before.value
            assert b1b_after.details["by_tool_name"] == b1b_before.details["by_tool_name"]

            # A2 assertion: 20 verified tasks / 1 unique cluster + PATHO-03 fired
            t1 = r_after.get_metric("T1_task_supply_and_independent_evidence_clusters")
            t2 = r_after.get_metric("T2_task_quality_facets_and_twin_balance")
            assert t1.numerator == 20
            assert t1.denominator == 1
            assert t1.value == pytest.approx(20.0)
            assert t2.numerator == 15
            assert t2.details["paired_twin_tasks"] == 4
            assert "PATHO-03" in {f.flag_id for f in r_after.pathological_flags}

            # A3 assertion: B4 20% parse failure isolated, never folded into 0, Manski width == 0.20
            b4 = r_after.get_metric("B4_stratified_behavior_taxonomy_audit")
            assert b4.sampling_audit is not None
            assert b4.sampling_audit.sampling_mode == "census_small_n"
            assert b4.sampling_audit.sampled_count == 10
            assert b4.sampling_audit.valid_classified_count == 8
            assert b4.sampling_audit.parse_failure_count == 2
            assert b4.sampling_audit.parse_failure_rate == pytest.approx(0.20)
            assert b4.sampling_audit.missingness_exceeds_5pct is True
            deliv = b4.sampling_audit.category_estimates["artifact_delivery"]
            assert deliv.conditional_point_estimate == pytest.approx(1.0)
            assert deliv.manski_bounds is not None
            assert deliv.manski_bounds[0] == pytest.approx(0.80)
            assert deliv.manski_bounds[1] == pytest.approx(1.0)

            # A3 async + Zero-DB-During-LLM proof via pg_stat_activity!
            idle_seen_during_llm: list[int] = []

            class _ZeroDbProbeLLM:
                async def complete(self, request: LLMRequest) -> LLMResponse:
                    with (
                        psycopg.connect(
                            db_cfg.direct_dsn, connect_timeout=5, autocommit=True
                        ) as probe_conn,
                        probe_conn.cursor() as pcur,
                    ):
                        pcur.execute(
                            """
                            SELECT COUNT(*)::int FROM pg_stat_activity
                             WHERE datname = current_database()
                               AND state = 'idle in transaction'
                            """
                        )
                        idle_seen_during_llm.append(int(pcur.fetchone()[0]))  # type: ignore[index]
                    return LLMResponse(
                        text='{"category": "proactive_coordination"}',
                        tool_calls=(),
                        stop_reason="stop",
                        requested_model="probe-llm",
                        served_model="probe-llm",
                        provider_id="stub",
                        profile_id="probe",
                        dialect="stub",
                        latency_ms=1.0,
                        usage=LLMUsage(input_tokens=10, output_tokens=5),
                    )

                async def aclose(self) -> None:
                    return None

            # Prove Zero-DB-During-LLM API guard refuses an open outer transaction!
            with conn.transaction(), pytest.raises(RuntimeError, match="IDLE"):
                generate_company_health_report(
                    conn,
                    company_id=company_id,
                    behavior_classifier=_clf_20pct_fail,
                )

            r_async = asyncio.run(
                agenerate_company_health_report(
                    conn,
                    company_id=company_id,
                    behavior_llm_provider=_ZeroDbProbeLLM(),
                    behavior_classifier_id="async-probe",
                )
            )
            assert idle_seen_during_llm and all(cnt == 0 for cnt in idle_seen_during_llm)
            assert r_async.get_metric(
                "B4_stratified_behavior_taxonomy_audit"
            ).value == pytest.approx(1.0)

            # --- A4: Zero composite score + 4-line definition cards + prompt-hash trend guard ---
            as_dict = r_after.to_dict()
            assert_no_composite_score_keys(as_dict)
            md = r_after.format_markdown()
            assert "strictly no composite/weighted realism score" in md
            assert "overall_score" not in md.lower()
            assert "realism_score" not in md.lower()

            all_cards = r_after.all_readings()
            assert len(all_cards) == 25  # 5 S + 4 P + 5 B + 4 M + 2 T + 5 R = 25 cards
            for rd in all_cards:
                lines = rd.definition.four_line_card()
                assert len(lines) == 4 and all(line.strip() for line in lines)

            # Modify externalized prompt -> different instrument_version -> trend refuses mix
            override_file = tmp_path / f"{BEHAVIOR_CLASSIFIER_PROMPT}.md"
            override_file.parent.mkdir(parents=True, exist_ok=True)
            override_file.write_text(
                "V2 rubric {{allowed_categories_json}} {{actor_role_title}} "
                "{{tool_name}} {{entity_type}} {{action_summary}}",
                encoding="utf-8",
            )
            r_v2 = generate_company_health_report(
                conn,
                company_id=company_id,
                behavior_classifier=_clf_20pct_fail,
                behavior_classifier_id="det-20pct-fail",
                prompt_override_dir=tmp_path,
            )
            with pytest.raises(InstrumentVersionMismatchError):
                build_metric_trend_series(
                    [
                        r_after.get_metric("B4_stratified_behavior_taxonomy_audit"),
                        r_v2.get_metric("B4_stratified_behavior_taxonomy_audit"),
                    ]
                )
    finally:
        if company_id is not None:
            company_purger(company_id)


def test_tc24_a5_reasonable_wait_rlvr_readiness_and_quarantine_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance A5: P1 reasonable_wait != blockage, R1–R5 RLVR slice, S1–S5 & PATHO-07."""
    reg = build_default_registry()
    company_id: uuid.UUID | None = None
    inserted_blob_sha: str | None = None
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=6,
                external_actors=1,
                days=7,
                seed="tc24-a5",
                registry=reg,
            )
            company_id = boot.company_id
            assert company_id is not None

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT actor_id FROM actors
                     WHERE company_id = %s AND actor_kind = 'internal' AND is_active = TRUE
                     ORDER BY actor_id ASC
                    """,
                    (company_id,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                owner_a, owner_b, departed = internals[0], internals[1], internals[-1]
                cur.execute(
                    "SELECT sim_clock, current_epoch, current_commit_seq "
                    "FROM companies WHERE company_id = %s",
                    (company_id,),
                )
                sim_clock, epoch, obs_seq = cur.fetchone()  # type: ignore[misc]

            # Give owner_a UTC 09:00-17:00 working hours and evaluate at 22:00 UTC (off-shift!)
            off_shift_now = sim_clock.astimezone(UTC).replace(hour=22, minute=0, second=0)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE actors
                       SET profile_json = profile_json || %s::jsonb
                     WHERE company_id = %s AND actor_id = %s
                    """,
                    (
                        json.dumps(
                            {
                                "timezone": "UTC",
                                "working_hours": {"start_hour": 9, "end_hour": 17},
                            }
                        ),
                        company_id,
                        owner_a,
                    ),
                )

            # Publish 2 long docs (> 4,000 chars) and evolve doc 1 to v2 (v1 superseded!)
            long_body_1 = "Executive Financial Forecast Section. " + ("Q4 revenue analysis. " * 240)
            long_body_2 = "Client Contract Master Appendix. " + (
                "Compliance clause details. " * 240
            )
            assert len(long_body_1) > 4_000 and len(long_body_2) > 4_000
            long_eid_1 = "doc:tc24_long_1"

            r1 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=company_id,
                    command_id="tc24-long-1",
                    worker_epoch=int(epoch),
                    actor_id=owner_b,
                    observed_seq=int(obs_seq),
                    as_of=off_shift_now - timedelta(hours=3),
                    tool_name="publish_document",
                    arguments={
                        "entity_id": long_eid_1,
                        "title": "Long Forecast Report",
                        "body": long_body_1,
                        "path": "/reports/long_forecast.md",
                        "visibility": "internal",
                    },
                ),
                registry=reg,
            )
            assert r1.status == "committed" and r1.commit_seq is not None
            obs_seq = r1.commit_seq

            r2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=company_id,
                    command_id="tc24-long-2",
                    worker_epoch=int(epoch),
                    actor_id=owner_b,
                    observed_seq=int(obs_seq),
                    as_of=off_shift_now - timedelta(hours=2),
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:tc24_long_2",
                        "title": "Long Legal Appendix",
                        "body": long_body_2,
                        "path": "/reports/long_appendix.md",
                        "visibility": "internal",
                    },
                ),
                registry=reg,
            )
            assert r2.status == "committed" and r2.commit_seq is not None
            obs_seq = r2.commit_seq

            r3 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=company_id,
                    command_id="tc24-long-1-v2",
                    worker_epoch=int(epoch),
                    actor_id=owner_b,
                    observed_seq=int(obs_seq),
                    as_of=off_shift_now - timedelta(hours=1),
                    tool_name="publish_document",
                    arguments={
                        "entity_id": long_eid_1,
                        "title": "Long Forecast Report v2",
                        "body": long_body_1 + " Updated sign-off note.",
                        "path": "/reports/long_forecast.md",
                        "expected_version": 1,
                        "visibility": "internal",
                    },
                ),
                registry=reg,
            )
            assert r3.status == "committed" and r3.commit_seq is not None
            cur_seq = r3.commit_seq

            # Attach CAS binary blob, non-author 'shown' receipt, dynamic revocation,
            # departed actor, invalidated memory, and 3 open + 1 routine obligations.
            blob_bytes = b"%PDF-1.4 synthetic attachment payload"
            inserted_blob_sha = hashlib.sha256(blob_bytes).hexdigest()
            next_seq = cur_seq + 1
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO blob_objects (binary_sha256, byte_size, mime_type, storage_uri)
                    VALUES (%s, %s, 'application/pdf', %s)
                    ON CONFLICT (binary_sha256) DO NOTHING
                    """,
                    (inserted_blob_sha, len(blob_bytes), f"cas://{inserted_blob_sha}.pdf"),
                )
                # Insert a fresh append-only entity with binary_sha256 (immutability trigger)
                cur.execute(
                    "SELECT acl_tokens FROM entity_versions "
                    "WHERE company_id = %s AND entity_id = %s AND version = 2",
                    (company_id, long_eid_1),
                )
                doc_acl = cur.fetchone()[0]  # type: ignore[index]
                pdf_body = (
                    "Signed PDF attachment summarizing Q4 governance approval and audit trails "
                    "for Project Meridian financial deliverables."
                )
                pdf_sha = hashlib.sha256(pdf_body.encode("utf-8")).hexdigest()
                cur.execute(
                    """
                    INSERT INTO events (
                        company_id, commit_seq, event_ordinal, event_type, command_id,
                        actor_id, observed_seq, origin_kind, payload_json, occurred_at
                    ) VALUES (
                        %s, %s, 0, 'entity_created', 'tc24-pdf-attach',
                        %s, %s, 'actor', '{}'::jsonb, %s
                    )
                    """,
                    (company_id, next_seq, owner_b, cur_seq, off_shift_now - timedelta(minutes=20)),
                )
                cur.execute(
                    """
                    INSERT INTO entity_versions (
                        company_id, entity_id, version, entity_type, title, body_text,
                        metadata_json, binary_sha256, content_sha256, acl_tokens,
                        actor_id, actor_kind, origin_kind, commit_seq, occurred_at,
                        available_at, command_id
                    ) VALUES (
                        %s, 'doc:tc24_pdf_attachment', 1, 'document', 'Signed PDF Attachment',
                        %s, '{}'::jsonb, %s, %s, %s, %s, 'internal', 'actor', %s, %s, %s,
                        'tc24-pdf-attach'
                    )
                    """,
                    (
                        company_id,
                        pdf_body,
                        inserted_blob_sha,
                        pdf_sha,
                        doc_acl,
                        owner_b,
                        next_seq,
                        off_shift_now - timedelta(minutes=20),
                        off_shift_now - timedelta(minutes=20),
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO visibility_receipts (
                        company_id, principal_id, entity_id, version,
                        receipt_kind, commit_seq, at_sim_time
                    ) VALUES (%s, %s, %s, 2, 'shown', %s, %s)
                    """,
                    (
                        company_id,
                        owner_a,
                        long_eid_1,
                        cur_seq,
                        off_shift_now - timedelta(minutes=30),
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO org_groups (
                        company_id, group_id, group_kind, display_name
                    ) VALUES (%s, 'group:revoked_audit', 'team', 'Revoked Audit Group')
                    """,
                    (company_id,),
                )
                cur.execute(
                    """
                    INSERT INTO group_memberships (
                        company_id, group_id, member_id, member_kind,
                        commit_seq, available_at, superseded_seq, is_active
                    ) VALUES
                        (%s, 'group:revoked_audit', %s, 'actor', %s, %s, %s, TRUE),
                        (%s, 'group:revoked_audit', %s, 'actor', %s, %s, NULL, FALSE)
                    """,
                    (
                        company_id,
                        owner_a,
                        cur_seq,
                        off_shift_now - timedelta(hours=1),
                        next_seq,
                        company_id,
                        owner_a,
                        next_seq,
                        off_shift_now,
                    ),
                )
                cur.execute(
                    """
                    UPDATE actors SET is_active = FALSE
                     WHERE company_id = %s AND actor_id = %s
                    """,
                    (company_id, departed),
                )
                cur.execute(
                    """
                    UPDATE principal_token_sets
                       SET token_ids = ARRAY[]::int4[]
                     WHERE company_id = %s AND principal_id = %s
                    """,
                    (company_id, departed),
                )
                cur.execute(
                    """
                    INSERT INTO actor_memories (
                        memory_id, company_id, actor_id, memory_kind, content_text,
                        source_entity_refs, observed_seq, observed_at, invalidated_at_seq
                    ) VALUES (
                        %s, %s, %s, 'belief', 'Old Q3 pricing tier before renewal',
                        %s, %s, %s, %s
                    )
                    """,
                    (
                        uuid.uuid4(),
                        company_id,
                        owner_a,
                        [long_eid_1],
                        cur_seq,
                        off_shift_now - timedelta(hours=2),
                        next_seq,
                    ),
                )
                cur.execute("DELETE FROM obligations WHERE company_id = %s", (company_id,))
                for idx in range(3):
                    cur.execute(
                        """
                        INSERT INTO obligations (
                            company_id, obligation_id, owner_id, requester_id,
                            source_entity_id, obligation_kind, state, due_at
                        ) VALUES (%s, %s, %s, %s, %s, 'outcome', 'open', %s)
                        """,
                        (
                            company_id,
                            f"ob:tc24_wait_{idx}",
                            owner_a,
                            owner_b,
                            long_eid_1,
                            off_shift_now + timedelta(hours=14 + idx),
                        ),
                    )
                cur.execute(
                    """
                    INSERT INTO obligations (
                        company_id, obligation_id, owner_id, requester_id,
                        source_entity_id, obligation_kind, state, due_at
                    ) VALUES (%s, 'ob:tc24_routine_0', %s, %s, %s, 'routine', 'open', %s)
                    """,
                    (
                        company_id,
                        owner_a,
                        owner_b,
                        long_eid_1,
                        off_shift_now + timedelta(hours=24),
                    ),
                )
                cur.execute(
                    """
                    UPDATE companies
                       SET current_commit_seq = %s,
                           sim_clock = %s,
                           lifecycle_state = 'finished'
                     WHERE company_id = %s
                    """,
                    (next_seq, off_shift_now, company_id),
                )
                cur.execute(
                    "UPDATE company_index_watermarks SET bm25_seq = %s WHERE company_id = %s",
                    (next_seq, company_id),
                )

            report = generate_company_health_report(
                conn, company_id=company_id, as_of=off_shift_now
            )

            # Structural S1–S5 all 0 on healthy snapshot
            for sid in (
                "S1_reporting_tree_acyclic",
                "S2_acl_internal_token_integrity",
                "S3_entity_version_monotonicity_and_time_order",
                "S4_cas_blob_and_obligation_referential_integrity",
                "S5_index_watermark_lag",
            ):
                assert report.get_metric(sid).numerator == 0, f"{sid} had violations"
            assert "PATHO-07" not in {f.flag_id for f in report.pathological_flags}

            # P1: off-shift owner -> reasonable_wait, NOT true blockage!
            p1 = report.get_metric("P1_true_blockage_vs_reasonable_wait")
            assert p1.numerator == 0
            assert p1.denominator == 3  # routine obligation excluded!
            assert p1.value == 0.0
            assert p1.details["reasonable_wait_count"] == 3

            # R1–R5 RLVR Readiness Slice exact assertions
            rlvr = report.rlvr_readiness
            assert rlvr.long_doc_count == 2  # v1 superseded not double-counted!
            assert rlvr.multiversion_or_future_count >= 1
            assert rlvr.dynamic_revocation_count == 1
            assert rlvr.departed_actor_count == 1
            assert rlvr.invalidated_memory_count == 1
            assert rlvr.pending_write_obligation_count == 3  # routine excluded!
            assert rlvr.live_entity_count > 0
            assert rlvr.entities_per_internal_actor is not None

            # M2/M3 coverage detected
            m2 = report.get_metric("M2_multi_version_evolution_ratio")
            assert m2.numerator is not None and m2.numerator >= 1
            m3 = report.get_metric("M3_binary_and_shown_receipt_coverage")
            assert m3.numerator is not None and m3.numerator >= 1
            assert m3.details["with_cas_blob"] == 1

            # Fail-closed guards: historical snapshot_seq & mismatched blockage_report
            with pytest.raises(ValueError, match="mixed-watermark"):
                generate_company_health_report(conn, company_id=company_id, snapshot_seq=0)

            wrong_blockage = FiveStepDiagnosisReport(
                company_id=uuid.uuid4(),
                lifecycle_state="finished",
                director_phase="terminal",
                snapshot_seq=next_seq,
                sim_clock=off_shift_now,
                overall_category="healthy",
                should_intervene=False,
                step_counts={},
                obligation_diagnoses=(),
                recommended_interventions=(),
            )
            with pytest.raises(ValueError, match="company_id"):
                generate_company_health_report(
                    conn, company_id=company_id, blockage_report=wrong_blockage
                )
            stale_blockage = FiveStepDiagnosisReport(
                company_id=company_id,
                lifecycle_state="finished",
                director_phase="terminal",
                snapshot_seq=0,
                sim_clock=off_shift_now,
                overall_category="healthy",
                should_intervene=False,
                step_counts={},
                obligation_diagnoses=(),
                recommended_interventions=(),
            )
            with pytest.raises(ValueError, match="snapshot_seq"):
                generate_company_health_report(
                    conn, company_id=company_id, blockage_report=stale_blockage
                )

            # Corrupt S2 (wipe @internal from owner_a) + S5 (lag bm25_seq on finished company)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE principal_token_sets
                       SET token_ids = ARRAY[]::int4[]
                     WHERE company_id = %s AND principal_id = %s
                    """,
                    (company_id, owner_a),
                )
                cur.execute(
                    """
                    UPDATE company_index_watermarks
                       SET bm25_seq = GREATEST(0, bm25_seq - 2)
                     WHERE company_id = %s
                    """,
                    (company_id,),
                )
            quarantined = generate_company_health_report(
                conn, company_id=company_id, as_of=off_shift_now
            )
            assert quarantined.get_metric("S2_acl_internal_token_integrity").numerator == 1
            assert quarantined.get_metric("S5_index_watermark_lag").numerator == 2
            assert "PATHO-07" in {f.flag_id for f in quarantined.pathological_flags}
    finally:
        if company_id is not None:
            company_purger(company_id)
        if inserted_blob_sha is not None:
            with (
                psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
                dconn.cursor() as dcur,
            ):
                dcur.execute(
                    "DELETE FROM blob_objects WHERE binary_sha256 = %s",
                    (inserted_blob_sha,),
                )


def test_tc24_harden_s1_s2_b3_as_of_suite_id_and_bad_bool_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Hardening regressions on live PG 17: S1, S2 offboarding, B3 window, as_of, suite_id, B1b."""
    reg = build_default_registry()
    company_id: uuid.UUID | None = None
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=6,
                external_actors=1,
                days=7,
                seed="tc24-harden-pg",
                registry=reg,
            )
            company_id = boot.company_id
            assert company_id is not None

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT actor_id FROM actors
                     WHERE company_id = %s AND actor_kind = 'internal' AND is_active = TRUE
                     ORDER BY actor_id ASC
                    """,
                    (company_id,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                e1, e2, e3, dep_a, dep_b = (
                    internals[0],
                    internals[1],
                    internals[2],
                    internals[4],
                    internals[5],
                )
                cur.execute(
                    "SELECT sim_clock, current_commit_seq FROM companies WHERE company_id = %s",
                    (company_id,),
                )
                sim_clock, cur_seq = cur.fetchone()  # type: ignore[misc]
                cur_seq = int(cur_seq)

            # 1. Historical as_of != header.sim_clock MUST fail-closed with ValueError!
            with pytest.raises(ValueError, match="mixed-timestamp"):
                generate_company_health_report(
                    conn,
                    company_id=company_id,
                    as_of=sim_clock - timedelta(days=30),
                )

            # 2. Construct S1 (leaf e3 -> e2 <-> e1 + departed cycle dep_a <-> dep_b),
            #    S2 (dep_a retains @internal while dep_b is cleanly cleared),
            #    B3 (Probe 10c: 24h routine pair + rejected->committed + 5m committed repeat),
            #    B1b (delete_document_comment NOT comm + submit_code_review IS comm),
            #    T1/T2 (2 suites + corrupt "not_a_bool" has_counterfactual_twin!).
            suite_a = uuid.uuid4()
            suite_b = uuid.uuid4()
            d_routine = hashlib.sha256(b"daily-routine-args").hexdigest()
            d_retry = hashlib.sha256(b"retry-once-args").hexdigest()
            d_spam = hashlib.sha256(b"spam-repeat-args").hexdigest()
            with conn.transaction(), conn.cursor() as cur:
                # Clear existing reports_to edges and build exact graph
                cur.execute(
                    "DELETE FROM entity_edges WHERE company_id = %s AND edge_kind = 'reports_to'",
                    (company_id,),
                )
                for src, dst in ((e3, e2), (e2, e1), (e1, e2), (dep_a, dep_b), (dep_b, dep_a)):
                    cur.execute(
                        """
                        INSERT INTO entity_edges (
                            company_id, src_entity_id, dst_entity_id, edge_kind,
                            commit_seq, available_at, is_active
                        ) VALUES (%s, %s, %s, 'reports_to', %s, %s, TRUE)
                        """,
                        (company_id, src, dst, cur_seq, sim_clock),
                    )
                # Depart dep_a (retain @internal -> S2 violation) & dep_b (cleanly cleared)
                cur.execute(
                    """
                    UPDATE actors SET is_active = FALSE
                     WHERE company_id = %s AND actor_id IN (%s, %s)
                    """,
                    (company_id, dep_a, dep_b),
                )
                cur.execute(
                    """
                    UPDATE principal_token_sets
                       SET token_ids = ARRAY[]::int4[]
                     WHERE company_id = %s AND principal_id = %s
                    """,
                    (company_id, dep_b),
                )

                # B3 + B1b action_ledger rows (6 total people measurable acts):
                # - e1: 2 identical committed acts 24h apart -> 0 spins
                # - e2: rejected then identical committed 1m later -> 1 spin (NOT 2!)
                # - e3: 2 identical committed acts 5m apart -> 1 spin (total = 2/6)
                acts = [
                    (
                        e1,
                        "delete_document_comment",
                        "committed",
                        d_routine,
                        "b3-1",
                        sim_clock - timedelta(hours=24),
                    ),
                    (e1, "delete_document_comment", "committed", d_routine, "b3-2", sim_clock),
                    (
                        e2,
                        "submit_code_review",
                        "rejected",
                        d_retry,
                        "b3-3",
                        sim_clock - timedelta(minutes=2),
                    ),
                    (
                        e2,
                        "submit_code_review",
                        "committed",
                        d_retry,
                        "b3-4",
                        sim_clock - timedelta(minutes=1),
                    ),
                    (
                        e3,
                        "publish_document",
                        "committed",
                        d_spam,
                        "b3-5",
                        sim_clock - timedelta(minutes=5),
                    ),
                    (e3, "publish_document", "committed", d_spam, "b3-6", sim_clock),
                ]
                for aid, tool, status, dig, cmd, t_at in acts:
                    cur.execute(
                        """
                        INSERT INTO action_ledger (
                            company_id, actor_id, actor_kind, tool_name, args_digest,
                            action_status, is_measurable_act, command_id, commit_seq, at_sim_time
                        ) VALUES (%s, %s, 'internal', %s, %s, %s, TRUE, %s, %s, %s)
                        """,
                        (company_id, aid, tool, dig, status, cmd, cur_seq, t_at),
                    )

                # Insert task_cases across 2 suites including malformed boolean text!
                for idx, (sid, cid_str, raw_twin) in enumerate(
                    [
                        (suite_a, "c:a1", "not_a_bool"),
                        (suite_a, "c:a2", "true"),
                        (suite_b, "c:b1", ""),
                    ]
                ):
                    sha = hashlib.sha256(f"harden-tc-{idx}".encode()).hexdigest()
                    cur.execute(
                        """
                        INSERT INTO task_cases (
                            suite_id, case_index, company_id, input_sha256, stage,
                            contract_json, result_json
                        ) VALUES (%s, %s, %s, %s, 'verified', %s, %s)
                        """,
                        (
                            sid,
                            idx,
                            company_id,
                            sha,
                            Jsonb({"task_id": f"t:{idx}", "task_kind": "factual_qa"}),
                            Jsonb(
                                {
                                    "quality_facets": {
                                        "grounding_depth": {"evidence_cluster_id": cid_str},
                                        "shortcut_resistance": {"shortcut_risk": "low"},
                                        "realism_audit": {"realism_band": "high"},
                                        "discriminability_and_balance": {
                                            "has_counterfactual_twin": raw_twin
                                        },
                                    }
                                }
                            ),
                        ),
                    )

                cur.execute(
                    "UPDATE company_index_watermarks SET bm25_seq = %s WHERE company_id = %s",
                    (cur_seq, company_id),
                )

            rep_all = generate_company_health_report(conn, company_id=company_id)

            # S1: strictly 2 active cycle nodes (e1, e2) — NOT leaf e3, NOT departed dep_a/dep_b!
            s1 = rep_all.get_metric("S1_reporting_tree_acyclic")
            assert s1.numerator == 2
            assert s1.denominator == 4  # 6 - 2 departed

            # S2: catches dep_a retaining @internal -> departed_with_active_tokens == 1 & PATHO-07!
            s2 = rep_all.get_metric("S2_acl_internal_token_integrity")
            assert s2.numerator == 1
            assert s2.details["departed_with_active_tokens"] == 1
            assert s2.details["active_violations"] == 0
            assert "PATHO-07" in {f.flag_id for f in rep_all.pathological_flags}

            # B3: exact 2/6 (1 rejected + 1 <=30m repeat; 24h routine & retry-success spared!)
            b3 = rep_all.get_metric("B3_no_progress_spin_rate")
            assert b3.numerator == 2
            assert b3.denominator == 6

            # B1b: 5 committed acts (2 delete_document_comment + 1 submit_code_review + 2 docs)
            # Only submit_code_review counts as communication (1/5); delete_* excluded!
            b1b = rep_all.get_metric("B1b_people_measurable_action_mix")
            assert b1b.numerator == 1
            assert b1b.denominator == 5
            assert b1b.details["matched_communication_tools"] == ["submit_code_review"]

            # B2: active_participation_ratio disclosed (3 acting out of 4 active internal = 0.75)
            b2 = rep_all.get_metric("B2_actor_behavioral_diversity_gini_and_jsd")
            assert b2.details["active_participation_ratio"] == pytest.approx(0.75)

            # T1/T2: corrupt "not_a_bool" / "" did NOT crash PG; suite_id filters cleanly!
            assert (
                rep_all.get_metric("T1_task_supply_and_independent_evidence_clusters").numerator
                == 3
            )
            assert (
                rep_all.get_metric("T2_task_quality_facets_and_twin_balance").details[
                    "paired_twin_tasks"
                ]
                == 1
            )

            rep_suite_a = generate_company_health_report(
                conn, company_id=company_id, suite_id=suite_a
            )
            t1_a = rep_suite_a.get_metric("T1_task_supply_and_independent_evidence_clusters")
            assert t1_a.numerator == 2
            assert t1_a.denominator == 2
            assert t1_a.details["suite_id"] == str(suite_a)
    finally:
        if company_id is not None:
            company_purger(company_id)
