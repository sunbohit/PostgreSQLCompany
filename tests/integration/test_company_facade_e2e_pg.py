"""Live PG 17 anti-corrosion E2E tests for PR-Facade (3 packs, MockTransport LLM, RLVR, CLI)."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
import uuid
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import psycopg
import pytest
import yaml

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds, sample_enterprise_structures
from pgcompany.contracts.config import (
    DatabaseConfig,
    LLMAuthConfig,
    LLMConfig,
    LLMProfileConfig,
    LLMProviderConfig,
)
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import OverlayStoreAdapter, extract_rl_tasks_from_company
from pgcompany.simulation.facade import create_company, run_company_simulation
from pgcompany.store.log_segments import (
    LocalLogObjectStore,
    LogSegmentReader,
    assert_zero_body_diagnostic_logs,
)

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_facade_acceptance_4_and_6_three_packs_snapshot_and_path_b_to_path_a_bridge_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[UUID], None],
) -> None:
    """Acceptance #4 & #6: all 3 packs create+simulate+freeze -> Path A RLVR + Overlay bridge."""
    cf = _conn_factory(db_cfg.pooled_dsn)
    created: list[UUID] = []

    try:
        for pack in ("knowledge_collab", "software_eng", "supply_chain"):
            with cf() as conn:
                boot = create_company(
                    conn,
                    domain_pack=pack,
                    actors=4,
                    external_actors=1,
                    days=2,
                    seed=f"facade-3pack-{pack}",
                )
            created.append(boot.company_id)

            sim = run_company_simulation(
                cf,
                company_id=boot.company_id,
                freeze_snapshot=True,
                snapshot_label="daily",
            )
            assert sim.domain_pack == pack
            assert sim.split_tag == "eval_holdout"
            assert sim.llm_enabled is False
            assert sim.frozen_snapshot is not None
            assert sim.scheduler_result.total_events_processed >= 3

            with cf() as conn, conn.cursor() as cur:
                # Persisted fail-closed split_tag in companies.config_json
                cur.execute(
                    "SELECT config_json->>'split_tag' FROM companies WHERE company_id = %s",
                    (boot.company_id,),
                )
                srow = cur.fetchone()
                assert srow is not None and srow[0] == "eval_holdout"

                # Events, obligations, and ALL 3 built-in Phase Handlers executed cleanly!
                cur.execute("SELECT count(*) FROM events WHERE company_id = %s", (boot.company_id,))
                ev_row = cur.fetchone()
                assert ev_row is not None and int(ev_row[0]) > 0
                cur.execute(
                    "SELECT count(*) FROM obligations WHERE company_id = %s", (boot.company_id,)
                )
                ob_row = cur.fetchone()
                assert ob_row is not None and int(ob_row[0]) > 0
                cur.execute(
                    """
                    SELECT DISTINCT event_kind
                      FROM sim_event_queue
                     WHERE company_id = %s AND status = 'done'
                    """,
                    (boot.company_id,),
                )
                done_kinds = {str(r[0]) for r in cur.fetchall()}
                assert {"routine_due", "arrival_trigger", "arrival_deadline_check"} <= done_kinds

                # Verify arrival_deadline_check handler actually transitioned expired arrivals
                cur.execute(
                    """
                    SELECT count(*) FROM obligations
                     WHERE company_id = %s AND state = 'missed'
                    """,
                    (boot.company_id,),
                )
                missed_row = cur.fetchone()
                assert missed_row is not None and int(missed_row[0]) >= 1

                cur.execute(
                    "SELECT count(*) FROM company_snapshots WHERE snapshot_id = %s",
                    (sim.frozen_snapshot.snapshot_id,),
                )
                sn_row = cur.fetchone()
                assert sn_row is not None and int(sn_row[0]) == 1

        # Acceptance #6: Path B -> Path A RLVR extraction + Overlay + retrieval tools bridge
        bridge_cid = created[0]
        with cf() as conn:
            batch = extract_rl_tasks_from_company(conn, company_id=bridge_cid, max_tasks=4)
            assert batch.tasks, "Expected extract_rl_tasks_from_company to mine tasks"
            assert all(c.contract.anchor.split_tag == "eval_holdout" for c in batch.tasks)

            first_anchor = batch.tasks[0].contract.anchor
            cur_seq = first_anchor.snapshot_seq
            cur_time = first_anchor.as_of
            br = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=bridge_cid,
                base_snapshot_seq=cur_seq,
                branch_id="facade-bridge-ov",
                slot_id=0,
            )

        async def _run_bridge_session() -> None:
            sess = LocalEnvSession(
                cf,
                registry=build_default_registry(),
                enable_retrieval_tools=True,
            )
            try:
                anchor = TaskAnchor(
                    company_id=bridge_cid,
                    principal_id="actor:emp_00",
                    snapshot_seq=cur_seq,
                    as_of=cur_time,
                    split_tag="eval_holdout",
                )
                obs = await sess.reset(anchor, branch=br)
                assert len(obs.records) >= 1
                srch = await sess.step(
                    ActionProposal.tool_call(
                        "search_records", {"query_text": "charter", "limit": 5}
                    )
                )
                assert srch.receipt is not None and srch.receipt.status == "committed"
                pg = await sess.step(
                    ActionProposal.tool_call("read_record_page", {"entity_id": "doc:org_charter"})
                )
                assert pg.receipt is not None and pg.receipt.status == "committed"
                assert pg.receipt.result["read_scope"] == "full"
            finally:
                await sess.release()

        try:
            asyncio.run(_run_bridge_session())
        finally:
            with cf() as conn:
                OverlayStoreAdapter.release_branch(conn, br)
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created:
            company_purger(cid)


def test_facade_acceptance_5_yaml_spec_mock_llm_and_zero_body_logs_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[UUID], None],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Acceptance #5: YAML spec + MockTransport LLMRegistry + zstd zero-body log segments."""
    cf = _conn_factory(db_cfg.pooled_dsn)
    cid: UUID | None = None
    env_var = "PGCOMPANY_FACADE_TEST_KEY"
    secret_key = f"mock-facade-{uuid.uuid4().hex[:10]}"
    body_canary = "RAW_LLM_CANARY_FACADE_7741"

    sample_spec = sample_enterprise_structures(
        root_seed="facade-yaml-llm",
        count=1,
        bounds=SamplingBounds(
            internal_size_range=(4, 4),
            hierarchy_depth_range=(2, 2),
            external_count_range=(1, 1),
            domain_packs=("knowledge_collab",),
            horizon_days=2,
        ),
    )[0].spec
    spec_path = tmp_path / "company_spec.yaml"
    spec_path.write_text(yaml.safe_dump(sample_spec.model_dump(mode="json")), encoding="utf-8")

    llm_cfg = LLMConfig(
        providers={
            "mock_prov": LLMProviderConfig(
                dialect="openai_chat",
                base_url="https://mock.local/v1",
                auth=LLMAuthConfig(kind="env_api_key", env_var=env_var),
            )
        },
        profiles={
            "mock_prof": LLMProfileConfig(
                provider="mock_prov", model="mock-gpt", allow_zero_pricing=True
            )
        },
        roles={"actor_default": "mock_prof"},
    )

    call_count = 0

    def _mock_handler(_req: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                200,
                json={
                    "id": "fac-llm-1",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": f"Publishing status memo ({body_canary}).",
                                "tool_calls": [
                                    {
                                        "id": "tc-1",
                                        "type": "function",
                                        "function": {
                                            "name": "publish_document",
                                            "arguments": json.dumps(
                                                {
                                                    "entity_id": "doc:facade_llm_memo",
                                                    "title": "Facade LLM Status Memo",
                                                    "body": "Status confirmed via facade runner.",
                                                    "visibility": "internal",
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
        return httpx.Response(
            200,
            json={
                "id": f"fac-llm-{call_count}",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"WAIT:no_actionable_work ({body_canary})",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 80, "completion_tokens": 12},
            },
        )

    try:
        with cf() as conn:
            boot = create_company(conn, spec=spec_path)
            cid = boot.company_id

        log_dir = tmp_path / "sim_logs"
        with caplog.at_level(logging.DEBUG, logger="pgcompany"):
            sim = run_company_simulation(
                cf,
                company_id=cid,
                until=sample_spec.start_time + timedelta(hours=6),
                max_ticks=8,
                llm_config=llm_cfg,
                llm_role="actor_default",
                confirm_live=True,
                max_usd=5.0,
                max_tokens=500_000,
                log_dir=log_dir,
                freeze_snapshot=True,
                llm_transport=httpx.MockTransport(_mock_handler),
                llm_environ={env_var: secret_key},
            )

        assert sim.llm_enabled is True
        assert call_count >= 1
        assert sim.log_segments_uploaded >= 1 and sim.log_segments_failed == 0
        assert sim.frozen_snapshot is not None

        # Verify zero-body diagnostic log invariant & authorized audit_body segment archival
        assert_zero_body_diagnostic_logs(
            [r.getMessage() for r in caplog.records],
            forbidden_markers=(secret_key, body_canary),
        )
        reader = LogSegmentReader(LocalLogObjectStore(log_dir / "objects"))
        usage_recs = list(reader.iter_records(company_id=cid, stream_kinds=("llm_usage",)))
        assert len(usage_recs) == call_count

        # Verify LLM tool commit persisted in PG and zero idle-in-transaction sessions remain
        with cf() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT count(*) FROM entity_versions
                 WHERE company_id = %s AND entity_id = 'doc:facade_llm_memo'
                """,
                (cid,),
            )
            memo_row = cur.fetchone()
            assert memo_row is not None and int(memo_row[0]) == 1
            cur.execute("SELECT count(*) FROM pg_stat_activity WHERE state = 'idle in transaction'")
            idle_row = cur.fetchone()
            assert idle_row is not None and int(idle_row[0]) == 0
    finally:
        if cid is not None:
            company_purger(cid)


def test_facade_acceptance_7_cli_subprocess_light_and_simulate_json_zero_residuals_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[UUID], None],
) -> None:
    """Acceptance #7: real subprocess pgcompany-create --mode light & simulate --json."""
    created: list[UUID] = []
    try:
        # 1. --mode light --json
        res_light = subprocess.run(
            [
                sys.executable,
                "-m",
                "pgcompany._cli_create",
                "--mode",
                "light",
                "--dsn",
                db_cfg.pooled_dsn,
                "--domain-pack",
                "knowledge_collab",
                "--seed",
                "cli-light-smoke",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_light.returncode == 0, f"stderr={res_light.stderr}"
        light_json = json.loads(res_light.stdout)
        assert light_json["mode"] == "light"
        assert light_json["split_tag"] == "eval_holdout"
        light_cid = UUID(light_json["company_id"])
        created.append(light_cid)

        # 2. --mode simulate --days 2 --freeze-snapshot --snapshot-kind daily --mark-finished --json
        res_sim = subprocess.run(
            [
                sys.executable,
                "-m",
                "pgcompany._cli_create",
                "--mode",
                "simulate",
                "--dsn",
                db_cfg.pooled_dsn,
                "--domain-pack",
                "software_eng",
                "--actors",
                "2",
                "--days",
                "2",
                "--seed",
                "cli-sim-smoke",
                "--freeze-snapshot",
                "--snapshot-kind",
                "daily",
                "--snapshot-label",
                "stage0-track-b",
                "--mark-finished",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_sim.returncode == 0, f"stderr={res_sim.stderr}"
        sim_json = json.loads(res_sim.stdout)
        assert sim_json["mode"] == "simulate"
        assert sim_json["split_tag"] == "eval_holdout"
        assert sim_json["lifecycle_state"] == "finished"
        assert sim_json["snapshot_id"] is not None
        assert sim_json["snapshot_kind"] == "daily"
        assert sim_json["snapshot_label"] == "stage0-track-b"
        assert sim_json["total_events_processed"] >= 3
        sim_cid = UUID(sim_json["company_id"])
        created.append(sim_cid)

        # Verify persisted lifecycle_state='finished' and 2-actor RLVR ACL extraction works!
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT lifecycle_state FROM companies WHERE company_id = %s", (sim_cid,)
                )
                lrow = cur.fetchone()
                assert lrow is not None and lrow[0] == "finished"
            batch2 = extract_rl_tasks_from_company(conn, company_id=sim_cid, max_tasks=4)
            assert batch2.tasks and batch2.source_lifecycle_state == "finished"
    finally:
        for cid in created:
            company_purger(cid)

    with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM companies")
        rem_row = cur.fetchone()
        assert rem_row is not None and int(rem_row[0]) == 0
