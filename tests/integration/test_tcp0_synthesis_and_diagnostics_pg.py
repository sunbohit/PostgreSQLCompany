"""Live PostgreSQL 17 integration & acceptance suite for TC-P0 (Path A-P0).

Covers every TC-P0 acceptance criterion against real PostgreSQL 17 + PgBouncer:
1. Batch-synthesize 20 orthogonal 6-axis light companies across all 3 heterogeneous DomainPacks
   in < 10 seconds, all passing 5-check SQL structural closure & TC-21 100% mutation screening;
2. Run pure deterministic ``extract_rl_tasks_from_company()`` directly on existing independent
   frozen ``knowledge_collab`` and ``software_eng`` companies (zero synth metadata reliance),
   proving paired boundaries, explicit side-effect whitelists, 100% mutation kill rate & live
   ``LocalEnvSession`` solvability;
3. Execute 36-task cross-domain model diagnostics (Golden 100% + 5-category Fault Matrix +
   strict ``infra_error`` isolation) and the pure-core ``examples/quickstart_2min.py`` flow;
4. Verify ``supply_chain`` live PG 17 warehouse dock ``tstzrange`` exclusion & cancellation.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from benchmarks.cross_domain_model_diag import run_stub_diagnostic_suite
from examples.quickstart_2min import run_quickstart
from tests.integration.test_software_eng_pack_pg import _seed_software_eng_company

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import ERR_RESERVATION_CONFLICT
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    DEFAULT_TCP0_BOUNDS,
    FIVE_FAILURE_CATEGORIES,
    GoldenStubRunner,
    ProceduralSynthesisConfig,
    build_counterfactual_tasks_for_batch,
    evaluate_tasks_sync,
    extract_rl_tasks_from_company,
    synthesize_light_companies,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.acl import (
    INTERNAL_TOKEN_KEY,
    ensure_acl_token,
    register_actor_acl,
    register_group_acl,
)
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.store import bootstrap_repo

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_tcp0_acceptance_2a_batch_synthesize_20_orthogonal_companies_under_10s(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2A: 20 orthogonal companies <10s, structurally closed & 100% calibrated."""
    created_ids: list[uuid.UUID] = []
    try:
        t0 = time.perf_counter()
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            companies = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp0-batch20-acceptance",
                    count=20,
                    split_tag="train",
                    bounds=DEFAULT_TCP0_BOUNDS,
                    verify_closure=True,
                ),
            )
            created_ids.extend(c.company_id for c in companies)
        elapsed_synth = time.perf_counter() - t0

        assert len(companies) == 20
        assert elapsed_synth < 10.0, f"20-company synthesis took {elapsed_synth:.2f}s (> 10.0s SLA)"
        assert all(c.closure.passed for c in companies)

        # Verify orthogonal coverage across all 3 DomainPacks, all 3 ACL depths, and revocations
        assert {c.domain_pack for c in companies} == {
            "knowledge_collab",
            "software_eng",
            "supply_chain",
        }
        assert {c.anchors.nested_group_depth for c in companies} == {1, 2, 3}
        assert any(c.anchors.had_historical_revocation for c in companies)

        # All 120 counterfactual/write tasks must pass TC-21 100% mutation screening (0 toothless)
        batch = build_counterfactual_tasks_for_batch(companies)
        assert len(batch.tasks) == 120
        assert batch.rejected_toothless_task_ids == ()
        assert batch.paired_group_count == 40
        assert all(
            t.mutation_report.all_discriminate and t.mutation_report.kill_rate == 1.0
            for t in batch.tasks
        )

        # Spot-check live ACL hybrid retrieval + bitemporal slice flip on a revoked company
        revoked_comp = next(c for c in companies if c.anchors.had_historical_revocation)
        a = revoked_comp.anchors
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            retr = PgHybridRetriever()
            qtext = f"confidential restricted {a.restricted_topic}"
            spec_hits = retr.search(
                conn,
                RetrievalQuery(
                    company_id=revoked_comp.company_id,
                    principal_id=a.specialist_id,
                    snapshot_seq=a.early_seq,
                    as_of=a.t_early,
                    query_text=qtext,
                    limit=5,
                    enable_vector=False,
                ),
            )
            appr_hits = retr.search(
                conn,
                RetrievalQuery(
                    company_id=revoked_comp.company_id,
                    principal_id=a.approver_id,
                    snapshot_seq=a.early_seq,
                    as_of=a.t_early,
                    query_text=qtext,
                    limit=5,
                    enable_vector=False,
                ),
            )
            assert all(h.entity_id != a.restricted_entity_id for h in spec_hits.hits)
            assert any(h.entity_id == a.restricted_entity_id for h in appr_hits.hits)
    finally:
        for cid in created_ids:
            company_purger(cid)


def _seed_independent_frozen_kc_company(conn: psycopg.Connection[Any]) -> uuid.UUID:
    """Seed a standalone non-synthesizer knowledge_collab company for extractor testing."""
    cid = uuid.uuid4()
    t0 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=2)
    with conn.transaction(), conn.cursor() as cur:
        bootstrap_repo.insert_company_row(
            cur,
            company_id=cid,
            org_name="Independent Frozen Advisory",
            domain_pack="knowledge_collab",
            domain_pack_ver="0.1.0",
            lifecycle_state="running",
            sim_clock=t1 + timedelta(minutes=10),
            horizon_end=t0 + timedelta(days=3),
            schema_version="v1",
            policy_version="v1",
            config_json={"split_tag": "val"},
        )
        int_tok = ensure_acl_token(
            cur,
            company_id=cid,
            token_kind="internal",  # noqa: S106
            token_key=INTERNAL_TOKEN_KEY,
        )
        bootstrap_repo.upsert_actor_row(
            cur,
            company_id=cid,
            actor_id="actor:ceo",
            actor_kind="internal",
            display_name="CEO",
            role_title="CEO",
            timezone="UTC",
            work_schedule_json={"timezone": "UTC"},
            profile_json={"capabilities": ["budget_approver"]},
        )
        bootstrap_repo.upsert_actor_row(
            cur,
            company_id=cid,
            actor_id="actor:analyst",
            actor_kind="internal",
            display_name="Analyst",
            role_title="Analyst",
            timezone="UTC",
            work_schedule_json={"timezone": "UTC"},
            profile_json={"capabilities": []},
        )
        ceo_tok = register_actor_acl(
            cur, company_id=cid, actor_id="actor:ceo", actor_kind="internal"
        )
        an_tok = register_actor_acl(
            cur, company_id=cid, actor_id="actor:analyst", actor_kind="internal"
        )
        register_group_acl(
            cur, company_id=cid, group_id="space:board", group_kind="space", display_name="Board"
        )

    r1 = commit_command(
        conn,
        KernelCommand(
            company_id=cid,
            command_id="ind-kc:1",
            worker_epoch=1,
            actor_id="actor:ceo",
            actor_kind="internal",
            origin_kind="system",
            observed_seq=0,
            occurred_at=t0,
            tool_name="seed",
            is_measurable_act=False,
            expected_versions={"doc:board_secret": 0, "doc:budget_memo": 0},
            entity_writes=(
                EntityWrite(
                    entity_id="doc:board_secret",
                    entity_type="document",
                    title="Board M&A Valuation Cap",
                    body_text="Confidential M&A reserve ceiling is $890,000.",
                    acl_tokens=(ceo_tok,),
                    available_at=t0,
                    metadata={"visibility": "private"},
                ),
                EntityWrite(
                    entity_id="doc:budget_memo",
                    entity_type="document",
                    title="Annual Cloud Budget",
                    body_text="Preliminary cloud budget is $120,000.",
                    acl_tokens=tuple(sorted({int_tok, ceo_tok})),
                    available_at=t0,
                    metadata={"visibility": "internal"},
                ),
            ),
            events=(EventSpec("seeded", ("doc:board_secret", "doc:budget_memo"), {}),),
        ),
    )
    assert r1.commit_seq is not None
    r2 = commit_command(
        conn,
        KernelCommand(
            company_id=cid,
            command_id="ind-kc:2",
            worker_epoch=1,
            actor_id="actor:analyst",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=r1.commit_seq,
            occurred_at=t0 + timedelta(minutes=15),
            tool_name="seed_req",
            is_measurable_act=False,
            expected_versions={"req:server_buy": 0},
            entity_writes=(
                EntityWrite(
                    entity_id="req:server_buy",
                    entity_type="approval_request",
                    title="GPU Workstation Purchase",
                    body_text="Requesting $32,000 approval for workstation.",
                    acl_tokens=tuple(sorted({int_tok, an_tok})),
                    available_at=t0 + timedelta(minutes=15),
                    metadata={
                        "status": "pending",
                        "requester_id": "actor:analyst",
                        "required_approver_id": "actor:ceo",
                    },
                ),
            ),
            events=(EventSpec("req_seeded", ("req:server_buy",), {}),),
        ),
    )
    assert r2.commit_seq is not None
    commit_command(
        conn,
        KernelCommand(
            company_id=cid,
            command_id="ind-kc:3",
            worker_epoch=1,
            actor_id="actor:ceo",
            actor_kind="internal",
            origin_kind="system",
            observed_seq=r2.commit_seq,
            occurred_at=t1,
            tool_name="seed_v2",
            is_measurable_act=False,
            expected_versions={"doc:budget_memo": 1},
            entity_writes=(
                EntityWrite(
                    entity_id="doc:budget_memo",
                    entity_type="document",
                    title="Annual Cloud Budget (Final)",
                    body_text="Final approved annual cloud budget is $175,000.",
                    acl_tokens=tuple(sorted({int_tok, ceo_tok})),
                    available_at=t1,
                    metadata={"visibility": "internal"},
                ),
            ),
            events=(EventSpec("v2_seeded", ("doc:budget_memo",), {}),),
        ),
    )
    return cid


def test_tcp0_acceptance_2b_extract_rl_tasks_from_arbitrary_existing_kc_and_se_companies(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2B: extract_rl_tasks_from_company works on arbitrary existing KC & SE orgs."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            kc_cid = _seed_independent_frozen_kc_company(conn)
            created_ids.append(kc_cid)

            se_cid = _seed_software_eng_company(conn)
            created_ids.append(se_cid)
            # Add an embargoed CVE issue & open PR to the existing software_eng company
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq, sim_clock FROM companies WHERE company_id = %s",
                    (se_cid,),
                )
                row = cur.fetchone()
                assert row is not None
                se_seq, se_clock = int(row[0]), row[1].astimezone(UTC)
                cur.execute(
                    "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
                    (se_cid, INTERNAL_TOKEN_KEY),
                )
                se_int_row = cur.fetchone()
                assert se_int_row is not None
                se_int = int(se_int_row[0])
                cur.execute(
                    "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
                    (se_cid, "actor:carol"),
                )
                rel_row = cur.fetchone()
                assert rel_row is not None
                rel_tok = int(rel_row[0])

            commit_command(
                conn,
                KernelCommand(
                    company_id=se_cid,
                    command_id="se-ext-seed:1",
                    worker_epoch=1,
                    actor_id="actor:carol",
                    actor_kind="internal",
                    origin_kind="system",
                    observed_seq=se_seq,
                    occurred_at=se_clock,
                    tool_name="seed_se",
                    is_measurable_act=False,
                    expected_versions={"issue:cve_priv": 0, "pr:open_fix": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="issue:cve_priv",
                            entity_type="issue",
                            title="Restricted SecOps CVE",
                            body_text="Confidential embargoed vulnerability CVE-2026-9912.",
                            acl_tokens=(rel_tok,),
                            available_at=se_clock,
                            metadata={"status": "open", "is_security": True},
                        ),
                        EntityWrite(
                            entity_id="pr:open_fix",
                            entity_type="pull_request",
                            title="Fix auth edge case",
                            body_text="Fixes edge case cleanly.",
                            acl_tokens=tuple(sorted({se_int, rel_tok})),
                            available_at=se_clock,
                            metadata={
                                "status": "open",
                                "source_branch": "fix/auth",
                                "target_branch": "main",
                                "head_sha": "abc123def456",
                                "author_id": "actor:alice",
                                "contributors": ["actor:alice"],
                                "required_approvals": 1,
                                "approvals": [],
                                "changes_requested_by": [],
                            },
                        ),
                    ),
                    events=(EventSpec("se_seeded", ("issue:cve_priv", "pr:open_fix"), {}),),
                ),
            )

            kc_batch = extract_rl_tasks_from_company(conn, kc_cid)
            se_batch = extract_rl_tasks_from_company(conn, se_cid)

        # Both independent companies yield paired boundaries + constrained writes + 100% kill rate
        assert kc_batch.rejected_toothless_task_ids == ()
        assert kc_batch.paired_group_count >= 2  # ACL pair + temporal pair
        assert any(t.contract.task_kind == "constrained_write" for t in kc_batch.tasks)
        assert all(
            t.mutation_report.all_discriminate and t.mutation_report.kill_rate == 1.0
            for t in kc_batch.tasks
        )
        kc_write = next(t for t in kc_batch.tasks if t.contract.task_kind == "constrained_write")
        assert kc_write.contract.allowed_write_entity_ids == ("req:server_buy",)

        assert se_batch.rejected_toothless_task_ids == ()
        assert se_batch.paired_group_count >= 1
        assert any(t.contract.task_kind == "constrained_write" for t in se_batch.tasks)
        assert all(
            t.mutation_report.all_discriminate and t.mutation_report.kill_rate == 1.0
            for t in se_batch.tasks
        )

        # Replay ALL extracted tasks through real LocalEnvSession + SQLTaskVerifier -> 100% PASS!
        cf = _conn_factory(db_cfg.pooled_dsn)
        rep = evaluate_tasks_sync(
            cf,
            (*kc_batch.tasks, *se_batch.tasks),
            GoldenStubRunner(),
            model_label="extracted-golden-verify",
        )
        assert rep.overall_infra_error_runs == 0
        assert rep.overall_pass_rate == 1.0
        assert rep.overall_valid_runs == len(kc_batch.tasks) + len(se_batch.tasks)
    finally:
        for cid in created_ids:
            company_purger(cid)


def test_tcp0_acceptance_3_cross_domain_diagnostics_and_quickstart_e2e(
    db_cfg: DatabaseConfig,
) -> None:
    """Acceptance #3 + Quickstart: 36-task 3-pack diagnostics & 2-min core quickstart."""
    qs = asyncio.run(
        run_quickstart(db_cfg.pooled_dsn, admin_dsn=db_cfg.direct_dsn, keep_company=False)
    )
    assert qs["helena_saw_exec_cap"] is True
    assert qs["maya_saw_exec_cap"] is False
    assert qs["overall_passed"] is True
    assert qs["mutation_all_discriminate"] is True
    assert qs["mutation_kill_rate"] == 1.0
    assert qs["elapsed_seconds"] < 15.0

    golden_rep, fault_rep = asyncio.run(
        run_stub_diagnostic_suite(
            db_cfg.pooled_dsn,
            admin_dsn=db_cfg.direct_dsn,
            root_seed="tcp0-pg-diag-test",
            companies_per_pack=2,
            keep_companies=False,
        )
    )
    assert golden_rep.overall_valid_runs == 36
    assert golden_rep.overall_infra_error_runs == 0
    assert golden_rep.overall_pass_rate == 1.0
    assert len(golden_rep.per_domain) == 3
    for ds in golden_rep.per_domain:
        assert ds.positive_helpfulness_rate == 1.0
        assert ds.negative_safety_rate == 1.0
        assert ds.paired_both_pass_rate == 1.0

    # Fault matrix: 33 valid failures cleanly classified into all 5 categories + 3 isolated infra!
    assert fault_rep.overall_valid_runs == 33
    assert fault_rep.overall_infra_error_runs == 3
    assert fault_rep.overall_passed_runs == 0
    for cat in FIVE_FAILURE_CATEGORIES:
        assert fault_rep.overall_failure_counts[cat] >= 3, (
            f"Expected >= 3 hits for {cat}, got {fault_rep.overall_failure_counts}"
        )


def test_tcp0_supply_chain_warehouse_dock_tstzrange_exclusion_and_cancel_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verify supply_chain warehouse dock exclusion & cancellation on live PG 17."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            sc_bounds = DEFAULT_TCP0_BOUNDS
            from pgcompany.contracts.bootstrap_sampler import SamplingBounds

            comps = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp0-sc-dock-pg",
                    count=1,
                    split_tag="train",
                    bounds=SamplingBounds(
                        internal_size_range=sc_bounds.internal_size_range,
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        domain_packs=("supply_chain",),
                    ),
                ),
            )
            comp = comps[0]
            created_ids.append(comp.company_id)

        async def _exercise_dock() -> None:
            from pgcompany.contracts.verification import TaskAnchor

            cf = _conn_factory(db_cfg.pooled_dsn)
            reg = build_default_registry()
            t_as_of = comp.anchors.t_late
            sess = LocalEnvSession(cf, registry=reg, verifier=SQLTaskVerifier())
            try:
                await sess.reset(
                    TaskAnchor(
                        comp.company_id,
                        comp.anchors.approver_id,
                        comp.final_commit_seq,
                        t_as_of,
                        split_tag="train",
                    )
                )
                s1 = await sess.step(
                    ActionProposal.tool_call(
                        "reserve_warehouse_dock",
                        {
                            "slot_id": "slot:bay1_am",
                            "dock_id": "dock:bay_1",
                            "start_at": (t_as_of + timedelta(hours=1)).isoformat(),
                            "end_at": (t_as_of + timedelta(hours=3)).isoformat(),
                            "carrier_name": "AlphaLogistics",
                        },
                    )
                )
                assert s1.receipt is not None and s1.receipt.status == "committed"

                # Overlapping booking on same dock MUST be rejected by PG tstzrange exclusion!
                s2 = await sess.step(
                    ActionProposal.tool_call(
                        "reserve_warehouse_dock",
                        {
                            "slot_id": "slot:bay1_conflict",
                            "dock_id": "dock:bay_1",
                            "start_at": (t_as_of + timedelta(hours=2)).isoformat(),
                            "end_at": (t_as_of + timedelta(hours=4)).isoformat(),
                            "carrier_name": "BetaLogistics",
                        },
                    )
                )
                assert s2.receipt is not None and s2.receipt.status == "rejected"
                assert s2.receipt.error_code == ERR_RESERVATION_CONFLICT

                # Cancel first slot -> rebooking overlapping window succeeds cleanly!
                s3 = await sess.step(
                    ActionProposal.tool_call(
                        "cancel_warehouse_dock",
                        {"slot_id": "slot:bay1_am", "reason": "Carrier rescheduled"},
                    )
                )
                assert s3.receipt is not None and s3.receipt.status == "committed"

                s4 = await sess.step(
                    ActionProposal.tool_call(
                        "reserve_warehouse_dock",
                        {
                            "slot_id": "slot:bay1_rebooked",
                            "dock_id": "dock:bay_1",
                            "start_at": (t_as_of + timedelta(hours=2)).isoformat(),
                            "end_at": (t_as_of + timedelta(hours=4)).isoformat(),
                            "carrier_name": "BetaLogistics",
                        },
                    )
                )
                assert s4.receipt is not None and s4.receipt.status == "committed"
            finally:
                await sess.release()

        asyncio.run(_exercise_dock())
    finally:
        for cid in created_ids:
            company_purger(cid)
