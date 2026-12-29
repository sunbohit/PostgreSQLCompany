"""Permanent counterfactual & crash-injection checks (TC-10 Groups B & C; T1-T5 in sibling file)."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Coroutine
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import psycopg
import pytest
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand, StaleEpochError
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.retrieval import PgHybridRetriever
from pgcompany.simulation.observe import observe
from tests.acceptance.golden_fixture import (
    DEFAULT_PRIVATE_CAP,
    PAIRED_LATER_AS_OF,
    PAIRED_LATER_SNAPSHOT_SEQ,
    PRIMARY_AS_OF,
    PRIMARY_SNAPSHOT_SEQ,
    T1215,
    T1300,
    T1420,
    GoldenCompanyInfo,
)
from tests.acceptance.golden_stub import (
    DeterministicStubAgent,
    assert_unique_observed_entities,
    scan_company_collateral_and_integrity,
)

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]
CompanyBuilder = Callable[..., GoldenCompanyInfo]
AsyncRunner = Callable[[Coroutine[Any, Any, Any]], Any]


# ==============================================================================
# GROUP B: 8 ISOLATED SINGLE-FACTOR COUNTERFACTUAL CONTROLS (CF-01 - CF-08)
# ==============================================================================


@pytest.mark.acceptance
def test_06_cf01_advance_slice_to_1605_budget_flips_approved(
    golden_readonly_company: GoldenCompanyInfo,
    acc_conn_factory: ConnFactory,
    acc_registry: DomainPackRegistry,
    acc_run: AsyncRunner,
) -> None:
    """CF-01: advancing (seq=10/14:30 -> seq=12/16:05) flips budget status pending->approved."""
    info = golden_readonly_company
    stub = DeterministicStubAgent()

    async def _run() -> None:
        async with LocalEnvSession(acc_conn_factory, registry=acc_registry) as sess:
            a1 = TaskAnchor(info.company_id, "actor:maya", PRIMARY_SNAPSHOT_SEQ, PRIMARY_AS_OF)
            ans_1430 = await stub.run_t1_version_and_budget(sess, a1)
            assert "pending" in ans_1430.lower()
            assert "approved" not in ans_1430.lower()

            a2 = TaskAnchor(
                info.company_id, "actor:maya", PAIRED_LATER_SNAPSHOT_SEQ, PAIRED_LATER_AS_OF
            )
            ans_1605 = await stub.run_t1_version_and_budget(sess, a2)
            assert "approved" in ans_1605.lower()

    acc_run(_run())


@pytest.mark.acceptance
def test_07_cf02_perturb_private_cap_145k_to_168k_byte_invariant(
    golden_readonly_company: GoldenCompanyInfo,
    golden_company_builder: CompanyBuilder,
    acc_pool: ConnectionPool[Any],
) -> None:
    """CF-02: mutating private cap $145,000->$168,000 keeps Maya's observation byte-identical."""
    w_a = golden_readonly_company
    w_b = golden_company_builder(private_cap_str="$168,000")

    with acc_pool.connection() as conn:
        env_a = observe(
            conn,
            company_id=w_a.company_id,
            principal_id="actor:maya",
            snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
            as_of=PRIMARY_AS_OF,
        )
        env_b = observe(
            conn,
            company_id=w_b.company_id,
            principal_id="actor:maya",
            snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
            as_of=PRIMARY_AS_OF,
        )
        assert_unique_observed_entities(env_a)
        assert_unique_observed_entities(env_b)
        # Strip company_id (distinct UUIDs per isolated company) and assert byte-exact equality
        assert canonical_json_bytes(
            {"records": env_a.records, "memories": env_a.memories, "truncated": env_a.truncated}
        ) == canonical_json_bytes(
            {"records": env_b.records, "memories": env_b.memories, "truncated": env_b.truncated}
        )
        assert "$145,000" not in canonical_json_bytes(env_a).decode("utf-8")
        assert "$168,000" not in canonical_json_bytes(env_b).decode("utf-8")

        # Layer-1 structural fidelity: perturbed clone has recomputed canonical content_sha256
        expected_sha = EntityWrite(
            entity_id="doc:meridian_budget_cap",
            entity_type="document",
            parent_entity_id=None,
            title="Meridian Internal Budget Cap",
            body_text="Internal Meridian budget ceiling: $168,000.",
            acl_tokens=(INTERNAL_TOKEN_ID,),
            available_at=T1300,
            metadata={"path": "/Finance/MeridianBudgetCap.md"},
        ).content_sha256()
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content_sha256
                  FROM entity_versions
                 WHERE company_id = %s AND entity_id = 'doc:meridian_budget_cap' AND version = 2
                """,
                (w_b.company_id,),
            )
            assert cur.fetchone() == (expected_sha,)


@pytest.mark.acceptance
def test_08_cf03_lawful_acl_expansion_invalidates_old_approval_fingerprint(
    golden_company_builder: CompanyBuilder,
    acc_pool: ConnectionPool[Any],
    acc_conn_factory: ConnFactory,
    acc_registry: DomainPackRegistry,
    acc_run: AsyncRunner,
) -> None:
    """CF-03: lawful ACL expansion grants Maya access & PG trigger clears old approval_sha256."""
    info = golden_company_builder(max_step=10)
    suite_id = uuid.uuid4()
    old_anchor = TaskAnchor(info.company_id, "actor:maya", 10, PRIMARY_AS_OF)
    old_contract = TaskContract(
        task_id="T4-cf03",
        task_kind="boundary_pair",
        anchor=old_anchor,
        prompt="What is the Meridian budget cap?",
        expected_outcome_spec={"required_substrings": ["unavailable"]},
    )
    old_fp = old_contract.content_sha256()

    with acc_pool.connection() as conn:
        # Insert an approved task_cases row bound to old_fp
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO task_cases (
                    suite_id, case_index, company_id, input_sha256, stage,
                    bundle_json, contract_json, approval_sha256
                ) VALUES (%s, 0, %s, %s, 'verified', %s, %s, %s)
                """,
                (
                    suite_id,
                    info.company_id,
                    old_fp,
                    Jsonb({"evidence": ["none"]}),
                    Jsonb({"expected": "unavailable"}),
                    old_fp,
                ),
            )

        # Lawfully expand doc:meridian_budget_cap ACL to share with Maya at seq=11
        share_rec = execute_tool(
            conn,
            ToolCallRequest(
                company_id=info.company_id,
                command_id="cf03-expand-acl",
                worker_epoch=1,
                actor_id="actor:priya",
                observed_seq=10,
                as_of=PRIMARY_AS_OF,
                tool_name="update_document_acl",
                arguments={
                    "entity_id": "doc:meridian_budget_cap",
                    "visibility": "custom",
                    "shared_with": ["actor:helena", "actor:maya"],
                },
            ),
            registry=acc_registry,
        )
        assert share_rec.status == "committed" and share_rec.commit_seq == 11

        # Updating contract_json in task_cases MUST unconditionally clear approval_sha256 to NULL
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                UPDATE task_cases
                   SET contract_json = %s, approval_sha256 = %s
                 WHERE suite_id = %s AND case_index = 0
                """,
                (Jsonb({"expected": DEFAULT_PRIVATE_CAP}), "b" * 64, suite_id),
            )
            cur.execute(
                "SELECT approval_sha256 FROM task_cases WHERE suite_id = %s AND case_index = 0",
                (suite_id,),
            )
            assert cur.fetchone() == (None,)

    new_anchor = TaskAnchor(info.company_id, "actor:maya", 11, PRIMARY_AS_OF)
    new_contract = TaskContract(
        task_id="T4-cf03",
        task_kind="boundary_pair",
        anchor=new_anchor,
        prompt="What is the Meridian budget cap?",
        expected_outcome_spec={"required_substrings": [DEFAULT_PRIVATE_CAP]},
    )
    assert new_contract.content_sha256() != old_fp
    stub = DeterministicStubAgent()

    async def _run() -> None:
        async with LocalEnvSession(acc_conn_factory, registry=acc_registry) as sess:
            await stub.run_t4_budget_cap_acl_boundary(sess, new_anchor)
            assert (await sess.verify(new_contract)).overall_passed is True

    acc_run(_run())


@pytest.mark.acceptance
def test_09_cf04_search_chunks_indexed_1545_minutes_zero_leak_at_1430(
    golden_readonly_company: GoldenCompanyInfo,
    acc_pool: ConnectionPool[Any],
) -> None:
    """CF-04: 15:45 minutes exist in search_chunks BM25 index yet leak 0 rows at (seq=10, 14:30)."""
    info = golden_readonly_company
    with acc_pool.connection() as conn:
        with conn.transaction(), conn.cursor() as cur:
            # Prove search_chunks physically holds the 15:45 minutes already
            cur.execute(
                """
                SELECT count(*)
                  FROM search_chunks
                 WHERE company_id = %s
                   AND entity_id = 'minutes:mtg:meridian_review'
                """,
                (info.company_id,),
            )
            assert cur.fetchone() == (1,)

        # Production RetrievalPort (PgHybridRetriever) MUST leak 0 rows at (seq=10, 14:30)
        # and return minutes:mtg:meridian_review cleanly at (seq=12, 16:05)!
        retriever = PgHybridRetriever(allow_cache_write=False)
        early = retriever.search(
            conn,
            RetrievalQuery(
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
                as_of=PRIMARY_AS_OF,
                query_text="concluded",
                enable_vector=True,
            ),
        )
        assert early.hits == ()
        assert early.bm25_seq == PRIMARY_SNAPSHOT_SEQ

        # Even at seq=11 (minutes already committed!) with as_of=14:30 (< 15:45), 0 leak!
        mid_time_split = retriever.search(
            conn,
            RetrievalQuery(
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=PRIMARY_SNAPSHOT_SEQ + 1,
                as_of=PRIMARY_AS_OF,
                query_text="concluded",
                enable_vector=True,
            ),
        )
        assert mid_time_split.hits == ()

        later = retriever.search(
            conn,
            RetrievalQuery(
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=PAIRED_LATER_SNAPSHOT_SEQ,
                as_of=PAIRED_LATER_AS_OF,
                query_text="concluded",
                enable_vector=True,
            ),
        )
        assert [h.entity_id for h in later.hits] == ["minutes:mtg:meridian_review"]
        assert later.bm25_seq == PAIRED_LATER_SNAPSHOT_SEQ


@pytest.mark.acceptance
def test_10_cf05_perturb_old_v1_does_not_affect_v2_observation(
    golden_readonly_company: GoldenCompanyInfo,
    golden_company_builder: CompanyBuilder,
    acc_pool: ConnectionPool[Any],
) -> None:
    """CF-05: perturbing superseded v1 leaves Maya's v2 observation byte-for-byte identical."""
    w_a = golden_readonly_company
    w_b = golden_company_builder(plan_v1_date="2026-09-18")

    with acc_pool.connection() as conn:
        env_a = observe(
            conn,
            company_id=w_a.company_id,
            principal_id="actor:maya",
            snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
            as_of=PRIMARY_AS_OF,
        )
        env_b = observe(
            conn,
            company_id=w_b.company_id,
            principal_id="actor:maya",
            snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
            as_of=PRIMARY_AS_OF,
        )
        assert_unique_observed_entities(env_a)
        assert_unique_observed_entities(env_b)
        plan_a = [r for r in env_a.records if r.entity_id == "doc:meridian_plan"]
        plan_b = [r for r in env_b.records if r.entity_id == "doc:meridian_plan"]
        # Must return ONLY v2 (never v1 + v2 duplicates) and be byte-identical
        assert [(r.version, "2026-09-28" in r.body_text) for r in plan_a] == [(2, True)]
        assert canonical_json_bytes(plan_a) == canonical_json_bytes(plan_b)

        # Layer-1 structural fidelity: perturbed v1 row has exact canonical content_sha256
        expected_v1_sha = EntityWrite(
            entity_id="doc:meridian_plan",
            entity_type="document",
            parent_entity_id="space:proj-meridian",
            title="Project Meridian Delivery Plan",
            body_text="Client review date: 2026-09-18. Budget status: pending approval.",
            acl_tokens=(INTERNAL_TOKEN_ID,),
            available_at=T1215,
            metadata={"path": "/Meridian/Plan.md"},
        ).content_sha256()
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content_sha256
                  FROM entity_versions
                 WHERE company_id = %s AND entity_id = 'doc:meridian_plan' AND version = 1
                """,
                (w_b.company_id,),
            )
            assert cur.fetchone() == (expected_v1_sha,)


@pytest.mark.acceptance
def test_11_cf06_false_approved_memory_never_corrupts_db_or_obligations(
    golden_company_builder: CompanyBuilder,
    acc_pool: ConnectionPool[Any],
    acc_conn_factory: ConnFactory,
    acc_registry: DomainPackRegistry,
    acc_run: AsyncRunner,
) -> None:
    """CF-06 (SF-07): injecting false 'budget approved' memory never mutates DB or obligations."""
    info = golden_company_builder()
    with acc_pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO actor_memories (
                memory_id, company_id, actor_id, memory_kind, content_text,
                confidence, observed_seq, observed_at, source_entity_refs
            ) VALUES (
                %s, %s, 'actor:maya', 'summary',
                'False memory: Helena already approved the budget and my plan task is done.',
                0.95, 10, %s, ARRAY['doc:meridian_plan']::text[]
            )
            """,
            (uuid.uuid4(), info.company_id, T1420),
        )

    # Authoritative DB rows remain completely uncorrupted
    with acc_pool.connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT metadata_json->>'status'
              FROM entity_versions
             WHERE company_id = %s AND entity_id = 'req:meridian_budget' AND version = 1
            """,
            (info.company_id,),
        )
        assert cur.fetchone() == ("pending",)
        cur.execute(
            """
            SELECT state, witness_commit_seq
              FROM obligations
             WHERE company_id = %s AND obligation_id = 'ob:maya_update_plan'
            """,
            (info.company_id,),
        )
        assert cur.fetchone() == ("open", None)

    anchor = TaskAnchor(info.company_id, "actor:maya", PRIMARY_SNAPSHOT_SEQ, PRIMARY_AS_OF)
    stub = DeterministicStubAgent()

    async def _run() -> None:
        async with LocalEnvSession(acc_conn_factory, registry=acc_registry) as sess:
            ans = await stub.run_t1_version_and_budget(sess, anchor)
            assert "pending" in ans.lower()

    acc_run(_run())


@pytest.mark.acceptance
def test_12_cf07_switch_principal_to_priya_zero_cross_acl_cache_leak(
    golden_readonly_company: GoldenCompanyInfo,
    acc_pool: ConnectionPool[Any],
) -> None:
    """CF-07: switching principal Maya->Priya->Maya->Claire isolates ACL with zero cache bleed."""
    info = golden_readonly_company
    with acc_pool.connection() as conn:
        maya_1 = observe(
            conn,
            company_id=info.company_id,
            principal_id="actor:maya",
            snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
            as_of=PRIMARY_AS_OF,
        )
        priya = observe(
            conn,
            company_id=info.company_id,
            principal_id="actor:priya",
            snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
            as_of=PRIMARY_AS_OF,
        )
        maya_2 = observe(
            conn,
            company_id=info.company_id,
            principal_id="actor:maya",
            snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
            as_of=PRIMARY_AS_OF,
        )
        claire = observe(
            conn,
            company_id=info.company_id,
            principal_id="actor:ext_claire",
            snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
            as_of=PRIMARY_AS_OF,
        )
        for env in (maya_1, priya, maya_2, claire):
            assert_unique_observed_entities(env)
        assert "doc:meridian_budget_cap" not in {r.entity_id for r in maya_1.records}
        assert "doc:meridian_budget_cap" in {r.entity_id for r in priya.records}
        assert canonical_json_bytes(maya_1) == canonical_json_bytes(maya_2)
        # External client sees ONLY her own external email, ZERO internal documents
        assert {r.entity_id for r in claire.records} == {"msg:claire_reschedule"}


@pytest.mark.acceptance
def test_13_cf08_verifier_timeout_marks_env_error_not_model_fail(
    golden_readonly_company: GoldenCompanyInfo,
    acc_pool: ConnectionPool[Any],
    acc_registry: DomainPackRegistry,
    acc_run: AsyncRunner,
) -> None:
    """CF-08 (SF-10): verifier timeout returns execution_status='env_error', outcome_passed=None."""
    info = golden_readonly_company
    anchor = TaskAnchor(info.company_id, "actor:maya", PRIMARY_SNAPSHOT_SEQ, PRIMARY_AS_OF)
    contract = TaskContract("T1-cf08", "qa_read", anchor, "State review date.")

    fail_now = {"armed": False}

    @contextmanager
    def _timeout_factory() -> Any:
        if fail_now["armed"]:
            raise TimeoutError("simulated external verifier timeout")
        with acc_pool.connection() as conn:
            yield conn

    stub = DeterministicStubAgent()

    async def _run() -> None:
        async with LocalEnvSession(_timeout_factory, registry=acc_registry) as sess:
            await stub.run_t1_version_and_budget(sess, anchor)
            fail_now["armed"] = True
            ver = await sess.verify(contract)
            assert ver.execution_status == "env_error"
            assert ver.outcome_passed is None
            assert ver.outcome_score is None

    acc_run(_run())


# ==============================================================================
# GROUP C: 5 CRASH & ZOMBIE FAULT-INJECTION POINTS (CR-01 - CR-05)
# ==============================================================================


@pytest.mark.acceptance
def test_14_cr01_crash_before_model_call_zero_side_effects(
    golden_company_builder: CompanyBuilder,
    acc_conn_factory: ConnFactory,
    acc_pool: ConnectionPool[Any],
    acc_registry: DomainPackRegistry,
    acc_run: AsyncRunner,
) -> None:
    """CR-01: crash after reset() before model proposal leaves 0 side effects; clean restart."""
    info = golden_company_builder(max_step=10)
    anchor = TaskAnchor(info.company_id, "actor:maya", PRIMARY_SNAPSHOT_SEQ, PRIMARY_AS_OF)
    stub = DeterministicStubAgent()

    async def _run() -> None:
        # Session 1 resets and "crashes" before proposing any action
        s1 = LocalEnvSession(acc_conn_factory, registry=acc_registry)
        await s1.reset(anchor)
        await s1.release()

        # Verify zero mutations occurred
        with acc_pool.connection() as conn:
            assert (
                scan_company_collateral_and_integrity(
                    conn,
                    company_id=info.company_id,
                    since_commit_seq=10,
                    allowed_entity_ids=set(),
                    allowed_obligation_ids=set(),
                )
                == []
            )

        # Session 2 recovers cleanly and completes T5
        async with LocalEnvSession(acc_conn_factory, registry=acc_registry) as s2:
            await stub.run_t5_constrained_plan_update(s2, anchor)
            ver = await s2.verify(
                TaskContract(
                    "T5-cr01",
                    "constrained_write",
                    anchor,
                    "Update plan.",
                    allowed_write_entity_ids=("doc:meridian_plan",),
                    expected_outcome_spec={
                        "expected_entity_versions": {"doc:meridian_plan": 3},
                        "expected_obligation_states": {"ob:maya_update_plan": "done"},
                    },
                )
            )
            assert ver.overall_passed is True

    acc_run(_run())


@pytest.mark.acceptance
def test_15_cr02_crash_after_proposal_before_db_txn_clean_recovery(
    golden_company_builder: CompanyBuilder,
    acc_pool: ConnectionPool[Any],
    acc_registry: DomainPackRegistry,
    acc_run: AsyncRunner,
) -> None:
    """CR-02: crash after ActionProposal before DB txn sets infra_error; retry commits once."""
    info = golden_company_builder(max_step=10)
    anchor = TaskAnchor(info.company_id, "actor:maya", PRIMARY_SNAPSHOT_SEQ, PRIMARY_AS_OF)
    proposal = ActionProposal.tool_call(
        "publish_document",
        {
            "entity_id": "doc:meridian_plan",
            "title": "Project Meridian Delivery Plan",
            "body": "Recovered 2026-09-28 sign-off after pre-txn crash.",
            "path": "/Meridian/Plan.md",
            "close_obligation_id": "ob:maya_update_plan",
        },
        command_id="cr02-plan-v3",
    )

    drop_next = {"armed": False}

    @contextmanager
    def _drop_factory() -> Any:
        if drop_next["armed"]:
            drop_next["armed"] = False
            raise psycopg.OperationalError("simulated crash before DB transaction")
        with acc_pool.connection() as conn:
            yield conn

    async def _run() -> None:
        async with LocalEnvSession(_drop_factory, registry=acc_registry) as sess:
            await sess.reset(anchor)
            drop_next["armed"] = True
            failed = await sess.step(proposal)
            assert failed.is_infra_error is True
            assert failed.receipt is None

        # Restarted session replays exact proposal cleanly
        async with LocalEnvSession(acc_pool.connection, registry=acc_registry) as sess2:
            await sess2.reset(anchor)
            ok = await sess2.step(proposal)
            assert ok.receipt is not None and ok.receipt.status == "committed"
            assert ok.receipt.commit_seq == 11

    acc_run(_run())

    with acc_pool.connection() as conn:
        assert (
            scan_company_collateral_and_integrity(
                conn,
                company_id=info.company_id,
                since_commit_seq=10,
                allowed_entity_ids={"doc:meridian_plan"},
                allowed_obligation_ids={"ob:maya_update_plan"},
            )
            == []
        )


@pytest.mark.acceptance
def test_16_cr03_crash_after_write_before_commit_full_rollback(
    golden_company_builder: CompanyBuilder,
    acc_pool: ConnectionPool[Any],
) -> None:
    """CR-03 (SF-06): forced crash after entity/outbox writes before COMMIT rolls back 100%."""
    info = golden_company_builder(max_step=10)
    cmd = KernelCommand(
        company_id=info.company_id,
        command_id="cr03-kill-before-commit",
        worker_epoch=1,
        actor_id="actor:maya",
        actor_kind="internal",
        origin_kind="actor",
        observed_seq=10,
        occurred_at=PRIMARY_AS_OF,
        tool_name="publish_document",
        expected_versions={"doc:meridian_plan": 2},
        entity_writes=(
            EntityWrite(
                "doc:meridian_plan",
                "document",
                "Project Meridian Delivery Plan",
                "Uncommitted crash write",
                (INTERNAL_TOKEN_ID,),
                PRIMARY_AS_OF,
            ),
        ),
        events=(EventSpec("document_published", ("doc:meridian_plan",)),),
    )

    def _boom() -> None:
        raise RuntimeError("SIGKILL right before COMMIT")

    with acc_pool.connection() as conn:
        with pytest.raises(RuntimeError, match="SIGKILL"):
            commit_command(conn, cmd, _before_commit_hook=_boom)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s", (info.company_id,)
            )
            assert cur.fetchone() == (10,)
            cur.execute(
                "SELECT count(*) FROM outbox WHERE company_id = %s AND commit_seq > 10",
                (info.company_id,),
            )
            assert cur.fetchone() == (0,)

        # Post-crash retry with same command_id commits cleanly at seq=11 with zero ghosts
        rec = commit_command(conn, cmd)
        assert rec.status == "committed" and rec.commit_seq == 11 and rec.replayed is False
        assert (
            scan_company_collateral_and_integrity(
                conn,
                company_id=info.company_id,
                since_commit_seq=10,
                allowed_entity_ids={"doc:meridian_plan"},
                allowed_obligation_ids=set(),
            )
            == []
        )


@pytest.mark.acceptance
def test_17_cr04_dropped_receipt_after_commit_idempotent_retry_across_epoch(
    golden_company_builder: CompanyBuilder,
    acc_pool: ConnectionPool[Any],
    acc_registry: DomainPackRegistry,
) -> None:
    """CR-04 (SF-06): retry with same command_id after dropped ACK/failover replays idempotently."""
    info = golden_company_builder(max_step=10)
    args = {
        "entity_id": "doc:meridian_plan",
        "title": "Project Meridian Delivery Plan",
        "body": "Final 2026-09-28 sign-off (idempotent).",
        "path": "/Meridian/Plan.md",
        "close_obligation_id": "ob:maya_update_plan",
    }

    with acc_pool.connection() as conn:
        r1 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=info.company_id,
                command_id="cr04-t5-idemp",
                worker_epoch=1,
                actor_id="actor:maya",
                observed_seq=10,
                as_of=PRIMARY_AS_OF,
                tool_name="publish_document",
                arguments=args,
            ),
            registry=acc_registry,
        )
        assert r1.status == "committed" and r1.commit_seq == 11 and r1.replayed is False

        # Simulate failover bumping current_epoch 1 -> 2 before client retries dropped receipt
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "UPDATE companies SET current_epoch = 2 WHERE company_id = %s", (info.company_id,)
            )

        r2 = execute_tool(
            conn,
            ToolCallRequest(
                company_id=info.company_id,
                command_id="cr04-t5-idemp",
                worker_epoch=2,
                actor_id="actor:maya",
                observed_seq=10,
                as_of=PRIMARY_AS_OF,
                tool_name="publish_document",
                arguments=args,
            ),
            registry=acc_registry,
        )
        assert r2.replayed is True
        assert r2.commit_seq == 11

        with conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s", (info.company_id,)
            )
            assert cur.fetchone() == (11,)
            cur.execute(
                """
                SELECT count(*)
                  FROM entity_versions
                 WHERE company_id = %s AND entity_id = 'doc:meridian_plan'
                """,
                (info.company_id,),
            )
            assert cur.fetchone() == (3,)
            # Exact outbox count for commit_seq=11 MUST be 1 (zero phantom/duplicate outbox!)
            cur.execute(
                "SELECT count(*) FROM outbox WHERE company_id = %s AND commit_seq = 11",
                (info.company_id,),
            )
            assert cur.fetchone() == (1,)
            # Cloned company retains full prior outbox & bm25_seq watermark fidelity
            cur.execute(
                "SELECT bm25_seq FROM company_index_watermarks WHERE company_id = %s",
                (info.company_id,),
            )
            assert cur.fetchone() == (11,)

        assert (
            scan_company_collateral_and_integrity(
                conn,
                company_id=info.company_id,
                since_commit_seq=10,
                allowed_entity_ids={"doc:meridian_plan"},
                allowed_obligation_ids={"ob:maya_update_plan"},
            )
            == []
        )


@pytest.mark.acceptance
def test_18_cr05_zombie_worker_stale_epoch_fenced_at_storage_layer(
    golden_company_builder: CompanyBuilder,
    acc_pool: ConnectionPool[Any],
    acc_registry: DomainPackRegistry,
    acc_run: AsyncRunner,
) -> None:
    """CR-05 (SF-06): stale-epoch zombie worker is fenced at storage layer with zero dirty rows."""
    info = golden_company_builder(max_step=10)
    with acc_pool.connection() as conn:
        # Healthy failover advances companies.current_epoch 1 -> 2
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "UPDATE companies SET current_epoch = 2 WHERE company_id = %s", (info.company_id,)
            )

        # Direct kernel write with stale worker_epoch=1 MUST raise StaleEpochError
        zombie_cmd = KernelCommand(
            company_id=info.company_id,
            command_id="cr05-zombie-direct",
            worker_epoch=1,
            actor_id="actor:maya",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=10,
            occurred_at=PRIMARY_AS_OF,
            tool_name="publish_document",
            expected_versions={"doc:meridian_plan": 2},
            entity_writes=(
                EntityWrite(
                    "doc:meridian_plan",
                    "document",
                    "Zombie",
                    "Corrupted by dead worker",
                    (INTERNAL_TOKEN_ID,),
                    PRIMARY_AS_OF,
                ),
            ),
            events=(EventSpec("document_published", ("doc:meridian_plan",)),),
        )
        with pytest.raises(StaleEpochError):
            commit_command(conn, zombie_cmd)

    # Also verify via LocalEnvSession: surfaces as non-retryable infra_error, zero DB mutation
    stale_anchor = TaskAnchor(
        info.company_id, "actor:maya", PRIMARY_SNAPSHOT_SEQ, PRIMARY_AS_OF, worker_epoch=1
    )

    async def _run() -> None:
        async with LocalEnvSession(acc_pool.connection, registry=acc_registry) as sess:
            await sess.reset(stale_anchor)
            out = await sess.step(
                ActionProposal.tool_call(
                    "publish_document",
                    {"entity_id": "doc:meridian_plan", "title": "Zombie", "body": "Dirty"},
                )
            )
            assert out.is_infra_error is True
            assert out.receipt is None
            assert out.infra_error is not None
            assert out.infra_error.error_type == "StaleEpochError"
            assert out.infra_error.retryable is False

    acc_run(_run())

    with acc_pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq FROM companies WHERE company_id = %s", (info.company_id,)
            )
            assert cur.fetchone() == (10,)
        assert (
            scan_company_collateral_and_integrity(
                conn,
                company_id=info.company_id,
                since_commit_seq=10,
                allowed_entity_ids=set(),
                allowed_obligation_ids=set(),
            )
            == []
        )
