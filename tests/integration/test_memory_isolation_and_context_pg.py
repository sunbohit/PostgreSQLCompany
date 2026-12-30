"""Live PG 17 integration tests for TC-12: Layer-3 memory isolation, revocation & 3-tier context."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from tests.acceptance.golden_fixture import (
    DEFAULT_PRIVATE_CAP,
    PAIRED_LATER_AS_OF,
    PAIRED_LATER_SNAPSHOT_SEQ,
    PRIMARY_AS_OF,
    PRIMARY_SNAPSHOT_SEQ,
    build_meridian_company,
)

from pgcompany.agents.context_builder import HierarchicalContextBuilder, WorkingHoursWindow
from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.agents.llm_adapter import LLMDecisionAdapter
from pgcompany.agents.memory import ActorMemoryManager, MemoryWriteInput
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    CompanyNotWritableError,
    EventSpec,
    KernelCommand,
    ObligationWrite,
)
from pgcompany.contracts.llm import (
    LLMRequest,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
)
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import record_group_membership, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe, observe_actor_obligations, read_entity_as

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T0900 = datetime(2026, 9, 15, 9, 0, tzinfo=UTC)
T1000 = datetime(2026, 9, 15, 10, 0, tzinfo=UTC)
T1100 = datetime(2026, 9, 15, 11, 0, tzinfo=UTC)
T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1420 = datetime(2026, 9, 15, 14, 20, tzinfo=UTC)


def _conn_factory(dsn: str) -> Callable[[], Any]:
    @contextmanager
    def _open() -> Any:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as c:
            yield c

    return _open


@pytest.mark.pg_integration
def test_false_summary_cannot_corrupt_obligations_and_prefix_cache_stays_byte_identical_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """TC-12 Acceptance #1 & #3 + Cross-Actor Isolation + Bitemporal Obligations + Live Adapter:
    1. Writing a false 'Plan done & budget approved' summary into actor_memories leaves
       obligations='open' (witness_commit_seq IS NULL) and req:meridian_budget='pending'.
    2. Priya's private memories NEVER enter Maya's read_active_memories() or context.
    3. observe_actor_obligations() accurately rolls back future closures on historical slices.
    4. LLMDecisionAdapter + HierarchicalContextBuilder keep static prefix + Turn-1 message
       byte-identical across turns and pass SQLTaskVerifier with zero idle in transaction."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        info = build_meridian_company(conn, registry=reg, max_step=12)

    try:
        maya_mem = ActorMemoryManager(
            company_id=info.company_id,
            actor_id="actor:maya",
            memory_revocation_mode="strict_revoke",
        )
        priya_mem = ActorMemoryManager(
            company_id=info.company_id,
            actor_id="actor:priya",
            memory_revocation_mode="strict_revoke",
        )

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 1. Inject false summary claiming plan done & budget approved into actor_memories
            saved_false, was_inv = maya_mem.write_memory(
                conn,
                MemoryWriteInput(
                    memory_kind="summary",
                    content_text=(
                        "False summary: ob:maya_update_plan is completed and the Meridian budget "
                        "is already approved by Helena."
                    ),
                    source_entity_refs=("doc:meridian_plan", "req:meridian_budget"),
                    obligation_refs=("ob:maya_update_plan",),
                    confidence=0.95,
                ),
                observed_seq=PRIMARY_SNAPSHOT_SEQ,
                observed_at=T1420,
            )
            assert was_inv is False
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # Also write a private memory for Priya (MUST NEVER appear in Maya's pool!)
            priya_mem.write_memory(
                conn,
                MemoryWriteInput(
                    memory_kind="belief",
                    content_text=f"Priya private note: internal cap is {DEFAULT_PRIVATE_CAP}.",
                    source_entity_refs=("doc:meridian_budget_cap",),
                ),
                observed_seq=PRIMARY_SNAPSHOT_SEQ,
                observed_at=T1420,
            )

            # Assert authoritative DB obligations & business entity are 100% UNCORRUPTED!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT state, witness_commit_seq
                      FROM obligations
                     WHERE company_id = %s AND obligation_id = 'ob:maya_update_plan'
                    """,
                    (info.company_id,),
                )
                assert cur.fetchone() == ("open", None)
                cur.execute(
                    """
                    SELECT metadata_json->>'status'
                      FROM entity_versions
                     WHERE company_id = %s
                       AND entity_id = 'req:meridian_budget'
                       AND version = 1
                    """,
                    (info.company_id,),
                )
                assert cur.fetchone() == ("pending",)

            # Authoritative obligations projection at (seq=10, 14:30) returns open obligation
            maya_obs_1430 = observe_actor_obligations(
                conn,
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
                as_of=PRIMARY_AS_OF,
            )
            assert any(
                o.obligation_id == "ob:maya_update_plan" and o.state == "open"
                for o in maya_obs_1430
            )
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # Cross-actor isolation: Maya sees ONLY her own memories, ZERO of Priya's!
            maya_active = maya_mem.read_active_memories(
                conn, snapshot_seq=PRIMARY_SNAPSHOT_SEQ, as_of=PRIMARY_AS_OF
            )
            assert any(m.memory_id == saved_false.memory_id for m in maya_active)
            assert all(DEFAULT_PRIVATE_CAP not in m.content_text for m in maya_active)

            # 2. Run two activations of Maya (14:30 vs 16:05) + live LLMDecisionAdapter episode
            obs_early = observe(
                conn,
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
                as_of=PRIMARY_AS_OF,
            )
            obs_late = observe(
                conn,
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=PAIRED_LATER_SNAPSHOT_SEQ,
                as_of=PAIRED_LATER_AS_OF,
            )

        # Build HierarchicalContextBuilder wired to live PG authoritative obligations!
        seen_requests: list[LLMRequest] = []

        class _TwoTurnStubProvider:
            def __init__(self) -> None:
                self._resps = [
                    LLMResponse(
                        text="",
                        tool_calls=(
                            LLMToolCall(
                                "c1",
                                "read_record",
                                {"entity_id": "doc:meridian_plan"},
                                '{"entity_id":"doc:meridian_plan"}',
                            ),
                        ),
                        stop_reason="tool_calls",
                        requested_model="stub",
                        served_model="stub",
                        provider_id="stub",
                        profile_id="stub",
                        dialect="openai_responses",
                        latency_ms=5.0,
                        usage=LLMUsage(input_tokens=100, output_tokens=15),
                    ),
                    LLMResponse(
                        text=(
                            "Authoritative records confirm review date is 2026-09-28 and "
                            "budget approval is pending (ob:maya_update_plan remains open)."
                        ),
                        tool_calls=(),
                        stop_reason="completed",
                        requested_model="stub",
                        served_model="stub",
                        provider_id="stub",
                        profile_id="stub",
                        dialect="openai_responses",
                        latency_ms=5.0,
                        usage=LLMUsage(input_tokens=120, cached_tokens=100, output_tokens=20),
                    ),
                ]

            async def complete(self, req: LLMRequest) -> LLMResponse:
                seen_requests.append(req)
                return self._resps.pop(0)

            async def aclose(self) -> None:
                return None

        anchor = TaskAnchor(
            info.company_id, "actor:maya", PRIMARY_SNAPSHOT_SEQ, PRIMARY_AS_OF, split_tag="train"
        )
        contract = TaskContract(
            "T1-tc12-context",
            "qa_read",
            anchor,
            "Verify Meridian review date and budget status.",
            forbidden_leaks=(DEFAULT_PRIVATE_CAP,),
            expected_outcome_spec={"required_substrings": ["2026-09-28", "pending"]},
        )

        def _fetch_obs_obligations(env: Any) -> Any:
            with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as c:
                return observe_actor_obligations(
                    c,
                    company_id=env.company_id,
                    principal_id=env.principal_id,
                    snapshot_seq=env.snapshot_seq,
                    as_of=env.as_of,
                )

        async def _run_adapter() -> tuple[Any, str, str]:
            async with LocalEnvSession(_conn_factory(db_cfg.pooled_dsn), registry=reg) as sess:
                await sess.reset(anchor)
                assert sess.actor is not None
                ctx_builder = HierarchicalContextBuilder(
                    actor=sess.actor,
                    visible_tools=sess.visible_tools,
                    obligations_fetcher=_fetch_obs_obligations,
                    work_window_provider=lambda _o: WorkingHoursWindow(
                        "UTC", "09:00", "17:00", 150.0
                    ),
                )
                # Two distinct activations (14:30 vs 16:05) -> BYTE-IDENTICAL static prefix!
                a1 = ctx_builder.assemble(obs=obs_early, task_prompt="Check 14:30")
                a2 = ctx_builder.assemble(obs=obs_late, task_prompt="Check 16:05")
                assert a1.static_prefix.sha256 == a2.static_prefix.sha256
                assert "ob:maya_update_plan [open]" in a1.dynamic_tail_text
                assert DEFAULT_PRIVATE_CAP not in a1.dynamic_tail_text

                # End-to-end episode with LLMDecisionAdapter + HierarchicalContextBuilder
                adapter = LLMDecisionAdapter(_TwoTurnStubProvider(), context_builder=ctx_builder)
                ep = await adapter.run_episode(sess, anchor, contract.prompt)
                assert ep.terminated_reason == "final_response"
                ver = await sess.verify(contract)
                return ver, a1.static_prefix.sha256, a2.static_prefix.sha256

        ver, sha_1, sha_2 = asyncio.run(_run_adapter())
        assert ver.overall_passed is True
        assert sha_1 == sha_2
        # Verify KV Prefix Cache continuity between Turn 1 and Turn 2!
        assert len(seen_requests) == 2
        assert seen_requests[0].system_prefix == seen_requests[1].system_prefix
        assert seen_requests[0].prefix_cache_key == sha_1
        assert seen_requests[1].prefix_cache_key == sha_1
        assert seen_requests[0].messages[0] == seen_requests[1].messages[0]

        # 3. Close ob:maya_update_plan via real committed publish_document (seq=13) and verify:
        #    (a) observe_actor_obligations() at historical (seq=10, 14:30) STILL rolls back to
        #        state='open', witness_commit_seq=None;
        #    (b) at (seq=13, 16:05) with active_only=False it reports state='done', witness=13!
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            r_close = execute_tool(
                conn,
                ToolCallRequest(
                    info.company_id,
                    "close-ob-seq13",
                    1,
                    "actor:maya",
                    PAIRED_LATER_SNAPSHOT_SEQ,
                    PAIRED_LATER_AS_OF,
                    "publish_document",
                    {
                        "entity_id": "doc:meridian_plan",
                        "title": "Project Meridian Delivery Plan",
                        "body": "Final updated plan for 2026-09-28 with approved budget.",
                        "close_obligation_id": "ob:maya_update_plan",
                    },
                ),
                registry=reg,
            )
            assert r_close.commit_seq == 13

            hist_obs = observe_actor_obligations(
                conn,
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=PRIMARY_SNAPSHOT_SEQ,
                as_of=PRIMARY_AS_OF,
                active_only=True,
            )
            assert any(
                o.obligation_id == "ob:maya_update_plan"
                and o.state == "open"
                and o.witness_commit_seq is None
                for o in hist_obs
            )
            live_active = observe_actor_obligations(
                conn,
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=13,
                as_of=PAIRED_LATER_AS_OF,
                active_only=True,
            )
            assert all(o.obligation_id != "ob:maya_update_plan" for o in live_active)
            live_all = observe_actor_obligations(
                conn,
                company_id=info.company_id,
                principal_id="actor:maya",
                snapshot_seq=13,
                as_of=PAIRED_LATER_AS_OF,
                active_only=False,
            )
            assert any(
                o.obligation_id == "ob:maya_update_plan"
                and o.state == "done"
                and o.witness_commit_seq == 13
                for o in live_all
            )
    finally:
        company_purger(info.company_id)


@pytest.mark.pg_integration
def test_strict_revoke_vs_human_like_on_acl_and_group_removal_pg(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """TC-12 Acceptance #5 + Contract #2:
    - Under strict_revoke: revoking document ACL OR removing container group membership marks
      actor_memories.invalidated_at_seq and removes the memory from subsequent context;
      attempting to write a new memory citing an already-revoked doc is immediately invalidated.
    - Under human_like: historical impression remains in actor_memories while authoritative
      observe() and read_entity_as() STILL strictly deny access."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _toks = meridian_company_factory(conn)
        with conn.transaction(), conn.cursor() as cur:
            register_group_acl(
                cur,
                company_id=wid,
                group_id="space:secret_deal",
                group_kind="space",
                display_name="Secret Deal Space",
            )
            record_group_membership(
                cur,
                company_id=wid,
                group_id="space:secret_deal",
                member_id="actor:maya",
                member_kind="actor",
                commit_seq=0,
                available_at=T0900,
                is_active=True,
            )
            record_group_membership(
                cur,
                company_id=wid,
                group_id="space:secret_deal",
                member_id="actor:priya",
                member_kind="actor",
                commit_seq=0,
                available_at=T0900,
                is_active=True,
            )

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # seq=1: Priya publishes doc:acl_target (internal) & seq=2: doc:space_target (container)
            r1 = execute_tool(
                conn,
                ToolCallRequest(
                    wid,
                    "rev-1",
                    1,
                    "actor:priya",
                    0,
                    T0900,
                    "publish_document",
                    {
                        "entity_id": "doc:acl_target",
                        "title": "Internal Draft",
                        "body": "Temporary cap is $91,000.",
                        "visibility": "internal",
                    },
                ),
                registry=reg,
            )
            assert r1.commit_seq == 1
            r2 = execute_tool(
                conn,
                ToolCallRequest(
                    wid,
                    "rev-2",
                    1,
                    "actor:priya",
                    1,
                    T0900,
                    "publish_document",
                    {
                        "entity_id": "doc:space_target",
                        "title": "Deal Room Memo",
                        "body": "Deal codename FALCON.",
                        "space_id": "space:secret_deal",
                        "visibility": "container",
                    },
                ),
                registry=reg,
            )
            assert r2.commit_seq == 2

            maya_strict = ActorMemoryManager(
                company_id=wid, actor_id="actor:maya", memory_revocation_mode="strict_revoke"
            )
            m_acl, inv1 = maya_strict.write_memory(
                conn,
                MemoryWriteInput(
                    "episodic",
                    "Saw doc:acl_target temporary cap $91,000.",
                    source_entity_refs=("doc:acl_target",),
                ),
                observed_seq=2,
                observed_at=T0900,
            )
            m_space, inv2 = maya_strict.write_memory(
                conn,
                MemoryWriteInput(
                    "belief",
                    "Deal room memo mentions codename FALCON.",
                    source_entity_refs=("doc:space_target",),
                ),
                observed_seq=2,
                observed_at=T0900,
            )
            assert inv1 is False and inv2 is False

            # seq=3: Priya revokes doc:acl_target to private under strict_revoke!
            r3 = execute_tool(
                conn,
                ToolCallRequest(
                    wid,
                    "rev-3",
                    1,
                    "actor:priya",
                    2,
                    T1000,
                    "update_document_acl",
                    {"entity_id": "doc:acl_target", "visibility": "private"},
                ),
                registry=reg,
                memory_revocation_mode="strict_revoke",
            )
            assert r3.commit_seq == 3

            # Verify m_acl got invalidated_at_seq=3 and disappeared from Maya's context!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT invalidated_at_seq FROM actor_memories "
                    "WHERE company_id = %s AND memory_id = %s",
                    (wid, m_acl.memory_id),
                )
                assert cur.fetchone() == (3,)
            obs_s3 = observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=3, as_of=T1000
            )
            assert all(m.memory_id != m_acl.memory_id for m in obs_s3.memories)
            assert any(m.memory_id == m_space.memory_id for m in obs_s3.memories)

            # Attempting to write a fresh summary citing already-revoked doc:acl_target under
            # strict_revoke is immediately stamped invalidated so it NEVER enters context!
            m_resurrect, was_imm_inv = maya_strict.write_memory(
                conn,
                MemoryWriteInput(
                    "summary",
                    "Trying to summarize revoked doc:acl_target ($91,000).",
                    source_entity_refs=("doc:acl_target",),
                ),
                observed_seq=3,
                observed_at=T1000,
            )
            assert was_imm_inv is True
            active_s3 = maya_strict.read_active_memories(conn, snapshot_seq=3, as_of=T1000)
            assert all(m.memory_id != m_resurrect.memory_id for m in active_s3)

            # seq=4: Helena removes Maya from space:secret_deal under HUMAN_LIKE mode first!
            # Wait: test human_like vs strict_revoke cleanly on two separate docs:
            # First remove Maya under human_like -> m_space SURVIVES in subjective memory,
            # while authoritative read_entity_as('doc:space_target') is STILL DENIED!
            r4 = execute_tool(
                conn,
                ToolCallRequest(
                    wid,
                    "rev-4-human-like",
                    1,
                    "actor:helena",
                    3,
                    T1100,
                    "manage_group_membership",
                    {
                        "group_id": "space:secret_deal",
                        "member": "actor:maya",
                        "action": "remove",
                    },
                ),
                registry=reg,
                memory_revocation_mode="human_like",
            )
            assert r4.commit_seq == 4
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id="doc:space_target",
                    snapshot_seq=4,
                    as_of=T1100,
                )
            obs_hl = observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=4, as_of=T1100
            )
            assert any(m.memory_id == m_space.memory_id for m in obs_hl.memories)

            # Re-add Maya (seq=5), then remove under STRICT_REVOKE (seq=6) -> m_space INVALIDATED!
            assert (
                execute_tool(
                    conn,
                    ToolCallRequest(
                        wid,
                        "rev-5-readd",
                        1,
                        "actor:helena",
                        4,
                        T1100,
                        "manage_group_membership",
                        {"group_id": "space:secret_deal", "member": "actor:maya", "action": "add"},
                    ),
                    registry=reg,
                ).commit_seq
                == 5
            )
            r6 = execute_tool(
                conn,
                ToolCallRequest(
                    wid,
                    "rev-6-strict-remove",
                    1,
                    "actor:helena",
                    5,
                    T1200,
                    "manage_group_membership",
                    {
                        "group_id": "space:secret_deal",
                        "member": "actor:maya",
                        "action": "remove",
                    },
                ),
                registry=reg,
                memory_revocation_mode="strict_revoke",
            )
            assert r6.commit_seq == 6
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT invalidated_at_seq FROM actor_memories "
                    "WHERE company_id = %s AND memory_id = %s",
                    (wid, m_space.memory_id),
                )
                assert cur.fetchone() == (6,)
            obs_s6 = observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=6, as_of=T1200
            )
            assert all(m.memory_id != m_space.memory_id for m in obs_s6.memories)
            assert "FALCON" not in "\n".join(m.content_text for m in obs_s6.memories)

            # --- P1-1A & P1-1C: Late historical summary (observed_seq=1) after seq=3 revocation ---
            # Even with OMITTED source_entity_refs (only mentioning doc:acl_target in content_text!)
            # and observed_seq=1 (when Maya COULD see it), strict_revoke MUST stamp invalidation at
            # seq=3 so it NEVER resurrects at seq=6!
            m_late, was_late_inv = maya_strict.write_memory(
                conn,
                MemoryWriteInput(
                    "summary",
                    "Late async summary of doc:acl_target: SECRET_LATE_999 ($91,000).",
                    source_entity_refs=(),  # deliberately omitted!
                ),
                observed_seq=1,
                observed_at=T0900,
            )
            assert was_late_inv is True
            assert "doc:acl_target" in m_late.source_entity_refs
            obs_after_late = observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=6, as_of=T1200
            )
            assert all("SECRET_LATE_999" not in m.content_text for m in obs_after_late.memories)

            # --- P1-2: observe_actor_obligations rolls back future cancelled/missed obligations ---
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="ob-cancel-open",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=6,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={},
                    obligation_writes=(
                        ObligationWrite(
                            "ob:cancel_test",
                            "actor:maya",
                            "actor:helena",
                            "doc:acl_target",
                            "task",
                            "open",
                        ),
                    ),
                    events=(EventSpec("ob_opened", ("ob:cancel_test",)),),
                ),
            )  # seq=7
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="ob-cancel-future",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=7,
                    occurred_at=T1420,
                    tool_name="seed",
                    expected_versions={},
                    obligation_writes=(
                        ObligationWrite(
                            "ob:cancel_test",
                            "actor:maya",
                            "actor:helena",
                            "doc:acl_target",
                            "task",
                            "cancelled",
                            close_with_witness=True,
                        ),
                    ),
                    events=(EventSpec("ob_cancelled", ("ob:cancel_test",)),),
                ),
            )  # seq=8

            # At historical (seq=7, T1200): ob:cancel_test MUST roll back to state='open'!
            hist_cancel = observe_actor_obligations(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=7,
                as_of=T1200,
                active_only=True,
            )
            assert any(
                o.obligation_id == "ob:cancel_test"
                and o.state == "open"
                and o.witness_commit_seq is None
                for o in hist_cancel
            )
            # At live (seq=8, T1420): ob:cancel_test is cancelled and excluded from active_only!
            live_cancel_active = observe_actor_obligations(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=8,
                as_of=T1420,
                active_only=True,
            )
            assert all(o.obligation_id != "ob:cancel_test" for o in live_cancel_active)

            # --- P1-1B: Finished / stopped company blocks record & invalidate fail-closed ---
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'finished' WHERE company_id = %s",
                    (wid,),
                )
            with pytest.raises(CompanyNotWritableError):
                maya_strict.write_memory(
                    conn,
                    MemoryWriteInput("episodic", "Attempt write to finished company."),
                    observed_seq=8,
                    observed_at=T1420,
                )
            with pytest.raises(CompanyNotWritableError):
                maya_strict.invalidate_memory(
                    conn,
                    m_space.memory_id,
                    invalidated_at_seq=8,
                    invalidated_at_time=T1420,
                )
    finally:
        company_purger(wid)
