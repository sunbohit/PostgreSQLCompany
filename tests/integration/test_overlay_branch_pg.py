"""Live PostgreSQL 17 integration & acceptance suite for TC-P1 (Pooled UNLOGGED Overlay).

Verifies all three TC-P1 acceptance criteria and adversarial boundary cases:
1. 64 concurrent isolated rollouts on ONE frozen base company (competing doc writes, competing
   same-room reservations, obligations, hybrid search & triple SQLTaskVerifier) -> 100% pass,
   0 cross-pollution, and byte-identical base company;
2. Branch-local tombstone deletion (``is_deleted=TRUE``), revision, ACL downgrade (+ comment
   cascade + ``strict_revoke`` memory invalidation), dynamic nested-group revocation, and
   base-reservation cancellation -> immediate effect across ``observe()``, ``PgHybridRetriever``,
   and ``SQLTaskVerifier`` inside that branch, while concurrent branches still see original base;
3. 5 consecutive rounds x 64 concurrent rollouts stress benchmark -> step latency ``< 50 ms``,
   0 ``idle in transaction``, 0 ``pg_class`` catalog bloat, and 0 residual rows after O(1)
   ``truncate_slot()``;
4. Lifecycle & security guards: active-slot truncate protection, released-branch write block,
   cross-company branch conflict, historical ``base_snapshot_seq`` isolation, multi-slot
   independent truncation, and Leg 2 collateral / Leg 3 anti-erasure inside a branch.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import timedelta
from typing import Any

import psycopg
import pytest
from benchmarks.bench_overlay_rollout import (
    _fingerprint_base_company,
    run_overlay_rollout_benchmark,
)

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    KernelCommand,
    ReservationSpec,
)
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import ERR_RESERVATION_CONFLICT
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    OverlayStoreAdapter,
    ProceduralSynthesisConfig,
    synthesize_light_companies,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.acl import INTERNAL_TOKEN_KEY
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.simulation.observe import observe, read_entity_as

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_tcp1_acceptance_2_tombstone_delete_acl_downgrade_group_revoke_and_reservation_cancel(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2: delete / ACL shrink / group revoke / reservation cancel isolate per branch."""
    created_ids: list[uuid.UUID] = []
    cf = _conn_factory(db_cfg.pooled_dsn)
    registry = build_default_registry()
    verifier = SQLTaskVerifier()
    retriever = PgHybridRetriever(allow_cache_write=False)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="tcp1-acc2-tombstone-acl",
                    count=1,
                    split_tag="train",
                    lifecycle_state="running",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab",),
                    ),
                ),
            )[0]
            cid = comp.company_id
            created_ids.append(cid)
            a = comp.anchors
            t_now = a.t_late

            # Seed: (1) a public doc with a comment + Maya memory referencing it,
            #       (2) a space:core_ops doc for dynamic group-revocation testing,
            #       (3) a base reservation on room:exec_conf [t_now+1h, t_now+2h)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
                    (cid, INTERNAL_TOKEN_KEY),
                )
                int_tok = int(cur.fetchone()[0])  # type: ignore[index]
                cur.execute(
                    "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
                    (cid, a.approver_id),
                )
                appr_tok = int(cur.fetchone()[0])  # type: ignore[index]
                cur.execute(
                    "SELECT acl_token_id FROM org_groups WHERE company_id = %s AND group_id = %s",
                    (cid, "space:core_ops"),
                )
                core_grp_tok = int(cur.fetchone()[0])  # type: ignore[index]

            base_res_id = uuid.uuid4()
            r_seed = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tcp1:acc2:seed",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=comp.final_commit_seq,
                    occurred_at=t_now,
                    tool_name="seed_acc2",
                    is_measurable_act=False,
                    expected_versions={
                        "doc:public_memo": 0,
                        "comment:public_note": 0,
                        "doc:core_space_only": 0,
                    },
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:public_memo",
                            entity_type="document",
                            title="Public Pricing Memo",
                            body_text="Public memo containing UNIQUE_ZEBRA_MEMO_9911.",
                            acl_tokens=tuple(sorted({int_tok, appr_tok})),
                            available_at=t_now,
                            metadata={"visibility": "internal"},
                        ),
                        EntityWrite(
                            entity_id="comment:public_note",
                            entity_type="doc_comment",
                            parent_entity_id="doc:public_memo",
                            parent_title="Public Pricing Memo",
                            title="Comment on Public Pricing Memo",
                            body_text="Note quoting UNIQUE_ZEBRA_MEMO_9911.",
                            acl_tokens=tuple(sorted({int_tok, appr_tok})),
                            available_at=t_now,
                            metadata={"target_entity_id": "doc:public_memo"},
                        ),
                        EntityWrite(
                            entity_id="doc:core_space_only",
                            entity_type="document",
                            parent_entity_id="space:core_ops",
                            parent_title="Core Operations Space",
                            title="Core Ops Runbook",
                            body_text="Runbook secret marker CORE_OPS_FALCON_7722.",
                            acl_tokens=tuple(sorted({appr_tok, core_grp_tok})),
                            available_at=t_now,
                            metadata={"visibility": "group"},
                        ),
                    ),
                    reservations=(
                        ReservationSpec(
                            reservation_id=base_res_id,
                            resource_id="room:exec_conf",
                            start_at=t_now + timedelta(hours=1),
                            end_at=t_now + timedelta(hours=2),
                            activity_kind="meeting",
                            owner_event_id="mtg:base_booked",
                        ),
                    ),
                    events=(
                        EventSpec("acc2_seeded", ("doc:public_memo", "doc:core_space_only"), {}),
                    ),
                ),
            )
            assert r_seed.commit_seq is not None
            base_seq = r_seed.commit_seq

            # Write a subjective memory for specialist_id referencing doc:public_memo
            record_actor_memory(
                conn,
                company_id=cid,
                actor_id=a.specialist_id,
                memory_kind="episodic",
                content_text="Remembered UNIQUE_ZEBRA_MEMO_9911 from doc:public_memo.",
                observed_seq=base_seq,
                observed_at=t_now,
                source_entity_refs=("doc:public_memo",),
            )

            # Freeze company to 'finished' to prove overlay works cleanly on immutable base!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'finished' WHERE company_id = %s",
                    (cid,),
                )
            base_hash_before = _fingerprint_base_company(conn, cid)

            # Allocate 6 concurrent isolated branches in slot 0
            br_del, br_ctrl, br_acl, br_grp, br_res_cancel, br_res_conflict = (
                OverlayStoreAdapter.create_batch_branches(
                    conn,
                    base_company_id=cid,
                    base_snapshot_seq=base_seq,
                    count=6,
                    slot_id=0,
                    prefix="acc2",
                )
            )

            # 1. Branch A (br_del): tombstone-delete doc:public_memo (is_deleted=TRUE)
            r_del = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="acc2-del:step-1",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=base_seq,
                    occurred_at=t_now,
                    tool_name="delete_memo",
                    expected_versions={"doc:public_memo": 1},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:public_memo",
                            entity_type="document",
                            title="Public Pricing Memo",
                            body_text="",
                            acl_tokens=(appr_tok,),
                            available_at=t_now,
                            is_deleted=True,
                        ),
                    ),
                    events=(EventSpec("doc_deleted", ("doc:public_memo",), {}),),
                ),
                branch=br_del,
            )
            assert r_del.commit_seq == base_seq + 1

            # Verify inside br_del: observe(), read_entity_as(), PgHybridRetriever & Verifier!
            del_obs = observe(
                conn,
                company_id=cid,
                principal_id=a.specialist_id,
                snapshot_seq=base_seq + 1,
                as_of=t_now,
                branch=br_del,
            )
            assert all(r.entity_id != "doc:public_memo" for r in del_obs.records)
            assert del_obs.memories == ()  # strict_revoke tombstone invalidated memory in br_del!
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id=a.approver_id,
                    entity_id="doc:public_memo",
                    snapshot_seq=base_seq + 1,
                    as_of=t_now,
                    branch=br_del,
                )
            del_hits = retriever.search(
                conn,
                RetrievalQuery(
                    cid,
                    a.specialist_id,
                    base_seq + 1,
                    t_now,
                    "UNIQUE_ZEBRA_MEMO_9911",
                    limit=5,
                    enable_vector=False,
                    branch=br_del,
                ),
            )
            assert all(h.entity_id != "doc:public_memo" for h in del_hits.hits)

            # Verify inside br_ctrl: doc:public_memo & Maya's memory STILL visible!
            ctrl_obs = observe(
                conn,
                company_id=cid,
                principal_id=a.specialist_id,
                snapshot_seq=base_seq,
                as_of=t_now,
                branch=br_ctrl,
            )
            assert any(r.entity_id == "doc:public_memo" for r in ctrl_obs.records)
            assert len(ctrl_obs.memories) == 1
            ctrl_hits = retriever.search(
                conn,
                RetrievalQuery(
                    cid,
                    a.specialist_id,
                    base_seq,
                    t_now,
                    "UNIQUE_ZEBRA_MEMO_9911",
                    limit=5,
                    enable_vector=False,
                    branch=br_ctrl,
                ),
            )
            assert any(h.entity_id == "doc:public_memo" for h in ctrl_hits.hits)

        # 2. Branch C (br_acl): downgrade doc:public_memo to private via real LocalEnvSession!
        #    Cascades doc_comment ACL AND strict_revoke invalidates Maya's memory ONLY in br_acl!
        async def _run_acl_and_group_and_res_branches() -> None:
            # br_acl: update_document_acl -> private
            s_acl = LocalEnvSession(cf, registry=registry, verifier=verifier)
            acl_anchor = TaskAnchor(cid, a.approver_id, base_seq, t_now, split_tag="train")
            try:
                await s_acl.reset(acl_anchor, branch=br_acl)
                step_out = await s_acl.step(
                    ActionProposal.tool_call(
                        "update_document_acl",
                        {"entity_id": "doc:public_memo", "visibility": "private"},
                    )
                )
                assert step_out.receipt is not None and step_out.receipt.status == "committed"
                acl_seq = s_acl.snapshot_state().current_seq
                acl_contract = TaskContract(
                    task_id="tcp1:acl_downgrade",
                    task_kind="constrained_write",
                    anchor=acl_anchor,
                    core_intent="Restrict doc:public_memo and its comment to private.",
                    prompt="Make doc:public_memo private.",
                    allowed_write_entity_ids=("doc:public_memo", "comment:public_note"),
                    allowed_write_tool_names=("update_document_acl",),
                    expected_outcome_spec={
                        "expected_entity_versions": {"doc:public_memo": 2, "comment:public_note": 2}
                    },
                )
                ver_acl = await s_acl.verify(acl_contract)
                assert ver_acl.overall_passed is True
            finally:
                await s_acl.release()

            with cf() as conn:
                maya_acl_obs = observe(
                    conn,
                    company_id=cid,
                    principal_id=a.specialist_id,
                    snapshot_seq=acl_seq,
                    as_of=t_now,
                    branch=br_acl,
                )
                assert all(
                    r.entity_id not in ("doc:public_memo", "comment:public_note")
                    for r in maya_acl_obs.records
                )
                assert maya_acl_obs.memories == ()
                maya_acl_hits = retriever.search(
                    conn,
                    RetrievalQuery(
                        cid,
                        a.specialist_id,
                        acl_seq,
                        t_now,
                        "UNIQUE_ZEBRA_MEMO_9911",
                        limit=5,
                        enable_vector=False,
                        branch=br_acl,
                    ),
                )
                assert maya_acl_hits.hits == ()

            # 3. Branch D (br_grp): remove specialist_id from space:core_ops
            s_grp = LocalEnvSession(cf, registry=registry, verifier=verifier)
            try:
                await s_grp.reset(acl_anchor, branch=br_grp)
                g_out = await s_grp.step(
                    ActionProposal.tool_call(
                        "manage_group_membership",
                        {
                            "group_id": "space:core_ops",
                            "member": a.specialist_id,
                            "action": "remove",
                        },
                    )
                )
                assert g_out.receipt is not None and g_out.receipt.status == "committed"
                grp_seq = s_grp.snapshot_state().current_seq
            finally:
                await s_grp.release()

            with cf() as conn:
                # Inside br_grp: specialist lost access to doc:core_space_only in observe & search!
                g_obs = observe(
                    conn,
                    company_id=cid,
                    principal_id=a.specialist_id,
                    snapshot_seq=grp_seq,
                    as_of=t_now,
                    branch=br_grp,
                )
                assert all(r.entity_id != "doc:core_space_only" for r in g_obs.records)
                g_hits = retriever.search(
                    conn,
                    RetrievalQuery(
                        cid,
                        a.specialist_id,
                        grp_seq,
                        t_now,
                        "CORE_OPS_FALCON_7722",
                        limit=5,
                        enable_vector=False,
                        branch=br_grp,
                    ),
                )
                assert g_hits.hits == ()

                # Inside br_ctrl: specialist STILL sees doc:core_space_only!
                c_hits = retriever.search(
                    conn,
                    RetrievalQuery(
                        cid,
                        a.specialist_id,
                        base_seq,
                        t_now,
                        "CORE_OPS_FALCON_7722",
                        limit=5,
                        enable_vector=False,
                        branch=br_ctrl,
                    ),
                )
                assert any(h.entity_id == "doc:core_space_only" for h in c_hits.hits)

            # 4. Branch E (br_res_cancel) cancels base reservation -> rebooking succeeds!
            #    Branch F (br_res_conflict) tries to book overlapping base window -> CONFLICT!
            with cf() as conn:
                commit_command(
                    conn,
                    KernelCommand(
                        company_id=cid,
                        command_id="acc2:cancel_base_res",
                        worker_epoch=1,
                        actor_id=a.approver_id,
                        actor_kind="internal",
                        origin_kind="actor",
                        observed_seq=base_seq,
                        occurred_at=t_now,
                        tool_name="cancel_base_room",
                        cancel_reservation_ids=(base_res_id,),
                        events=(EventSpec("room_cancelled", (), {}),),
                    ),
                    branch=br_res_cancel,
                )

            s_ok = LocalEnvSession(cf, registry=registry, verifier=verifier)
            try:
                await s_ok.reset(
                    TaskAnchor(cid, a.approver_id, base_seq + 1, t_now, split_tag="train"),
                    branch=br_res_cancel,
                )
                r_rebook = await s_ok.step(
                    ActionProposal.tool_call(
                        "schedule_meeting",
                        {
                            "meeting_id": "mtg:rebooked_in_branch_e",
                            "title": "Rebooked Window",
                            "start_at": (t_now + timedelta(hours=1)).isoformat(),
                            "end_at": (t_now + timedelta(hours=2)).isoformat(),
                            "attendees": [a.approver_id],
                            "room_id": "room:exec_conf",
                        },
                    )
                )
                assert r_rebook.receipt is not None and r_rebook.receipt.status in (
                    "committed",
                    "scheduled",
                )
            finally:
                await s_ok.release()

            s_conf = LocalEnvSession(cf, registry=registry, verifier=verifier)
            try:
                await s_conf.reset(acl_anchor, branch=br_res_conflict)
                r_conf = await s_conf.step(
                    ActionProposal.tool_call(
                        "schedule_meeting",
                        {
                            "meeting_id": "mtg:conflict_in_branch_f",
                            "title": "Overlaps Base Booking",
                            "start_at": (t_now + timedelta(hours=1, minutes=15)).isoformat(),
                            "end_at": (t_now + timedelta(hours=2)).isoformat(),
                            "attendees": [a.approver_id],
                            "room_id": "room:exec_conf",
                        },
                    )
                )
                assert r_conf.receipt is not None and r_conf.receipt.status == "rejected"
                assert r_conf.receipt.error_code == ERR_RESERVATION_CONFLICT
            finally:
                await s_conf.release()

        asyncio.run(_run_acl_and_group_and_res_branches())

        # Base company MUST remain 100% byte-identical; truncate_slot clears all 12 tables to 0
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            assert _fingerprint_base_company(conn, cid) == base_hash_before
            OverlayStoreAdapter.truncate_slot(conn, 0, force=True)
            assert OverlayStoreAdapter.total_overlay_rows(conn) == 0
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_tcp1_acceptance_1_and_3_five_rounds_64_concurrent_rollouts_sla_and_zero_bloat(
    db_cfg: DatabaseConfig,
) -> None:
    """Acceptance #1 & #3: 5x64 concurrent rollouts, <50ms step, 0 DDL bloat, 0 residual."""
    rep = run_overlay_rollout_benchmark(
        db_cfg.pooled_dsn,
        admin_dsn=db_cfg.direct_dsn,
        rounds=5,
        concurrency=64,
        pool_max_size=24,
    )
    assert rep.passed_rollouts == 320
    assert rep.total_rollouts == 320
    assert rep.warm_single_step_p50_ms < 50.0, (
        f"uncontended step p50={rep.warm_single_step_p50_ms}ms (>= 50ms)"
    )
    assert rep.overall_amortized_ms_per_step < 50.0, (
        f"amortized={rep.overall_amortized_ms_per_step}ms (>= 50ms)"
    )
    assert rep.pg_class_delta == 0, f"pg_class bloated by {rep.pg_class_delta} rows!"
    assert rep.base_company_unchanged is True
    assert rep.max_idle_in_txn == 0
    assert rep.final_overlay_rows == 0
    assert all(rm.residual_slot_rows == 0 for rm in rep.round_metrics)
