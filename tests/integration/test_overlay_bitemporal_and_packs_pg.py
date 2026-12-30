"""Live PG 17 regressions for TC-P1 bitemporal overlay, search tokens, GiST & 3-pack E2E.

Covers P1-4 (monotonic available_at), P1-5 (obligation reassignment ghost), P1-6 (verifier
as_of & > max_sess_seq isolation), P2-1 (branch lexical token boundaries), intra-branch GiST
exclusion, scheduled_events_suppressed, branch mail_group expansion, and software_eng +
supply_chain Overlay E2E on lifecycle_state='finished' frozen companies.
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
from benchmarks.bench_overlay_rollout import _fingerprint_base_company

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    CommandConflictError,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    ObligationWrite,
    ReservationSpec,
)
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import ERR_RESERVATION_CONFLICT, ToolCallRequest
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    GoldenStubRunner,
    OverlayStoreAdapter,
    ProceduralSynthesisConfig,
    extract_rl_tasks_from_company,
    synthesize_light_companies,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.kernel.acl import register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.simulation.observe import observe_actor_obligations, read_entity_as

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_harden_p1_4_p1_5_p1_6_p2_1_monotonic_ob_ghost_verifier_asof_and_search_tokens(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-4 (available_at), P1-5 (ob ghost), P1-6 (verifier as_of/seq), P2-1 (search tokens)."""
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
                    root_seed="htcp1-p1-456-p21",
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

            br = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=comp.final_commit_seq,
                branch_id="p456-br",
                slot_id=5,
            )

            # P1-4: First branch override with backward available_at MUST fail!
            with pytest.raises(CommandConflictError, match="monotonic"):
                commit_command(
                    conn,
                    KernelCommand(
                        company_id=cid,
                        command_id="p4:backdate_first_override",
                        worker_epoch=1,
                        actor_id=a.approver_id,
                        actor_kind="internal",
                        origin_kind="actor",
                        observed_seq=comp.final_commit_seq,
                        occurred_at=t_now,
                        tool_name="publish_document",
                        expected_versions={a.innocent_neighbor_id: 1},
                        entity_writes=(
                            EntityWrite(
                                entity_id=a.innocent_neighbor_id,
                                entity_type="document",
                                title="Time Travel v2",
                                body_text="Backdated 5h!",
                                acl_tokens=(1,),
                                available_at=t_now - timedelta(hours=5),
                            ),
                        ),
                        events=(EventSpec("doc_published", (a.innocent_neighbor_id,), {}),),
                    ),
                    branch=br,
                )

            # Valid future-effective v2 (+2h) succeeds -> subsequent v3 at +1h MUST fail!
            r_fut = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="p4:valid_future_v2",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=comp.final_commit_seq,
                    occurred_at=t_now,
                    tool_name="publish_document",
                    expected_versions={a.innocent_neighbor_id: 1},
                    entity_writes=(
                        EntityWrite(
                            entity_id=a.innocent_neighbor_id,
                            entity_type="document",
                            title="Scheduled Future v2",
                            body_text="Effective in +2h",
                            acl_tokens=(1,),
                            available_at=t_now + timedelta(hours=2),
                        ),
                    ),
                    events=(EventSpec("doc_published", (a.innocent_neighbor_id,), {}),),
                ),
                branch=br,
            )
            seq_fut = r_fut.commit_seq
            assert seq_fut is not None

            with pytest.raises(CommandConflictError, match="monotonic"):
                commit_command(
                    conn,
                    KernelCommand(
                        company_id=cid,
                        command_id="p4:backdate_branch_v3",
                        worker_epoch=1,
                        actor_id=a.approver_id,
                        actor_kind="internal",
                        origin_kind="actor",
                        observed_seq=seq_fut,
                        occurred_at=t_now,
                        tool_name="publish_document",
                        expected_versions={a.innocent_neighbor_id: 2},
                        entity_writes=(
                            EntityWrite(
                                entity_id=a.innocent_neighbor_id,
                                entity_type="document",
                                title="Backdated v3",
                                body_text="1h < 2h",
                                acl_tokens=(1,),
                                available_at=t_now + timedelta(hours=1),
                            ),
                        ),
                        events=(EventSpec("doc_published", (a.innocent_neighbor_id,), {}),),
                    ),
                    branch=br,
                )

            # P1-5: Reassign base self_obligation_id from specialist_id -> delegate_id in branch
            r_ob = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="p5:reassign_ob",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq_fut,
                    occurred_at=t_now,
                    tool_name="reassign_ob",
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id=a.self_obligation_id,
                            owner_id=a.delegate_id,
                            requester_id=a.delegate_id,
                            source_entity_id=a.attribution_entity_id,
                            obligation_kind="promise",
                            state="open",
                            due_at=t_now + timedelta(days=2),
                            required_artifact=a.self_artifact,
                        ),
                    ),
                    reservations=(
                        ReservationSpec(
                            reservation_id=uuid.uuid4(),
                            resource_id="room:later_seq_only",
                            start_at=t_now + timedelta(hours=3),
                            end_at=t_now + timedelta(hours=4),
                            activity_kind="meeting",
                            owner_event_id="mtg:later_seq",
                        ),
                    ),
                    events=(EventSpec("obligation_reassigned", (a.attribution_entity_id,), {}),),
                ),
                branch=br,
            )
            seq_ob = r_ob.commit_seq
            assert seq_ob is not None

            # Former owner specialist_id has 0 ghost obligations; delegate_id owns it!
            spec_obs = observe_actor_obligations(
                conn,
                company_id=cid,
                principal_id=a.specialist_id,
                snapshot_seq=seq_ob,
                as_of=t_now,
                active_only=False,
                branch=br,
            )
            assert a.self_obligation_id not in {o.obligation_id for o in spec_obs}
            del_obs = observe_actor_obligations(
                conn,
                company_id=cid,
                principal_id=a.delegate_id,
                snapshot_seq=seq_ob,
                as_of=t_now,
                active_only=False,
                branch=br,
            )
            assert a.self_obligation_id in {o.obligation_id for o in del_obs}
            spec_hist = observe_actor_obligations(
                conn,
                company_id=cid,
                principal_id=a.specialist_id,
                snapshot_seq=comp.final_commit_seq,
                as_of=t_now,
                active_only=False,
                branch=br,
            )
            assert a.self_obligation_id in {o.obligation_id for o in spec_hist}

            # Close write_obligation_id at seq_ob + 1 to test P1-6 > max_sess_seq filter!
            r_close = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="p6:close_later_ob",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq_ob,
                    occurred_at=t_now,
                    tool_name="close_ob",
                    obligation_writes=(
                        ObligationWrite(
                            obligation_id=a.write_obligation_id,
                            owner_id=a.approver_id,
                            requester_id=a.specialist_id,
                            source_entity_id=a.write_target_entity_id,
                            obligation_kind="task",
                            state="done",
                            due_at=t_now + timedelta(days=1),
                            close_with_witness=True,
                        ),
                    ),
                    events=(EventSpec("obligation_done", (a.write_target_entity_id,), {}),),
                ),
                branch=br,
            )
            assert r_close.commit_seq is not None

            # P2-1: Branch lexical search rejects substring false hits ("cat" vs "education")
            r_edu = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="p21:edu_doc",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=r_close.commit_seq,
                    occurred_at=t_now,
                    tool_name="publish_document",
                    expected_versions={"doc:edu_prog": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:edu_prog",
                            entity_type="document",
                            title="Benefits Update",
                            body_text="Annual education reimbursement program.",
                            acl_tokens=(1,),
                            available_at=t_now,
                        ),
                    ),
                    events=(EventSpec("doc_published", ("doc:edu_prog",), {}),),
                ),
                branch=br,
            )
            assert r_edu.commit_seq is not None

            res_cat = retriever.search(
                conn,
                RetrievalQuery(
                    company_id=cid,
                    principal_id=a.approver_id,
                    query_text="cat",
                    snapshot_seq=r_edu.commit_seq,
                    as_of=t_now,
                    enable_vector=False,
                    branch=br,
                ),
            )
            assert "doc:edu_prog" not in {h.entity_id for h in res_cat.hits}
            res_edu = retriever.search(
                conn,
                RetrievalQuery(
                    company_id=cid,
                    principal_id=a.approver_id,
                    query_text="education",
                    snapshot_seq=r_edu.commit_seq,
                    as_of=t_now,
                    enable_vector=False,
                    branch=br,
                ),
            )
            assert any(h.entity_id == "doc:edu_prog" and h.bm25_score > 0.0 for h in res_edu.hits)

        # P1-6: SQLTaskVerifier at (snapshot_seq=seq_fut, as_of=t_now) MUST see v1 (NOT +2h v2),
        # open write_obligation_id (NOT seq_ob+1 done), and no active room:later_seq_only!
        async def _verify_asof_and_seq_isolation() -> None:
            anchor = TaskAnchor(cid, a.approver_id, seq_fut, t_now, split_tag="train")
            contract = TaskContract(
                task_id="htcp1:p1-6-asof-seq",
                task_kind="qa_read",
                anchor=anchor,
                core_intent="Verify bitemporal as_of and max_sess_seq isolation in overlay.",
                prompt="Confirm document version and open obligation.",
                expected_outcome_spec={
                    "expected_entity_versions": {a.innocent_neighbor_id: 1},
                    "expected_obligation_states": {a.write_obligation_id: "open"},
                    "expected_reservations": [
                        {"resource_id": "room:later_seq_only", "is_active": False}
                    ],
                },
            )
            sess = LocalEnvSession(cf, registry=registry, verifier=verifier)
            try:
                await sess.reset(anchor, branch=br)
                await sess.step(ActionProposal.final_response("Confirmed."))
                ver = await sess.verify(contract)
                assert ver.overall_passed is True, ver.checks
            finally:
                await sess.release()

        asyncio.run(_verify_asof_and_seq_isolation())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_harden_coverage_intra_branch_gist_mail_group_and_three_pack_finished_overlay(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Coverage closure: intra-branch GiST, scheduled_events_suppressed, mail_group & 3-pack."""
    created_ids: list[uuid.UUID] = []
    cf = _conn_factory(db_cfg.pooled_dsn)
    registry = build_default_registry()
    verifier = SQLTaskVerifier()

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            kc = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp1-cov-kc",
                    count=1,
                    split_tag="train",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("knowledge_collab",),
                    ),
                ),
            )[0]
            created_ids.append(kc.company_id)
            a = kc.anchors
            t_now = a.t_late

            with conn.transaction(), conn.cursor() as cur:
                register_group_acl(
                    cur,
                    company_id=kc.company_id,
                    group_id="mail:branch_dl",
                    group_kind="mail_group",
                    display_name="Branch DL",
                )

            br1 = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=kc.company_id,
                base_snapshot_seq=kc.final_commit_seq,
                branch_id="cov-gist-1",
                slot_id=6,
            )
            br2 = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=kc.company_id,
                base_snapshot_seq=kc.final_commit_seq,
                branch_id="cov-gist-2",
                slot_id=6,
            )

            # 1. Intra-branch GiST exclusion + explicit scheduled_events_suppressed accounting
            m1 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=kc.company_id,
                    command_id="cov:mtg1",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    origin_kind="actor",
                    observed_seq=kc.final_commit_seq,
                    as_of=t_now,
                    tool_name="schedule_meeting",
                    arguments={
                        "title": "Review A",
                        "attendees": [a.specialist_id],
                        "room_id": "room:boardroom_alpha",
                        "start_at": (t_now + timedelta(hours=1)).isoformat(),
                        "end_at": (t_now + timedelta(hours=2)).isoformat(),
                    },
                ),
                registry=registry,
                branch=br1,
            )
            assert m1.status == "scheduled" and m1.commit_seq is not None
            assert int(m1.result.get("scheduled_events_suppressed", 0)) >= 1
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM sim_event_queue WHERE company_id = %s",
                    (kc.company_id,),
                )
                assert int(cur.fetchone()[0]) == 0  # type: ignore[index]

            # Overlapping booking inside SAME branch hits branch_resource_reservations_s6_excl!
            m_dup = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=kc.company_id,
                    command_id="cov:mtg1_overlap",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    origin_kind="actor",
                    observed_seq=m1.commit_seq,
                    as_of=t_now,
                    tool_name="schedule_meeting",
                    arguments={
                        "title": "Overlap Same Branch",
                        "attendees": [a.delegate_id],
                        "room_id": "room:boardroom_alpha",
                        "start_at": (t_now + timedelta(hours=1, minutes=30)).isoformat(),
                        "end_at": (t_now + timedelta(hours=2, minutes=30)).isoformat(),
                    },
                ),
                registry=registry,
                branch=br1,
            )
            assert m_dup.status == "rejected"
            assert m_dup.error_code == ERR_RESERVATION_CONFLICT

            # Same room/time in DIFFERENT branch br2 succeeds concurrently!
            m_br2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=kc.company_id,
                    command_id="cov:mtg2_other_branch",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    origin_kind="actor",
                    observed_seq=kc.final_commit_seq,
                    as_of=t_now,
                    tool_name="schedule_meeting",
                    arguments={
                        "title": "Review B",
                        "attendees": [a.specialist_id],
                        "room_id": "room:boardroom_alpha",
                        "start_at": (t_now + timedelta(hours=1)).isoformat(),
                        "end_at": (t_now + timedelta(hours=2)).isoformat(),
                    },
                ),
                registry=registry,
                branch=br2,
            )
            assert m_br2.status == "scheduled"

            # 2. Branch-local mail_group recipient freeze expansion
            r_mg = commit_command(
                conn,
                KernelCommand(
                    company_id=kc.company_id,
                    command_id="cov:add_mail_dl",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=m1.commit_seq,
                    occurred_at=t_now,
                    tool_name="manage_group_membership",
                    group_membership_writes=(
                        GroupMembershipWrite(
                            group_id="mail:branch_dl",
                            member_id=a.specialist_id,
                            member_kind="actor",
                            available_at=t_now,
                            is_active=True,
                        ),
                    ),
                    events=(EventSpec("group_membership_changed", ("mail:branch_dl",), {}),),
                ),
                branch=br1,
            )
            assert r_mg.commit_seq is not None
            msg_rec = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=kc.company_id,
                    command_id="cov:send_mail_dl",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    origin_kind="actor",
                    observed_seq=r_mg.commit_seq,
                    as_of=t_now,
                    tool_name="send_message",
                    arguments={
                        "message_kind": "email",
                        "recipients": ["mail:branch_dl"],
                        "subject": "Branch DL Memo",
                        "body": "Hello branch DL members!",
                    },
                ),
                registry=registry,
                branch=br1,
            )
            assert msg_rec.status == "committed" and msg_rec.commit_seq is not None
            msg_eid = str(msg_rec.result["entity_id"])
            got = read_entity_as(
                conn,
                company_id=kc.company_id,
                principal_id=a.specialist_id,
                entity_id=msg_eid,
                snapshot_seq=msg_rec.commit_seq,
                as_of=t_now,
                branch=br1,
            )
            assert "Branch DL" in got.title
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=kc.company_id,
                    principal_id=a.delegate_id,
                    entity_id=msg_eid,
                    snapshot_seq=msg_rec.commit_seq,
                    as_of=t_now,
                    branch=br1,
                )

            # 3. software_eng + supply_chain Overlay E2E on lifecycle_state='finished' companies
            other_packs = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp1-cov-3packs",
                    count=2,
                    split_tag="train",
                    lifecycle_state="finished",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("software_eng", "supply_chain"),
                    ),
                ),
            )
            for comp_p in other_packs:
                created_ids.append(comp_p.company_id)

        async def _run_finished_pack_writes() -> None:
            runner = GoldenStubRunner()
            for idx, comp_p in enumerate(other_packs):
                with cf() as c:
                    fp_before = _fingerprint_base_company(c, comp_p.company_id)
                    batch = extract_rl_tasks_from_company(
                        c,
                        company_id=comp_p.company_id,
                        snapshot_seq=comp_p.final_commit_seq,
                        as_of=comp_p.anchors.t_late,
                    )
                    assert batch.source_lifecycle_state == "finished"
                    write_cases = [
                        tc for tc in batch.tasks if tc.contract.task_kind == "constrained_write"
                    ]
                    assert write_cases, f"No write task extracted for {comp_p.domain_pack}"
                    br_p = OverlayStoreAdapter.create_branch(
                        c,
                        base_company_id=comp_p.company_id,
                        base_snapshot_seq=comp_p.final_commit_seq,
                        branch_id=f"fin-pack-{idx}",
                        slot_id=7,
                    )

                tc = write_cases[0]
                sess = LocalEnvSession(cf, registry=registry, verifier=verifier)
                try:
                    obs = await sess.reset(tc.contract.anchor, branch=br_p)
                    await runner.run_episode(tc, sess, obs)
                    ver = await sess.verify(tc.contract)
                    assert ver.overall_passed is True, (
                        f"{comp_p.domain_pack} failed on finished overlay: {ver.checks}"
                    )
                finally:
                    await sess.release()

                with cf() as c:
                    assert _fingerprint_base_company(c, comp_p.company_id) == fp_before

        asyncio.run(_run_finished_pack_writes())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)
