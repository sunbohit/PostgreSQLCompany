"""Live PostgreSQL 17 adversarial hardening regressions for TC-P1 (locks, revoke, guards).

Permanently seals P1-1, P1-2, P1-3 & P2-2:
1. P1-1: Concurrent ``commit_branch_command`` vs ``pgcompany_truncate_overlay_slot(force=False)``
   -> zero ``DeadlockDetected``, zero ``force=False`` TOCTOU wipe, per-slot ``truncate_all_slots``;
2. P1-2: Branch-local dynamic group removal (direct actor & nested subgroup) triggers
   ``strict_revoke`` memory invalidation in ``branch_actor_memories`` (0 leaked memories, 0 base
   mutations, historical slice preserved);
3. P1-3 & P2-2: Released branches block ``execute_tool`` (0 ``branch_action_ledger`` rows),
   ``LocalEnvSession.reset()`` (0 ``branch_visibility_receipts`` rows), and direct audit helpers;
   forged cross-company ``release_branch()`` fails with ``CommandConflictError`` without touching
   the victim; ``LocalEnvSession.reset()`` rejects ``snapshot_seq`` outside branch timeline.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from datetime import timedelta
from typing import Any

import psycopg
import pytest
from benchmarks.bench_overlay_rollout import _fingerprint_base_company

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    CommandConflictError,
    CompanyNotWritableError,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
)
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.contracts.verification import TaskAnchor
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    OverlayStoreAdapter,
    ProceduralSynthesisConfig,
    synthesize_light_companies,
)
from pgcompany.kernel.acl import INTERNAL_TOKEN_KEY, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe
from pgcompany.store.overlay_adapter import (
    record_branch_rejected_action,
    record_branch_visibility_receipt,
)

pytestmark = pytest.mark.pg_integration


def _conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def test_harden_p1_1_concurrent_commit_vs_truncate_zero_deadlock_and_per_slot_all(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-1: Canonical forward lock order prevents DeadlockDetected & force=False TOCTOU."""
    created_ids: list[uuid.UUID] = []
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp1-p1-1-lock-order",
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

            active_branches = OverlayStoreAdapter.create_batch_branches(
                conn,
                base_company_id=cid,
                base_snapshot_seq=comp.final_commit_seq,
                count=6,
                slot_id=0,
                prefix="locktest",
            )

        deadlocks: list[BaseException] = []

        def _writer_worker(idx: int, br: BranchScope) -> int:
            committed = 0
            with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as c:
                for step in range(12):
                    try:
                        commit_command(
                            c,
                            KernelCommand(
                                company_id=cid,
                                command_id=f"lk:{idx}:{step}",
                                worker_epoch=1,
                                actor_id=a.approver_id,
                                actor_kind="internal",
                                origin_kind="actor",
                                observed_seq=comp.final_commit_seq + step,
                                occurred_at=t_now + timedelta(seconds=step),
                                tool_name="publish_document",
                                expected_versions={f"doc:lk_{idx}_{step}": 0},
                                entity_writes=(
                                    EntityWrite(
                                        entity_id=f"doc:lk_{idx}_{step}",
                                        entity_type="document",
                                        title=f"LK {idx}-{step}",
                                        body_text="Concurrent lock-order check",
                                        acl_tokens=(1,),
                                        available_at=t_now + timedelta(seconds=step),
                                    ),
                                ),
                                events=(EventSpec("doc_published", (f"doc:lk_{idx}_{step}",), {}),),
                            ),
                            branch=br,
                        )
                        committed += 1
                    except psycopg.errors.DeadlockDetected as exc:
                        deadlocks.append(exc)
                        raise
            return committed

        def _truncate_prober() -> int:
            blocked_count = 0
            with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as c:
                for _ in range(25):
                    try:
                        OverlayStoreAdapter.truncate_slot(c, 0, force=False)
                        raise AssertionError("force=False truncated a slot with active branches!")
                    except psycopg.errors.DeadlockDetected as exc:
                        deadlocks.append(exc)
                        raise
                    except psycopg.errors.RaiseException as exc:
                        assert "active branch" in str(exc)
                        blocked_count += 1
            return blocked_count

        with ThreadPoolExecutor(max_workers=8) as ex:
            writer_futs = [ex.submit(_writer_worker, i, br) for i, br in enumerate(active_branches)]
            trunc_fut_a = ex.submit(_truncate_prober)
            trunc_fut_b = ex.submit(_truncate_prober)
            total_committed = sum(f.result() for f in writer_futs)
            blocked_total = trunc_fut_a.result() + trunc_fut_b.result()

        assert not deadlocks
        assert total_committed == 6 * 12
        assert blocked_total == 50

        # Verify per-slot transactions in truncate_all_slots(): slot 0 released, slot 1 active
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            for br in active_branches:
                OverlayStoreAdapter.release_branch(conn, br)
            br_s1 = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=comp.final_commit_seq,
                branch_id="s1-active",
                slot_id=1,
            )
            with pytest.raises(psycopg.errors.RaiseException, match="active branch"):
                OverlayStoreAdapter.truncate_all_slots(conn, force=False)
            # Slot 0 already committed independently before slot 1 failed!
            assert OverlayStoreAdapter.slot_stats(conn, 0).total_rows == 0
            assert OverlayStoreAdapter.slot_stats(conn, 1).active_branches == 1

            OverlayStoreAdapter.release_branch(conn, br_s1)
            OverlayStoreAdapter.truncate_all_slots(conn, force=False)
            assert OverlayStoreAdapter.total_overlay_rows(conn) == 0
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_harden_p1_2_branch_group_removal_strict_revoke_memory_invalidation(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-2: Direct actor removal & nested subgroup removal invalidate branch actor_memories."""
    created_ids: list[uuid.UUID] = []
    registry = build_default_registry()
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp1-p1-2-group-mem",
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

            # Register a dedicated parent space:nested_vault + nested team:sub_ops -> delegate_id
            with conn.transaction(), conn.cursor() as cur:
                nested_vault_tok = register_group_acl(
                    cur,
                    company_id=cid,
                    group_id="space:nested_vault",
                    group_kind="space",
                    display_name="Nested Vault Space",
                )
                assert nested_vault_tok is not None
                register_group_acl(
                    cur,
                    company_id=cid,
                    group_id="team:sub_ops",
                    group_kind="team",
                    display_name="Sub Ops Team",
                )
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
                core_tok = int(cur.fetchone()[0])  # type: ignore[index]

            r_seed = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="htcp1:p1-2:seed",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=comp.final_commit_seq,
                    occurred_at=t_now,
                    tool_name="seed_p12",
                    is_measurable_act=False,
                    expected_versions={
                        "doc:core_secret": 0,
                        "doc:nested_secret": 0,
                        "doc:internal_keep": 0,
                    },
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:core_secret",
                            entity_type="document",
                            parent_entity_id="space:core_ops",
                            parent_title="Core Operations Space",
                            title="Core Ops Secret",
                            body_text="Secret from core_ops: ZETA_4242",
                            acl_tokens=tuple(sorted({appr_tok, core_tok})),
                            available_at=t_now,
                            metadata={"visibility": "group"},
                        ),
                        EntityWrite(
                            entity_id="doc:nested_secret",
                            entity_type="document",
                            parent_entity_id="space:nested_vault",
                            parent_title="Nested Vault Space",
                            title="Nested Vault Secret",
                            body_text="Secret from nested_vault: OMEGA_8888",
                            acl_tokens=tuple(sorted({appr_tok, nested_vault_tok})),
                            available_at=t_now,
                            metadata={"visibility": "group"},
                        ),
                        EntityWrite(
                            entity_id="doc:internal_keep",
                            entity_type="document",
                            title="Company Handbook",
                            body_text="General internal memo.",
                            acl_tokens=tuple(sorted({int_tok, appr_tok})),
                            available_at=t_now,
                            metadata={"visibility": "internal"},
                        ),
                    ),
                    group_membership_writes=(
                        GroupMembershipWrite(
                            group_id="team:sub_ops",
                            member_id=a.delegate_id,
                            member_kind="actor",
                            available_at=t_now,
                            is_active=True,
                        ),
                        GroupMembershipWrite(
                            group_id="space:nested_vault",
                            member_id="team:sub_ops",
                            member_kind="group",
                            available_at=t_now,
                            is_active=True,
                        ),
                    ),
                    events=(EventSpec("doc_published", ("doc:core_secret",), {}),),
                ),
            )
            base_seq = r_seed.commit_seq
            assert base_seq is not None

            # Seed actor_memories on both direct member (specialist) & nested member (delegate)
            record_actor_memory(
                conn,
                company_id=cid,
                actor_id=a.specialist_id,
                memory_kind="episodic",
                content_text="Secret from core_ops: ZETA_4242",
                observed_seq=base_seq,
                observed_at=t_now,
                source_entity_refs=("doc:core_secret",),
            )
            record_actor_memory(
                conn,
                company_id=cid,
                actor_id=a.delegate_id,
                memory_kind="episodic",
                content_text="Secret from nested_vault: OMEGA_8888",
                observed_seq=base_seq,
                observed_at=t_now,
                source_entity_refs=("doc:nested_secret",),
            )
            for actor_id in (a.specialist_id, a.delegate_id):
                record_actor_memory(
                    conn,
                    company_id=cid,
                    actor_id=actor_id,
                    memory_kind="episodic",
                    content_text="General internal handbook reminder",
                    observed_seq=base_seq,
                    observed_at=t_now,
                    source_entity_refs=("doc:internal_keep",),
                )

            base_hash_before = _fingerprint_base_company(conn, cid)

            # A. Direct actor removal via manage_group_membership inside br_direct
            br_direct = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=base_seq,
                branch_id="p12-direct",
                slot_id=0,
            )
            rec = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="p12:remove_direct",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    origin_kind="actor",
                    observed_seq=base_seq,
                    as_of=t_now + timedelta(minutes=1),
                    tool_name="manage_group_membership",
                    arguments={
                        "group_id": "space:core_ops",
                        "member": a.specialist_id,
                        "action": "remove",
                    },
                ),
                registry=registry,
                branch=br_direct,
            )
            assert rec.status == "committed" and rec.commit_seq is not None

            obs_after = observe(
                conn,
                company_id=cid,
                principal_id=a.specialist_id,
                snapshot_seq=rec.commit_seq,
                as_of=t_now + timedelta(minutes=1),
                branch=br_direct,
            )
            assert "doc:core_secret" not in {r.entity_id for r in obs_after.records}
            assert not any("ZETA_4242" in m.content_text for m in obs_after.memories)
            assert any("handbook" in m.content_text for m in obs_after.memories)

            # Historical slice BEFORE removal still sees the memory!
            obs_hist = observe(
                conn,
                company_id=cid,
                principal_id=a.specialist_id,
                snapshot_seq=base_seq,
                as_of=t_now,
                branch=br_direct,
            )
            assert any("ZETA_4242" in m.content_text for m in obs_hist.memories)

            # B. Nested subgroup removal inside br_nested invalidates delegate_id's secret memory!
            br_nested = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid,
                base_snapshot_seq=base_seq,
                branch_id="p12-nested",
                slot_id=1,
            )
            r_nested = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="p12:remove_nested_subgroup",
                    worker_epoch=1,
                    actor_id=a.approver_id,
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=base_seq,
                    occurred_at=t_now + timedelta(minutes=1),
                    tool_name="manage_group_membership",
                    group_membership_writes=(
                        GroupMembershipWrite(
                            group_id="space:nested_vault",
                            member_id="team:sub_ops",
                            member_kind="group",
                            available_at=t_now + timedelta(minutes=1),
                            is_active=False,
                        ),
                    ),
                    events=(EventSpec("group_membership_changed", ("space:nested_vault",), {}),),
                ),
                branch=br_nested,
            )
            assert r_nested.commit_seq is not None

            obs_del_after = observe(
                conn,
                company_id=cid,
                principal_id=a.delegate_id,
                snapshot_seq=r_nested.commit_seq,
                as_of=t_now + timedelta(minutes=1),
                branch=br_nested,
            )
            assert "doc:nested_secret" not in {r.entity_id for r in obs_del_after.records}
            assert not any("OMEGA_8888" in m.content_text for m in obs_del_after.memories)
            assert any("handbook" in m.content_text for m in obs_del_after.memories)

            # Base company 100% untouched (both actors still see ZETA_4242 memory in base)
            assert _fingerprint_base_company(conn, cid) == base_hash_before
            obs_base = observe(
                conn,
                company_id=cid,
                principal_id=a.specialist_id,
                snapshot_seq=base_seq,
                as_of=t_now + timedelta(minutes=1),
            )
            assert any("ZETA_4242" in m.content_text for m in obs_base.memories)
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)


def test_harden_p1_3_and_p2_2_released_branch_audit_block_cross_release_and_seq_guard(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-3 & P2-2: Released-branch audit block, cross-company release & snapshot_seq guards."""
    created_ids: list[uuid.UUID] = []
    cf = _conn_factory(db_cfg.pooled_dsn)
    registry = build_default_registry()
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comps = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="htcp1-p1-3-guards",
                    count=2,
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
            )
            comp_a, comp_b = comps[0], comps[1]
            created_ids.extend([comp_a.company_id, comp_b.company_id])
            cid_a, cid_b = comp_a.company_id, comp_b.company_id
            a = comp_a.anchors
            t_now = a.t_late

            br_victim = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid_a,
                base_snapshot_seq=comp_a.final_commit_seq,
                branch_id="p6-victim",
                slot_id=3,
            )

            # 1. Cross-company forged release_branch MUST raise and leave victim active!
            forged = BranchScope(
                base_company_id=cid_b,
                base_snapshot_seq=0,
                branch_id="p6-victim",
                slot_id=3,
            )
            with pytest.raises(CommandConflictError, match="owned by company"):
                OverlayStoreAdapter.release_branch(conn, forged)
            assert OverlayStoreAdapter.slot_stats(conn, 3).active_branches == 1

            # 2. P2-2: LocalEnvSession.reset() rejects mismatched anchor.snapshot_seq
            br_low = OverlayStoreAdapter.create_branch(
                conn,
                base_company_id=cid_a,
                base_snapshot_seq=1,
                branch_id="p4-low-seq",
                slot_id=4,
            )

        async def _check_session_guards() -> None:
            sess = LocalEnvSession(cf, registry=registry, record_shown_receipts=True)
            # anchor.snapshot_seq=comp_a.final_commit_seq (> branch seq=1) -> ValueError!
            with pytest.raises(ValueError, match="outside isolated branch"):
                await sess.reset(
                    TaskAnchor(cid_a, a.approver_id, comp_a.final_commit_seq, t_now, "train"),
                    branch=br_low,
                )
            # anchor.snapshot_seq=0 (< branch base_snapshot_seq=1) -> ValueError!
            with pytest.raises(ValueError, match="outside isolated branch"):
                await sess.reset(
                    TaskAnchor(cid_a, a.approver_id, 0, t_now, "train"),
                    branch=br_low,
                )

            # 3. Release br_victim -> MUST block execute_tool, reset(), and direct audit helpers!
            with cf() as c:
                OverlayStoreAdapter.release_branch(c, br_victim)

            with pytest.raises(CompanyNotWritableError, match="released"):
                await sess.reset(
                    TaskAnchor(cid_a, a.approver_id, comp_a.final_commit_seq, t_now, "train"),
                    branch=br_victim,
                )

            with cf() as c:
                with pytest.raises(CompanyNotWritableError, match="released"):
                    execute_tool(
                        c,
                        ToolCallRequest(
                            company_id=cid_a,
                            command_id="p3:bad_args_after_release",
                            worker_epoch=1,
                            actor_id=a.approver_id,
                            origin_kind="actor",
                            observed_seq=comp_a.final_commit_seq,
                            as_of=t_now,
                            tool_name="publish_document",
                            arguments={},  # invalid args -> previously wrote rejected ledger row!
                        ),
                        registry=registry,
                        branch=br_victim,
                    )
                with pytest.raises(CompanyNotWritableError, match="released"):
                    record_branch_rejected_action(
                        c,
                        company_id=cid_a,
                        command_id="p3:direct_rej",
                        actor_id=a.approver_id,
                        actor_kind="internal",
                        origin_kind="actor",
                        tool_name="publish_document",
                        occurred_at=t_now,
                        error_code="INVALID_ARGUMENTS",
                        payload_sha256="0" * 64,
                        is_measurable_act=True,
                        branch=br_victim,
                    )
                with pytest.raises(CompanyNotWritableError, match="released"):
                    record_branch_visibility_receipt(
                        c,
                        company_id=cid_a,
                        principal_id=a.approver_id,
                        entity_id=a.innocent_neighbor_id,
                        version=1,
                        receipt_kind="shown",
                        at_sim_time=t_now,
                        commit_seq=comp_a.final_commit_seq,
                        branch=br_victim,
                    )

                stats_s3 = OverlayStoreAdapter.slot_stats(c, 3)
                assert stats_s3.row_counts_by_table["branch_action_ledger"] == 0
                assert stats_s3.row_counts_by_table["branch_visibility_receipts"] == 0

        asyncio.run(_check_session_guards())
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            OverlayStoreAdapter.truncate_all_slots(conn, force=True)
        for cid in created_ids:
            company_purger(cid)
