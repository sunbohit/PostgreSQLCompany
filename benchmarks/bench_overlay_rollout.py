"""Pooled ``UNLOGGED`` Overlay 64-Concurrent Rollout Benchmark (TC-P1 Acceptance #3).

Executes ``rounds`` consecutive batches (default: 5) of ``concurrency`` parallel isolated
rollouts (default: 64) against ONE shared frozen base company over PgBouncer, verifying:
  1. Competing same-document writes, competing same-room bookings, hybrid retrieval &
     triple ``SQLTaskVerifier`` verification succeed with 100% pass rate & zero cross-pollution;
  2. Per-step environment latency stays well below the ``< 50 ms`` SLA;
  3. Zero ``idle in transaction`` sessions in ``pg_stat_activity``;
  4. Zero ``pg_class`` catalog bloat (``pg_class_delta == 0`` — zero per-rollout DDL);
  5. Frozen base company stays 100% byte-identical;
  6. Physical slot tables drop to 0 rows after O(1) batch ``truncate_slot()``.

Usage:
    python benchmarks/bench_overlay_rollout.py
    python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql
from psycopg_pool import ConnectionPool

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters import (
    OverlayStoreAdapter,
    ProceduralSynthesisConfig,
    synthesize_light_companies,
)
from pgcompany.evaluation.sql_verifier import SQLTaskVerifier
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever

DEFAULT_DSN = "postgresql://pgcompany_app:pgcompany_app_dev@127.0.0.1:6432/pgcompany"
DEFAULT_ADMIN_DSN = "postgresql://pgcompany_admin:pgcompany_admin_dev@127.0.0.1:5432/pgcompany"

_CLEANUP_TABLES: tuple[str, ...] = (
    "visibility_receipts",
    "search_chunks",
    "company_index_watermarks",
    "actor_memories",
    "action_ledger",
    "outbox",
    "command_receipts",
    "events",
    "sim_event_queue",
    "resource_reservations",
    "obligations",
    "entity_edges",
    "entity_versions",
    "group_memberships",
    "principal_token_sets",
    "org_groups",
    "acl_token_dict",
    "actors",
    "company_snapshots",
    "control_interventions",
    "companies",
)


@dataclass(frozen=True)
class RoundBenchMetrics:
    round_index: int
    slot_id: int
    concurrency: int
    passed_rollouts: int
    total_steps: int
    step_exec_p50_ms: float
    step_exec_p95_ms: float
    step_exec_mean_ms: float
    step_wall_p50_ms: float
    amortized_ms_per_step: float
    throughput_steps_per_sec: float
    truncate_ms: float
    wall_seconds: float
    residual_slot_rows: int
    idle_in_txn_after_round: int


@dataclass(frozen=True)
class OverlayBenchmarkReport:
    rounds: int
    concurrency: int
    total_rollouts: int
    passed_rollouts: int
    warm_single_step_p50_ms: float
    overall_step_exec_p50_ms: float
    overall_step_exec_p95_ms: float
    overall_step_exec_mean_ms: float
    overall_step_wall_p50_ms: float
    overall_amortized_ms_per_step: float
    overall_throughput_steps_per_sec: float
    max_truncate_ms: float
    pg_class_before: int
    pg_class_after: int
    pg_class_delta: int
    base_company_unchanged: bool
    max_idle_in_txn: int
    final_overlay_rows: int
    round_metrics: tuple[RoundBenchMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "concurrency": self.concurrency,
            "total_rollouts": self.total_rollouts,
            "passed_rollouts": self.passed_rollouts,
            "warm_single_step_p50_ms": self.warm_single_step_p50_ms,
            "overall_step_exec_p50_ms": self.overall_step_exec_p50_ms,
            "overall_step_exec_p95_ms": self.overall_step_exec_p95_ms,
            "overall_step_exec_mean_ms": self.overall_step_exec_mean_ms,
            "overall_step_wall_p50_ms": self.overall_step_wall_p50_ms,
            "overall_amortized_ms_per_step": self.overall_amortized_ms_per_step,
            "overall_throughput_steps_per_sec": self.overall_throughput_steps_per_sec,
            "max_truncate_ms": self.max_truncate_ms,
            "pg_class_before": self.pg_class_before,
            "pg_class_after": self.pg_class_after,
            "pg_class_delta": self.pg_class_delta,
            "base_company_unchanged": self.base_company_unchanged,
            "max_idle_in_txn": self.max_idle_in_txn,
            "final_overlay_rows": self.final_overlay_rows,
            "round_metrics": [
                {
                    "round_index": rm.round_index,
                    "slot_id": rm.slot_id,
                    "passed_rollouts": rm.passed_rollouts,
                    "step_exec_p50_ms": rm.step_exec_p50_ms,
                    "step_exec_p95_ms": rm.step_exec_p95_ms,
                    "step_wall_p50_ms": rm.step_wall_p50_ms,
                    "amortized_ms_per_step": rm.amortized_ms_per_step,
                    "throughput_steps_per_sec": rm.throughput_steps_per_sec,
                    "truncate_ms": rm.truncate_ms,
                    "wall_seconds": rm.wall_seconds,
                    "residual_slot_rows": rm.residual_slot_rows,
                }
                for rm in self.round_metrics
            ],
        }


def _fingerprint_base_company(conn: psycopg.Connection[Any], company_id: uuid.UUID) -> str:
    """Compute canonical SHA-256 fingerprint across all authoritative base tables."""
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        cur.execute(
            "SELECT current_commit_seq, lifecycle_state FROM companies WHERE company_id = %s",
            (company_id,),
        )
        comp_row = cur.fetchone()
        cur.execute(
            """
            SELECT entity_id, version, content_sha256, is_deleted, acl_tokens
              FROM entity_versions WHERE company_id = %s
             ORDER BY entity_id ASC, version ASC
            """,
            (company_id,),
        )
        ev_rows = [list(r) for r in cur.fetchall()]
        cur.execute(
            """
            SELECT obligation_id, state, witness_commit_seq
              FROM obligations WHERE company_id = %s
             ORDER BY obligation_id ASC
            """,
            (company_id,),
        )
        ob_rows = [list(r) for r in cur.fetchall()]
        cur.execute(
            """
            SELECT reservation_id::text, resource_id, is_active, cancelled_commit_seq
              FROM resource_reservations WHERE company_id = %s
             ORDER BY reservation_id ASC
            """,
            (company_id,),
        )
        res_rows = [list(r) for r in cur.fetchall()]
        cur.execute("SELECT COUNT(*)::int FROM action_ledger WHERE company_id = %s", (company_id,))
        al_row = cur.fetchone()
        cur.execute("SELECT COUNT(*)::int FROM events WHERE company_id = %s", (company_id,))
        ev_cnt = cur.fetchone()
    return canonical_sha256(
        {
            "company": list(comp_row) if comp_row else None,
            "entity_versions": ev_rows,
            "obligations": ob_rows,
            "reservations": res_rows,
            "action_ledger_count": int(al_row[0]) if al_row else 0,
            "events_count": int(ev_cnt[0]) if ev_cnt else 0,
        }
    )


def _count_pg_class_and_idle_in_txn(conn: psycopg.Connection[Any]) -> tuple[int, int]:
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("SET LOCAL TRANSACTION READ ONLY")
        cur.execute(
            """
            SELECT COUNT(*)::int
              FROM pg_class c
              JOIN pg_namespace n ON n.oid = c.relnamespace
             WHERE n.nspname = 'public'
            """
        )
        cls_row = cur.fetchone()
        cur.execute(
            """
            SELECT COUNT(*)::int
              FROM pg_stat_activity
             WHERE datname = current_database()
               AND pid <> pg_backend_pid()
               AND state = 'idle in transaction'
            """
        )
        idle_row = cur.fetchone()
    return (
        int(cls_row[0]) if cls_row else 0,
        int(idle_row[0]) if idle_row else 0,
    )


def _purge_company(admin_dsn: str, company_id: uuid.UUID) -> None:
    with (
        psycopg.connect(admin_dsn, connect_timeout=10, autocommit=False) as conn,
        conn.transaction(),
        conn.cursor() as cur,
    ):
        cur.execute("SET LOCAL session_replication_role = 'replica'")
        for tbl in _CLEANUP_TABLES:
            cur.execute(
                sql.SQL("DELETE FROM {} WHERE company_id = %s").format(sql.Identifier(tbl)),
                (company_id,),
            )


def _run_one_rollout(
    pool: ConnectionPool,
    *,
    branch: BranchScope,
    rollout_idx: int,
    anchor: TaskAnchor,
    req_id: str,
    shared_doc_id: str,
    as_of: datetime,
    registry: Any,
    verifier: SQLTaskVerifier,
    retriever: PgHybridRetriever,
) -> tuple[bool, list[float], list[float]]:
    """Run one isolated rollout (read + competing write + competing room + search + verify).

    Returns ``(passed, exec_latencies_ms, wall_latencies_ms)`` where ``exec_latencies_ms``
    measures pure environment/PG step execution time (excluding client-side connection-pool
    queue wait) and ``wall_latencies_ms`` includes full pool-queueing wait.
    """
    last_pool_wait_ms = [0.0]

    @contextmanager
    def _pool_conn() -> Iterator[psycopg.Connection[Any]]:
        t_wait = time.perf_counter()
        with pool.connection() as conn:
            last_pool_wait_ms[0] += (time.perf_counter() - t_wait) * 1000.0
            yield conn

    cf: Callable[[], AbstractContextManager[psycopg.Connection[Any]]] = _pool_conn
    unique_marker = f"BRANCH_MARKER_{branch.slot_id}_{rollout_idx:04d}"
    meeting_id = f"mtg:room_race_{rollout_idx:04d}"
    exec_latencies_ms: list[float] = []
    wall_latencies_ms: list[float] = []

    contract = TaskContract(
        task_id=f"bench:r{rollout_idx:04d}",
        task_kind="constrained_write",
        anchor=anchor,
        core_intent="Approve pending request, update shared doc, and book room in isolated branch.",
        prompt=f"Approve {req_id}, tag {shared_doc_id} with {unique_marker}, and book room:alpha.",
        allowed_write_entity_ids=(req_id, shared_doc_id, meeting_id),
        allowed_write_tool_names=("approve_request", "publish_document", "schedule_meeting"),
        allowed_write_resource_ids=("room:alpha", anchor.principal_id),
        valid_evidence_sets=((req_id,),),
        expected_outcome_spec={
            "expected_entity_metadata": {req_id: {"status": "approved"}},
            "expected_entity_body_contains": {shared_doc_id: [unique_marker]},
            "expected_reservations": [{"resource_id": "room:alpha", "is_active": True}],
            "require_valid_evidence_citation": True,
        },
    )

    def _record_step(t_start: float) -> None:
        wall = (time.perf_counter() - t_start) * 1000.0
        wall_latencies_ms.append(wall)
        exec_latencies_ms.append(max(0.0, wall - last_pool_wait_ms[0]))

    async def _episode() -> bool:
        sess = LocalEnvSession(
            cf,
            registry=registry,
            verifier=verifier,
            max_steps=10,
            refresh_observation_on_write=False,
        )
        try:
            await sess.reset(anchor, branch=branch, step_mode="frozen_company")

            # Step 1: Read pending approval request
            last_pool_wait_ms[0] = 0.0
            t0 = time.perf_counter()
            s1 = await sess.step(ActionProposal.tool_call("read_record", {"entity_id": req_id}))
            _record_step(t0)
            if s1.receipt is None or s1.receipt.status != "committed":
                return False

            # Step 2: Approve the SAME request concurrently across all 64 branches
            last_pool_wait_ms[0] = 0.0
            t0 = time.perf_counter()
            s2 = await sess.step(
                ActionProposal.tool_call(
                    "approve_request",
                    {
                        "request_entity_id": req_id,
                        "decision": "approved",
                        "note": f"Approved in {unique_marker}",
                    },
                )
            )
            _record_step(t0)
            if s2.receipt is None or s2.receipt.status != "committed":
                return False

            # Step 3: Edit the SAME base document concurrently with branch-unique marker
            last_pool_wait_ms[0] = 0.0
            t0 = time.perf_counter()
            s3 = await sess.step(
                ActionProposal.tool_call(
                    "publish_document",
                    {
                        "entity_id": shared_doc_id,
                        "title": f"Handbook {unique_marker}",
                        "body": f"Isolated branch edit containing {unique_marker}.",
                        "visibility": "internal",
                    },
                )
            )
            _record_step(t0)
            if s3.receipt is None or s3.receipt.status != "committed":
                return False

            # Step 4: Compete for the EXACT SAME exclusive room window [as_of+1h, as_of+2h)
            last_pool_wait_ms[0] = 0.0
            t0 = time.perf_counter()
            s4 = await sess.step(
                ActionProposal.tool_call(
                    "schedule_meeting",
                    {
                        "meeting_id": meeting_id,
                        "title": f"Review {unique_marker}",
                        "start_at": (as_of + timedelta(hours=1)).isoformat(),
                        "end_at": (as_of + timedelta(hours=2)).isoformat(),
                        "attendees": [anchor.principal_id],
                        "room_id": "room:alpha",
                    },
                )
            )
            _record_step(t0)
            if s4.receipt is None or s4.receipt.status not in ("committed", "scheduled"):
                return False

            # Step 5: Verify hybrid retrieval sees ONLY this branch's unique marker
            last_pool_wait_ms[0] = 0.0
            t0 = time.perf_counter()
            with cf() as conn:
                hits = retriever.search(
                    conn,
                    RetrievalQuery(
                        company_id=anchor.company_id,
                        principal_id=anchor.principal_id,
                        snapshot_seq=sess.snapshot_state().current_seq,
                        as_of=as_of,
                        query_text=unique_marker,
                        limit=5,
                        enable_vector=False,
                        branch=branch,
                    ),
                )
            _record_step(t0)
            if not any(h.entity_id == shared_doc_id for h in hits.hits):
                return False

            await sess.step(ActionProposal.final_response(f"Done ({unique_marker})."))
            ver = await sess.verify(contract)
            return ver.overall_passed
        finally:
            await sess.release()

    return asyncio.run(_episode()), exec_latencies_ms, wall_latencies_ms


def run_overlay_rollout_benchmark(
    dsn: str,
    *,
    admin_dsn: str = DEFAULT_ADMIN_DSN,
    rounds: int = 5,
    concurrency: int = 64,
    pool_max_size: int = 24,
) -> OverlayBenchmarkReport:
    """Execute ``rounds`` x ``concurrency`` parallel UNLOGGED overlay rollouts & collect metrics."""
    registry = build_default_registry()
    verifier = SQLTaskVerifier()
    retriever = PgHybridRetriever(allow_cache_write=False)

    company_id: uuid.UUID | None = None
    with ConnectionPool(
        dsn,
        min_size=min(4, pool_max_size),
        max_size=pool_max_size,
        kwargs={"autocommit": False, "connect_timeout": 10},
        open=True,
    ) as pool:
        try:
            with pool.connection() as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
                comp = synthesize_light_companies(
                    conn,
                    ProceduralSynthesisConfig(
                        root_seed="tcp1-overlay-bench",
                        count=1,
                        split_tag="train",
                        lifecycle_state="finished",  # Frozen immutable base company!
                        bounds=SamplingBounds(
                            internal_size_range=(6, 6),
                            hierarchy_depth_range=(2, 2),
                            external_count_range=(1, 1),
                            visibility_postures=("strict",),
                            domain_packs=("knowledge_collab",),
                        ),
                    ),
                )[0]
                company_id = comp.company_id
                base_hash_before = _fingerprint_base_company(conn, company_id)
                pg_class_before, _ = _count_pg_class_and_idle_in_txn(conn)

            anchor = TaskAnchor(
                company_id=comp.company_id,
                principal_id=comp.anchors.approver_id,
                snapshot_seq=comp.final_commit_seq,
                as_of=comp.anchors.t_late,
                split_tag="train",
            )

            # Warm single-rollout latency probe (uncontended per-step latency on isolated slot 7)
            with pool.connection() as conn:
                warm_br = OverlayStoreAdapter.create_branch(
                    conn,
                    base_company_id=comp.company_id,
                    base_snapshot_seq=comp.final_commit_seq,
                    branch_id="warm-single-probe",
                    slot_id=7,
                )
            warm_ok, warm_exec_lats, _warm_wall = _run_one_rollout(
                pool,
                branch=warm_br,
                rollout_idx=9999,
                anchor=anchor,
                req_id=comp.anchors.write_target_entity_id,
                shared_doc_id=comp.anchors.innocent_neighbor_id,
                as_of=comp.anchors.t_late,
                registry=registry,
                verifier=verifier,
                retriever=retriever,
            )
            if not warm_ok:
                raise RuntimeError("Warm single-rollout probe failed")
            warm_single_p50 = round(statistics.median(warm_exec_lats), 2) if warm_exec_lats else 0.0
            with pool.connection() as conn:
                OverlayStoreAdapter.truncate_slot(conn, 7, force=True)

            all_exec_latencies: list[float] = []
            all_wall_latencies: list[float] = []
            total_wall_seconds = 0.0
            round_metrics: list[RoundBenchMetrics] = []
            max_idle = 0

            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                for r_idx in range(rounds):
                    slot_id = r_idx % 8
                    t_round = time.perf_counter()
                    with pool.connection() as conn:
                        branches = OverlayStoreAdapter.create_batch_branches(
                            conn,
                            base_company_id=comp.company_id,
                            base_snapshot_seq=comp.final_commit_seq,
                            count=concurrency,
                            slot_id=slot_id,
                            prefix=f"r{r_idx}",
                        )

                    futs = [
                        executor.submit(
                            _run_one_rollout,
                            pool,
                            branch=br,
                            rollout_idx=i,
                            anchor=anchor,
                            req_id=comp.anchors.write_target_entity_id,
                            shared_doc_id=comp.anchors.innocent_neighbor_id,
                            as_of=comp.anchors.t_late,
                            registry=registry,
                            verifier=verifier,
                            retriever=retriever,
                        )
                        for i, br in enumerate(branches)
                    ]
                    passed = 0
                    round_exec: list[float] = []
                    round_wall: list[float] = []
                    for f in futs:
                        ok, exec_lats, wall_lats = f.result()
                        if ok:
                            passed += 1
                        round_exec.extend(exec_lats)
                        round_wall.extend(wall_lats)
                    all_exec_latencies.extend(round_exec)
                    all_wall_latencies.extend(round_wall)

                    t_trunc = time.perf_counter()
                    with pool.connection() as conn:
                        OverlayStoreAdapter.truncate_slot(conn, slot_id, force=True)
                        trunc_ms = (time.perf_counter() - t_trunc) * 1000.0
                        stats = OverlayStoreAdapter.slot_stats(conn, slot_id)
                        _, idle_cnt = _count_pg_class_and_idle_in_txn(conn)
                    max_idle = max(max_idle, idle_cnt)

                    round_wall_s = time.perf_counter() - t_round
                    total_wall_seconds += round_wall_s
                    sorted_exec = sorted(round_exec)
                    p50_exec = statistics.median(sorted_exec) if sorted_exec else 0.0
                    p95_idx = min(len(sorted_exec) - 1, int(0.95 * len(sorted_exec)))
                    p95_exec = sorted_exec[p95_idx] if sorted_exec else 0.0
                    p50_wall = statistics.median(round_wall) if round_wall else 0.0
                    step_cnt = len(round_exec)
                    amort = (round_wall_s * 1000.0 / step_cnt) if step_cnt else 0.0
                    tput = (step_cnt / round_wall_s) if round_wall_s > 0 else 0.0
                    round_metrics.append(
                        RoundBenchMetrics(
                            round_index=r_idx,
                            slot_id=slot_id,
                            concurrency=concurrency,
                            passed_rollouts=passed,
                            total_steps=step_cnt,
                            step_exec_p50_ms=round(p50_exec, 2),
                            step_exec_p95_ms=round(p95_exec, 2),
                            step_exec_mean_ms=round(statistics.mean(sorted_exec), 2)
                            if sorted_exec
                            else 0.0,
                            step_wall_p50_ms=round(p50_wall, 2),
                            amortized_ms_per_step=round(amort, 2),
                            throughput_steps_per_sec=round(tput, 1),
                            truncate_ms=round(trunc_ms, 2),
                            wall_seconds=round(round_wall_s, 3),
                            residual_slot_rows=stats.total_rows,
                            idle_in_txn_after_round=idle_cnt,
                        )
                    )

            with pool.connection() as conn:
                base_hash_after = _fingerprint_base_company(conn, company_id)
                pg_class_after, idle_final = _count_pg_class_and_idle_in_txn(conn)
                final_rows = OverlayStoreAdapter.total_overlay_rows(conn)
            max_idle = max(max_idle, idle_final)

            all_sorted_exec = sorted(all_exec_latencies)
            ov_p50 = statistics.median(all_sorted_exec) if all_sorted_exec else 0.0
            ov_p95 = (
                all_sorted_exec[min(len(all_sorted_exec) - 1, int(0.95 * len(all_sorted_exec)))]
                if all_sorted_exec
                else 0.0
            )
            ov_wall_p50 = statistics.median(all_wall_latencies) if all_wall_latencies else 0.0
            total_steps = len(all_sorted_exec)
            ov_amort = (total_wall_seconds * 1000.0 / total_steps) if total_steps else 0.0
            ov_tput = (total_steps / total_wall_seconds) if total_wall_seconds > 0 else 0.0
            return OverlayBenchmarkReport(
                rounds=rounds,
                concurrency=concurrency,
                total_rollouts=rounds * concurrency,
                passed_rollouts=sum(rm.passed_rollouts for rm in round_metrics),
                warm_single_step_p50_ms=warm_single_p50,
                overall_step_exec_p50_ms=round(ov_p50, 2),
                overall_step_exec_p95_ms=round(ov_p95, 2),
                overall_step_exec_mean_ms=round(statistics.mean(all_sorted_exec), 2)
                if all_sorted_exec
                else 0.0,
                overall_step_wall_p50_ms=round(ov_wall_p50, 2),
                overall_amortized_ms_per_step=round(ov_amort, 2),
                overall_throughput_steps_per_sec=round(ov_tput, 1),
                max_truncate_ms=max((rm.truncate_ms for rm in round_metrics), default=0.0),
                pg_class_before=pg_class_before,
                pg_class_after=pg_class_after,
                pg_class_delta=pg_class_after - pg_class_before,
                base_company_unchanged=(base_hash_before == base_hash_after),
                max_idle_in_txn=max_idle,
                final_overlay_rows=final_rows,
                round_metrics=tuple(round_metrics),
            )
        finally:
            with pool.connection() as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            if company_id is not None:
                _purge_company(admin_dsn, company_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TC-P1/TC-31 UNLOGGED Overlay Rollout Benchmark")
    parser.add_argument("--dsn", default=os.environ.get("PGCOMPANY_POOLED_DSN", DEFAULT_DSN))
    parser.add_argument(
        "--admin-dsn", default=os.environ.get("PGCOMPANY_DIRECT_DSN", DEFAULT_ADMIN_DSN)
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--pool-max-size", type=int, default=24)
    parser.add_argument("--breakdown", action="store_true", help="Run 5-bucket latency profiler")
    parser.add_argument("--breakdown-iterations", type=int, default=12)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.breakdown:
        repo_root = str(Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from benchmarks._overlay_breakdown import run_overlay_breakdown_benchmark

        bd = run_overlay_breakdown_benchmark(
            args.dsn,
            admin_dsn=args.admin_dsn,
            iterations=args.breakdown_iterations,
            pool_max_size=min(args.pool_max_size, 8),
        )
        md = bd.render_markdown()
        print(md)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(bd.to_dict(), indent=2), encoding="utf-8")
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8")
        ok_bd = (
            bd.pg_class_delta == 0
            and bd.base_company_unchanged
            and bd.max_idle_in_txn == 0
            and bd.final_overlay_rows == 0
        )
        return 0 if ok_bd else 1

    rep = run_overlay_rollout_benchmark(
        args.dsn,
        admin_dsn=args.admin_dsn,
        rounds=args.rounds,
        concurrency=args.concurrency,
        pool_max_size=args.pool_max_size,
    )
    print("=== TC-P1 Pooled UNLOGGED Overlay Concurrent Rollout Benchmark ===")
    print(f"Rollouts Passed        : {rep.passed_rollouts} / {rep.total_rollouts}")
    print(f"Uncontended Step p50   : {rep.warm_single_step_p50_ms:.2f} ms")
    print(
        f"64x Burst Exec Latency : p50={rep.overall_step_exec_p50_ms:.2f} ms, "
        f"mean={rep.overall_step_exec_mean_ms:.2f} ms, p95={rep.overall_step_exec_p95_ms:.2f} ms"
    )
    print(
        f"Burst Throughput       : {rep.overall_throughput_steps_per_sec:.1f} steps/s "
        f"(amortized {rep.overall_amortized_ms_per_step:.2f} ms/step, "
        f"zero-think queue p50={rep.overall_step_wall_p50_ms:.2f} ms)"
    )
    print(f"Max Slot TRUNCATE      : {rep.max_truncate_ms:.2f} ms")
    print(
        f"pg_class Delta (DDL=0) : {rep.pg_class_delta} "
        f"({rep.pg_class_before} -> {rep.pg_class_after})"
    )
    print(f"Base Company Unchanged : {rep.base_company_unchanged}")
    print(f"Max idle-in-txn        : {rep.max_idle_in_txn}")
    print(f"Final Overlay Rows     : {rep.final_overlay_rows}")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")

    ok = (
        rep.passed_rollouts == rep.total_rollouts
        and rep.warm_single_step_p50_ms < 50.0
        and rep.overall_amortized_ms_per_step < 50.0
        and rep.pg_class_delta == 0
        and rep.base_company_unchanged
        and rep.max_idle_in_txn == 0
        and rep.final_overlay_rows == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
