"""Five-bucket Overlay Latency Breakdown Profiler & Host Disclosure Card (TC-31 / Plan 15 §2).

Measures exact ``P50 / P95 / P99`` latencies (ms) and sample counts ``N`` across the five
canonical online-RLVR environment buckets over an isolated ``UNLOGGED`` Overlay branch:
  1. ``reset_branch_ms``: ``OverlayStoreAdapter.create_branch()`` + ``LocalEnvSession.reset()``
  2. ``step_write_fast_ms``: constrained write with ``refresh_observation_on_write=False``
  3. ``step_write_full_refresh_ms``: constrained write with ``refresh_observation_on_write=True``
  4. ``step_search_bm25_ms``: Base ⊕ Overlay ``search_records`` BM25 retrieval
  5. ``verify_and_release_ms``: 3-leg ``SQLTaskVerifier.verify()`` + ``release_branch()``
     (plus separate ``truncate_slot_ms`` O(1) batch reclamation timing)

Explicitly prints host-environment disclosure (OS platform, Docker vs native hint, CPU, PG
version, pool size, entity density) and verifies zero residual rows, zero ``pg_class`` DDL
bloat, zero ``idle in transaction`` sessions, and byte-identical base company integrity.
"""

from __future__ import annotations

import asyncio
import os
import platform
import statistics
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg import sql
from psycopg_pool import ConnectionPool

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.hashing import canonical_sha256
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
class LatencyBucketStats:
    """Distribution summary (P50 / P95 / P99 / mean / N) for one benchmark bucket."""

    bucket_name: str
    sample_count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket_name": self.bucket_name,
            "sample_count": self.sample_count,
            "p50_ms": self.p50_ms,
            "p95_ms": self.p95_ms,
            "p99_ms": self.p99_ms,
            "mean_ms": self.mean_ms,
        }


@dataclass(frozen=True)
class HostDisclosure:
    """Mandatory honest host-environment disclosure (Plan 15 §2.2)."""

    os_platform: str
    python_version: str
    cpu_count: int
    pg_version: str
    pool_max_size: int
    entity_count: int
    entropy_profile: str
    concurrency: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_platform": self.os_platform,
            "python_version": self.python_version,
            "cpu_count": self.cpu_count,
            "pg_version": self.pg_version,
            "pool_max_size": self.pool_max_size,
            "entity_count": self.entity_count,
            "entropy_profile": self.entropy_profile,
            "concurrency": self.concurrency,
        }


@dataclass(frozen=True)
class OverlayBreakdownReport:
    """Five-bucket latency breakdown + integrity invariants + Markdown/JSON renderers."""

    host: HostDisclosure
    iterations: int
    reset_branch_ms: LatencyBucketStats
    step_write_fast_ms: LatencyBucketStats
    step_write_full_refresh_ms: LatencyBucketStats
    step_search_bm25_ms: LatencyBucketStats
    verify_and_release_ms: LatencyBucketStats
    truncate_slot_ms: float
    pg_class_delta: int
    base_company_unchanged: bool
    max_idle_in_txn: int
    final_overlay_rows: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host.to_dict(),
            "iterations": self.iterations,
            "buckets": {
                "reset_branch_ms": self.reset_branch_ms.to_dict(),
                "step_write_fast_ms": self.step_write_fast_ms.to_dict(),
                "step_write_full_refresh_ms": self.step_write_full_refresh_ms.to_dict(),
                "step_search_bm25_ms": self.step_search_bm25_ms.to_dict(),
                "verify_and_release_ms": self.verify_and_release_ms.to_dict(),
            },
            "truncate_slot_ms": self.truncate_slot_ms,
            "pg_class_delta": self.pg_class_delta,
            "base_company_unchanged": self.base_company_unchanged,
            "max_idle_in_txn": self.max_idle_in_txn,
            "final_overlay_rows": self.final_overlay_rows,
        }

    def render_markdown(self) -> str:
        h = self.host
        rows = [
            self.reset_branch_ms,
            self.step_write_fast_ms,
            self.step_write_full_refresh_ms,
            self.step_search_bm25_ms,
            self.verify_and_release_ms,
        ]
        lines = [
            "### Overlay Five-Bucket Latency Breakdown Card (TC-31 / Plan 15 §2)",
            "",
            f"- **Host**: `{h.os_platform}` | Python `{h.python_version}` | CPUs: `{h.cpu_count}`",
            f"- **Database**: `{h.pg_version}` | Pool max: `{h.pool_max_size}` | "
            f"Entities: `{h.entity_count}` (`{h.entropy_profile}`) | "
            f"Concurrency: `{h.concurrency}`",
            f"- **Integrity**: `pg_class_delta={self.pg_class_delta}`, "
            f"`base_company_unchanged={self.base_company_unchanged}`, "
            f"`max_idle_in_txn={self.max_idle_in_txn}`, "
            f"`final_overlay_rows={self.final_overlay_rows}`, "
            f"`truncate_slot_ms={self.truncate_slot_ms:.2f}`",
            "",
            "| Bucket | N | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for b in rows:
            lines.append(
                f"| `{b.bucket_name}` | {b.sample_count} | {b.p50_ms:.2f} | "
                f"{b.p95_ms:.2f} | {b.p99_ms:.2f} | {b.mean_ms:.2f} |"
            )
        return "\n".join(lines)


def summarize_latency_bucket(bucket_name: str, samples_ms: Sequence[float]) -> LatencyBucketStats:
    """Compute exact P50 / P95 / P99 / mean latency statistics for one bucket."""
    if not samples_ms:
        return LatencyBucketStats(bucket_name, 0, 0.0, 0.0, 0.0, 0.0)
    ordered = sorted(samples_ms)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = min(n - 1, max(0, int(p * n)))
        return round(ordered[idx], 2)

    return LatencyBucketStats(
        bucket_name=bucket_name,
        sample_count=n,
        p50_ms=round(statistics.median(ordered), 2),
        p95_ms=_pct(0.95),
        p99_ms=_pct(0.99),
        mean_ms=round(statistics.mean(ordered), 2),
    )


def _fingerprint_base(conn: psycopg.Connection[Any], company_id: uuid.UUID) -> str:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT current_commit_seq, lifecycle_state FROM companies WHERE company_id = %s",
            (company_id,),
        )
        comp = cur.fetchone()
        cur.execute(
            "SELECT entity_id, version, content_sha256 FROM entity_versions "
            "WHERE company_id = %s ORDER BY entity_id ASC, version ASC",
            (company_id,),
        )
        evs = cur.fetchall()
    conn.rollback()
    return canonical_sha256({"comp": comp, "evs": evs})


def _pg_meta_and_health(conn: psycopg.Connection[Any]) -> tuple[str, int, int]:
    with conn.cursor() as cur:
        cur.execute("SHOW server_version")
        pg_ver = str((cur.fetchone() or ("unknown",))[0])
        cur.execute(
            "SELECT COUNT(*)::int FROM pg_class WHERE relnamespace = 'public'::regnamespace"
        )
        pg_cls = int((cur.fetchone() or (0,))[0])
        cur.execute(
            "SELECT COUNT(*)::int FROM pg_stat_activity "
            "WHERE datname = current_database() AND state = 'idle in transaction'"
        )
        idle_cnt = int((cur.fetchone() or (0,))[0])
    conn.rollback()
    return pg_ver, pg_cls, idle_cnt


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


def run_overlay_breakdown_benchmark(
    dsn: str,
    *,
    admin_dsn: str,
    iterations: int = 12,
    pool_max_size: int = 8,
    high_entropy: bool = True,
) -> OverlayBreakdownReport:
    """Measure all 5 Overlay latency buckets over a high-entropy frozen company."""
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    registry = build_default_registry()
    verifier = SQLTaskVerifier()
    retriever = PgHybridRetriever(allow_cache_write=False)

    company_id: uuid.UUID | None = None
    entropy_prof = "rlvr_high_entropy" if high_entropy else "standard"
    with ConnectionPool(
        dsn,
        min_size=min(2, pool_max_size),
        max_size=pool_max_size,
        kwargs={"autocommit": False, "connect_timeout": 10},
        open=True,
    ) as pool:
        try:

            def _cf() -> AbstractContextManager[psycopg.Connection[Any]]:
                @contextmanager
                def _open() -> Iterator[psycopg.Connection[Any]]:
                    with pool.connection() as c:
                        yield c

                return _open()

            with pool.connection() as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
                comp = synthesize_light_companies(
                    conn,
                    ProceduralSynthesisConfig(
                        root_seed="tc31-breakdown-bench",
                        count=1,
                        split_tag="train",
                        lifecycle_state="finished",
                        entropy_profile="rlvr_high_entropy" if high_entropy else "standard",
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
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT COUNT(DISTINCT entity_id)::int FROM entity_versions "
                        "WHERE company_id = %s",
                        (company_id,),
                    )
                    entity_cnt = int((cur.fetchone() or (0,))[0])
                conn.rollback()
                base_hash_before = _fingerprint_base(conn, company_id)
                pg_ver, pg_cls_before, idle_before = _pg_meta_and_health(conn)

            anchor = TaskAnchor(
                company_id=comp.company_id,
                principal_id=comp.anchors.approver_id,
                snapshot_seq=comp.final_commit_seq,
                as_of=comp.anchors.t_late,
                split_tag="train",
            )
            doc_id = comp.anchors.temporal_entity_id
            search_kw = comp.anchors.temporal_topic

            reset_samples: list[float] = []
            fast_write_samples: list[float] = []
            full_write_samples: list[float] = []
            search_samples: list[float] = []
            verify_rel_samples: list[float] = []

            async def _run_all() -> None:
                for i in range(iterations):
                    slot_id = i % 8
                    bid = f"tc31-bd-{i}-{uuid.uuid4().hex[:8]}"
                    marker = f"BD-MARK-{i}"

                    # 1. reset_branch_ms
                    t0 = time.perf_counter()
                    with pool.connection() as conn:
                        branch = OverlayStoreAdapter.create_branch(
                            conn,
                            base_company_id=comp.company_id,
                            base_snapshot_seq=comp.final_commit_seq,
                            branch_id=bid,
                            slot_id=slot_id,
                        )
                    sess_fast = LocalEnvSession(
                        _cf,
                        registry=registry,
                        verifier=verifier,
                        max_steps=10,
                        enable_retrieval_tools=True,
                        retriever=retriever,
                        refresh_observation_on_write=False,
                        session_id=f"{bid}-fast",
                    )
                    await sess_fast.reset(anchor, branch=branch, step_mode="frozen_company")
                    reset_samples.append((time.perf_counter() - t0) * 1000.0)

                    # 2. step_write_fast_ms (refresh_observation_on_write=False)
                    t0 = time.perf_counter()
                    r_fast = await sess_fast.step(
                        ActionProposal.tool_call(
                            "publish_document",
                            {
                                "entity_id": doc_id,
                                "title": f"Fast Update {marker}",
                                "body": f"Fast training mode write {marker}.",
                                "visibility": "internal",
                            },
                        )
                    )
                    fast_write_samples.append((time.perf_counter() - t0) * 1000.0)
                    if r_fast.receipt is None or r_fast.receipt.status != "committed":
                        raise RuntimeError(f"Fast write failed: {r_fast.receipt}")

                    # 3. step_search_bm25_ms inside Base ⊕ Overlay branch
                    t0 = time.perf_counter()
                    r_srch = await sess_fast.step(
                        ActionProposal.tool_call(
                            "search_records",
                            {"query_text": search_kw, "limit": 10, "enable_vector": False},
                        )
                    )
                    search_samples.append((time.perf_counter() - t0) * 1000.0)
                    if r_srch.receipt is None or r_srch.receipt.status != "committed":
                        raise RuntimeError(f"Branch BM25 search failed: {r_srch.receipt}")

                    await sess_fast.step(
                        ActionProposal.final_response(f"Updated {doc_id} ({marker}).")
                    )

                    # 4. verify_and_release_ms
                    contract = TaskContract(
                        task_id=f"tc31:bd:{i}",
                        task_kind="constrained_write",
                        anchor=anchor,
                        core_intent="Update document in isolated branch.",
                        prompt=f"Update {doc_id} with {marker}.",
                        allowed_write_entity_ids=(doc_id,),
                        allowed_write_tool_names=("publish_document",),
                        expected_outcome_spec={
                            "expected_entity_body_contains": {doc_id: [marker]},
                        },
                    )
                    t0 = time.perf_counter()
                    ver = await sess_fast.verify(contract)
                    if not ver.overall_passed:
                        raise RuntimeError(f"Breakdown verify failed: {ver.checks}")
                    await sess_fast.release()
                    with pool.connection() as conn:
                        OverlayStoreAdapter.release_branch(conn, branch)
                    verify_rel_samples.append((time.perf_counter() - t0) * 1000.0)

                    # 5. step_write_full_refresh_ms (refresh_observation_on_write=True)
                    bid_full = f"tc31-bdf-{i}-{uuid.uuid4().hex[:8]}"
                    with pool.connection() as conn:
                        br_full = OverlayStoreAdapter.create_branch(
                            conn,
                            base_company_id=comp.company_id,
                            base_snapshot_seq=comp.final_commit_seq,
                            branch_id=bid_full,
                            slot_id=slot_id,
                        )
                    sess_full = LocalEnvSession(
                        _cf,
                        registry=registry,
                        verifier=verifier,
                        max_steps=6,
                        refresh_observation_on_write=True,
                        session_id=f"{bid_full}-full",
                    )
                    await sess_full.reset(anchor, branch=br_full, step_mode="frozen_company")
                    t0 = time.perf_counter()
                    r_full = await sess_full.step(
                        ActionProposal.tool_call(
                            "publish_document",
                            {
                                "entity_id": doc_id,
                                "title": f"Full Refresh {marker}",
                                "body": f"Full refresh write {marker}.",
                                "visibility": "internal",
                            },
                        )
                    )
                    full_write_samples.append((time.perf_counter() - t0) * 1000.0)
                    if r_full.receipt is None or r_full.receipt.status != "committed":
                        raise RuntimeError(f"Full refresh write failed: {r_full.receipt}")
                    await sess_full.release()
                    with pool.connection() as conn:
                        OverlayStoreAdapter.release_branch(conn, br_full)

            asyncio.run(_run_all())

            t_tr = time.perf_counter()
            with pool.connection() as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            trunc_ms = round((time.perf_counter() - t_tr) * 1000.0, 2)

            with pool.connection() as conn:
                base_hash_after = _fingerprint_base(conn, company_id)
                _, pg_cls_after, idle_after = _pg_meta_and_health(conn)
                final_rows = OverlayStoreAdapter.total_overlay_rows(conn)

            host = HostDisclosure(
                os_platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
                python_version=platform.python_version(),
                cpu_count=os.cpu_count() or 1,
                pg_version=pg_ver,
                pool_max_size=pool_max_size,
                entity_count=entity_cnt,
                entropy_profile=entropy_prof,
                concurrency=1,
            )
            return OverlayBreakdownReport(
                host=host,
                iterations=iterations,
                reset_branch_ms=summarize_latency_bucket("reset_branch_ms", reset_samples),
                step_write_fast_ms=summarize_latency_bucket(
                    "step_write_fast_ms", fast_write_samples
                ),
                step_write_full_refresh_ms=summarize_latency_bucket(
                    "step_write_full_refresh_ms", full_write_samples
                ),
                step_search_bm25_ms=summarize_latency_bucket("step_search_bm25_ms", search_samples),
                verify_and_release_ms=summarize_latency_bucket(
                    "verify_and_release_ms", verify_rel_samples
                ),
                truncate_slot_ms=trunc_ms,
                pg_class_delta=pg_cls_after - pg_cls_before,
                base_company_unchanged=(base_hash_before == base_hash_after),
                max_idle_in_txn=max(idle_before, idle_after),
                final_overlay_rows=final_rows,
            )
        finally:
            with pool.connection() as conn:
                OverlayStoreAdapter.truncate_all_slots(conn, force=True)
            if company_id is not None:
                _purge_company(admin_dsn, company_id)


__all__ = [
    "HostDisclosure",
    "LatencyBucketStats",
    "OverlayBreakdownReport",
    "run_overlay_breakdown_benchmark",
    "summarize_latency_bucket",
]
