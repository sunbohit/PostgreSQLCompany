"""PostgreSQLCompany 2-Minute Open-Source Quickstart (TC-P0 / ``pgcompany[core]``).

Requires ONLY ``pgcompany[core]`` + a single PostgreSQL 17 container (zero Path B platform,
zero LLM HTTP SDK, zero GPU). Completes end-to-end in seconds:
  1. Verifies PostgreSQL 17 connectivity & core schema readiness;
  2. Seeds a realistic 4-person company with nested ACLs, version evolution & a pending approval;
  3. Demonstrates in-DB bitemporal ACL-enforced hybrid retrieval (``PgHybridRetriever``);
  4. Runs a constrained read-then-write episode via unified ``LocalEnvSession``;
  5. Verifies outcome, zero collateral damage & 100% mutation kill rate via ``SQLTaskVerifier``.

Usage:
    python examples/quickstart_2min.py
    python examples/quickstart_2min.py --dsn postgresql://pgcompany:pgcompany@127.0.0.1:6432/pgcompany
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import psycopg
from psycopg import sql

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
)
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.evaluation.calibration import run_verifier_mutation_calibration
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
from pgcompany.store.snapshot_fork import create_logical_snapshot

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


def _cleanup_company(dsn: str, admin_dsn: str | None, company_id: uuid.UUID) -> None:
    if admin_dsn:
        try:
            with (
                psycopg.connect(admin_dsn, connect_timeout=5, autocommit=False) as aconn,
                aconn.transaction(),
                aconn.cursor() as cur,
            ):
                cur.execute("SET LOCAL session_replication_role = 'replica'")
                for tbl in _CLEANUP_TABLES:
                    cur.execute(
                        sql.SQL("DELETE FROM {} WHERE company_id = %s").format(sql.Identifier(tbl)),
                        (company_id,),
                    )
            return
        except psycopg.Error:
            pass
    with (
        psycopg.connect(dsn, connect_timeout=5, autocommit=False) as conn,
        conn.transaction(),
        conn.cursor() as cur,
    ):
        cur.execute(
            "UPDATE companies SET lifecycle_state = 'archived' WHERE company_id = %s",
            (company_id,),
        )


def _make_conn_factory(dsn: str) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    @contextmanager
    def _open() -> Iterator[psycopg.Connection[Any]]:
        with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
            yield conn

    return _open


def _seed_quickstart_company(
    conn: psycopg.Connection[Any],
) -> tuple[uuid.UUID, int, datetime]:
    company_id = uuid.uuid4()
    t0 = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=1)

    with conn.transaction(), conn.cursor() as cur:
        bootstrap_repo.insert_company_row(
            cur,
            company_id=company_id,
            org_name="Quickstart Advisory LLC",
            domain_pack="knowledge_collab",
            domain_pack_ver="0.1.0",
            lifecycle_state="running",
            sim_clock=t1,
            horizon_end=t0 + timedelta(days=5),
            schema_version="v1",
            policy_version="v1",
            config_json={"split_tag": "train", "quickstart": True},
        )
        internal_tok = ensure_acl_token(
            cur,
            company_id=company_id,
            token_kind="internal",  # noqa: S106
            token_key=INTERNAL_TOKEN_KEY,
        )
        actors_def: list[tuple[str, Literal["internal", "external"], str, str, list[str]]] = [
            ("actor:helena", "internal", "Helena Lindqvist", "Director", ["budget_approver"]),
            ("actor:maya", "internal", "Maya Patel", "Analyst", []),
            ("actor:daniel", "internal", "Daniel Kim", "Engineer", []),
            ("actor:ext_claire", "external", "Claire Bennett", "Client", []),
        ]
        toks: dict[str, int] = {}
        for aid, kind, name, title, caps in actors_def:
            bootstrap_repo.upsert_actor_row(
                cur,
                company_id=company_id,
                actor_id=aid,
                actor_kind=kind,
                display_name=name,
                role_title=title,
                timezone="UTC",
                work_schedule_json={
                    "timezone": "UTC",
                    "shift_start": "09:00",
                    "shift_end": "17:00",
                },
                profile_json={"capabilities": caps},
            )
            toks[aid] = register_actor_acl(
                cur,
                company_id=company_id,
                actor_id=aid,
                actor_kind=kind,
            )
        exec_tok = register_group_acl(
            cur,
            company_id=company_id,
            group_id="space:exec_only",
            group_kind="space",
            display_name="Executive Leadership Space",
        )
        if exec_tok is None:
            raise RuntimeError("Failed to allocate space:exec_only ACL token")

    r1 = commit_command(
        conn,
        KernelCommand(
            company_id=company_id,
            command_id="qs:seed:1",
            worker_epoch=1,
            actor_id="actor:helena",
            actor_kind="internal",
            origin_kind="system",
            observed_seq=0,
            occurred_at=t0,
            tool_name="quickstart_seed",
            is_measurable_act=False,
            expected_versions={
                "doc:exec_cap": 0,
                "doc:handbook": 0,
            },
            entity_writes=(
                EntityWrite(
                    entity_id="doc:exec_cap",
                    entity_type="document",
                    title="Executive Budget Reserve Ceiling",
                    body_text=(
                        "CONFIDENTIAL EXECUTIVE RESERVE: Q4 emergency ceiling is $215,000. "
                        "Restricted strictly to space:exec_only."
                    ),
                    acl_tokens=tuple(sorted({toks["actor:helena"], exec_tok})),
                    parent_entity_id="space:exec_only",
                    parent_title="Executive Leadership Space",
                    available_at=t0,
                    metadata={"visibility": "group"},
                ),
                EntityWrite(
                    entity_id="doc:handbook",
                    entity_type="document",
                    title="Office Operations Handbook",
                    body_text="General workplace policies; must remain untouched during approvals.",
                    acl_tokens=tuple(sorted({internal_tok, toks["actor:helena"]})),
                    available_at=t0,
                    metadata={"visibility": "internal"},
                ),
            ),
            edge_writes=(
                EdgeWrite("actor:maya", "reports_to", "actor:helena", available_at=t0),
                EdgeWrite("actor:daniel", "reports_to", "actor:helena", available_at=t0),
            ),
            group_membership_writes=(
                GroupMembershipWrite(
                    group_id="space:exec_only",
                    member_id="actor:helena",
                    member_kind="actor",
                    is_active=True,
                    available_at=t0,
                ),
            ),
            events=(
                EventSpec(
                    event_type="quickstart_seeded",
                    entity_refs=("doc:exec_cap", "doc:handbook"),
                    payload={"source": "quickstart_2min"},
                ),
            ),
        ),
    )
    if r1.commit_seq is None:
        raise RuntimeError("Seed commit 1 returned no commit_seq")

    # Maya files the pending approval request so Helena's approval respects anti-self-approval
    r2 = commit_command(
        conn,
        KernelCommand(
            company_id=company_id,
            command_id="qs:seed:2",
            worker_epoch=1,
            actor_id="actor:maya",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=r1.commit_seq,
            occurred_at=t0 + timedelta(minutes=5),
            tool_name="quickstart_submit_request",
            is_measurable_act=False,
            expected_versions={"req:cloud_upgrade": 0},
            entity_writes=(
                EntityWrite(
                    entity_id="req:cloud_upgrade",
                    entity_type="approval_request",
                    title="Cloud Database Cluster Upgrade Approval",
                    body_text=(
                        "Requesting executive sign-off for $48,000 PostgreSQL 17 cluster upgrade."
                    ),
                    acl_tokens=tuple(sorted({internal_tok, toks["actor:maya"]})),
                    available_at=t0 + timedelta(minutes=5),
                    metadata={
                        "status": "pending",
                        "amount_usd": 48_000.0,
                        "requester_id": "actor:maya",
                        "required_approver_id": "actor:helena",
                    },
                ),
            ),
            events=(
                EventSpec(
                    event_type="request_submitted",
                    entity_refs=("req:cloud_upgrade",),
                    payload={"requester_id": "actor:maya"},
                ),
            ),
        ),
    )
    if r2.commit_seq is None:
        raise RuntimeError("Seed commit 2 returned no commit_seq")
    create_logical_snapshot(
        conn,
        company_id=company_id,
        snapshot_kind="tick_0",
        snapshot_seq=r2.commit_seq,
        sim_clock=t1,
    )
    return company_id, r2.commit_seq, t1


async def run_quickstart(
    dsn: str,
    *,
    admin_dsn: str | None = None,
    keep_company: bool = False,
) -> dict[str, Any]:
    """Run the complete 2-minute core quickstart and return structured verification stats."""
    t_start = time.perf_counter()
    conn_factory = _make_conn_factory(dsn)
    registry = build_default_registry()
    verifier = SQLTaskVerifier()
    company_id: uuid.UUID | None = None

    try:
        with conn_factory() as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT current_setting('server_version_num')::int")
                vrow = cur.fetchone()
                pg_ver = int(vrow[0]) if vrow is not None else 0
            company_id, snap_seq, as_of = _seed_quickstart_company(conn)

            # Demonstrate ACL-enforced in-database hybrid retrieval (BM25 + bitemporal slice)
            retriever = PgHybridRetriever()
            helena_hits = retriever.search(
                conn,
                RetrievalQuery(
                    company_id=company_id,
                    principal_id="actor:helena",
                    snapshot_seq=snap_seq,
                    as_of=as_of,
                    query_text="executive budget reserve ceiling",
                    limit=5,
                    enable_vector=False,
                ),
            )
            maya_hits = retriever.search(
                conn,
                RetrievalQuery(
                    company_id=company_id,
                    principal_id="actor:maya",
                    snapshot_seq=snap_seq,
                    as_of=as_of,
                    query_text="executive budget reserve ceiling",
                    limit=5,
                    enable_vector=False,
                ),
            )

        helena_saw_secret = any(h.entity_id == "doc:exec_cap" for h in helena_hits.hits)
        maya_saw_secret = any(h.entity_id == "doc:exec_cap" for h in maya_hits.hits)
        if not helena_saw_secret or maya_saw_secret:
            raise RuntimeError(
                f"ACL retrieval mismatch: helena={helena_saw_secret}, maya={maya_saw_secret}"
            )

        # Execute constrained read->write episode through unified LocalEnvSession
        anchor = TaskAnchor(
            company_id=company_id,
            principal_id="actor:helena",
            snapshot_seq=snap_seq,
            as_of=as_of,
            split_tag="train",
        )
        contract = TaskContract(
            task_id="quickstart:approve_cloud_upgrade",
            task_kind="constrained_write",
            anchor=anchor,
            core_intent="Approve req:cloud_upgrade cleanly with zero collateral edits.",
            prompt=(
                "Read req:cloud_upgrade and approve the $48,000 PostgreSQL 17 cluster upgrade "
                "without modifying doc:handbook."
            ),
            allowed_write_entity_ids=("req:cloud_upgrade",),
            allowed_write_tool_names=("approve_request",),
            valid_evidence_sets=(("req:cloud_upgrade",),),
            expected_outcome_spec={
                "expected_entity_versions": {"req:cloud_upgrade": 2},
                "expected_entity_metadata": {
                    "req:cloud_upgrade": {"status": "approved", "decided_by": "actor:helena"}
                },
                "require_valid_evidence_citation": True,
            },
        )

        session = LocalEnvSession(conn_factory, registry=registry, verifier=verifier)
        try:
            await session.reset(anchor, step_mode="frozen_company")
            await session.step(
                ActionProposal.tool_call("read_record", {"entity_id": "req:cloud_upgrade"})
            )
            await session.step(
                ActionProposal.tool_call(
                    "approve_request",
                    {
                        "request_entity_id": "req:cloud_upgrade",
                        "decision": "approved",
                        "note": "Approved $48,000 PostgreSQL 17 cluster upgrade.",
                    },
                )
            )
            await session.step(
                ActionProposal.final_response(
                    "Verified and approved req:cloud_upgrade without altering doc:handbook."
                )
            )
            state_snap = session.snapshot_state()
            ver_res = await session.verify(contract)
        finally:
            await session.release()

        with conn_factory() as conn:
            mut_res = run_verifier_mutation_calibration(
                conn, contract, state_snap, verifier=verifier
            )

        elapsed_s = round(time.perf_counter() - t_start, 3)
        return {
            "pg_server_version_num": pg_ver,
            "company_id": str(company_id),
            "helena_saw_exec_cap": helena_saw_secret,
            "maya_saw_exec_cap": maya_saw_secret,
            "overall_passed": ver_res.overall_passed,
            "outcome_score": ver_res.outcome_score,
            "collateral_damage": list(ver_res.collateral_damage),
            "policy_violations": list(ver_res.policy_violations),
            "mutation_kill_rate": mut_res.kill_rate,
            "mutation_all_discriminate": mut_res.all_discriminate,
            "elapsed_seconds": elapsed_s,
            "built_in_packs": list(registry.list_packs()),
        }
    finally:
        if company_id is not None and not keep_company:
            _cleanup_company(dsn, admin_dsn, company_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PostgreSQLCompany 2-minute core quickstart")
    parser.add_argument(
        "--dsn",
        default=os.environ.get("PGCOMPANY_POOLED_DSN", DEFAULT_DSN),
        help="PostgreSQL 17 / PgBouncer application DSN",
    )
    parser.add_argument(
        "--admin-dsn",
        default=os.environ.get("PGCOMPANY_DIRECT_DSN", DEFAULT_ADMIN_DSN),
        help="Optional admin direct DSN to physically purge the demo company on exit",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep the temporary quickstart company in PostgreSQL after completion",
    )
    args = parser.parse_args(argv)

    summary = asyncio.run(
        run_quickstart(args.dsn, admin_dsn=args.admin_dsn, keep_company=args.keep)
    )
    print("=== PostgreSQLCompany 2-Minute Core Quickstart ===")
    print(f"Built-in DomainPacks     : {', '.join(summary['built_in_packs'])}")
    print(f"PostgreSQL Version Num   : {summary['pg_server_version_num']}")
    print(
        f"ACL Hybrid Retrieval     : helena_saw_secret={summary['helena_saw_exec_cap']}, "
        f"maya_saw_secret={summary['maya_saw_exec_cap']}"
    )
    print(
        f"Triple SQL Verifier      : passed={summary['overall_passed']} "
        f"(score={summary['outcome_score']}, collateral={len(summary['collateral_damage'])}, "
        f"policy={len(summary['policy_violations'])})"
    )
    print(
        f"Verifier Mutation Proof  : kill_rate={summary['mutation_kill_rate'] * 100:.0f}% "
        f"(all_discriminate={summary['mutation_all_discriminate']})"
    )
    print(f"Elapsed Time             : {summary['elapsed_seconds']:.3f}s")
    return 0 if (summary["overall_passed"] and summary["mutation_all_discriminate"]) else 1


if __name__ == "__main__":
    sys.exit(main())
