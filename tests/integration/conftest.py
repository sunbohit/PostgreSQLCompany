"""Shared PostgreSQL integration fixtures with isolated per-company teardown (zero zombie rows)."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from psycopg import sql
from psycopg.types.json import Jsonb

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.kernel.acl import register_actor_acl

_COMPANY_SCOPED_TABLES: tuple[str, ...] = (
    "llm_usage_buckets",
    "company_snapshots",
    "task_cases",
    "jobs",
    "company_index_watermarks",
    "search_chunks",
    "capacity_reservations",
    "action_ledger",
    "control_interventions",
    "actor_memories",
    "entity_edges",
    "obligations",
    "sim_event_queue",
    "resource_reservations",
    "outbox",
    "visibility_receipts",
    "command_receipts",
    "events",
    "entity_versions",
    "principal_token_sets",
    "acl_token_dict",
    "group_memberships",
    "org_groups",
    "actors",
    "companies",
)

_ALL_28_CORE_TABLES: tuple[str, ...] = (
    *_COMPANY_SCOPED_TABLES,
    "query_embedding_cache",
    "blob_objects",
    "parsed_artifact_cache",
)

_ALL_12_OVERLAY_TABLES: tuple[str, ...] = (
    "branch_overlay_registry",
    "branch_entity_versions",
    "branch_search_chunks",
    "branch_group_memberships",
    "branch_entity_edges",
    "branch_obligations",
    "branch_resource_reservations",
    "branch_actor_memories",
    "branch_command_receipts",
    "branch_action_ledger",
    "branch_events",
    "branch_visibility_receipts",
)


@pytest.fixture(scope="session", autouse=True)
def _enforce_zero_zombie_rows_and_zero_idle_in_txn() -> Iterator[None]:
    """Session-end hard gate: all 28 core + 12 overlay tables have 0 rows & 0 idle-in-txn."""
    yield
    cfg = get_test_db_config()
    with (
        psycopg.connect(cfg.direct_dsn, connect_timeout=10, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        leftovers: dict[str, int] = {}
        for tbl in (*_ALL_28_CORE_TABLES, *_ALL_12_OVERLAY_TABLES):
            cur.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(tbl)))
            row = cur.fetchone()
            cnt = int(row[0]) if row is not None else 0
            if cnt > 0:
                leftovers[tbl] = cnt
        assert not leftovers, (
            f"Zombie rows leaked across core/overlay tables after tests: {leftovers}"
        )

        cur.execute(
            """
            SELECT pid, usename, application_name, state, left(query, 120)
              FROM pg_stat_activity
             WHERE datname = current_database()
               AND pid <> pg_backend_pid()
               AND state = 'idle in transaction'
            """
        )
        idle_txns = cur.fetchall()
        assert not idle_txns, f"Leaked 'idle in transaction' sessions after tests: {idle_txns}"


def get_test_db_config() -> DatabaseConfig:
    defaults = DatabaseConfig()
    return DatabaseConfig(
        direct_dsn=os.environ.get("PGCOMPANY_TEST_DIRECT_DSN", defaults.direct_dsn),
        pooled_dsn=os.environ.get("PGCOMPANY_TEST_POOLED_DSN", defaults.pooled_dsn),
    )


def purge_test_company(cfg: DatabaseConfig, company_id: uuid.UUID) -> None:
    """Purge a single synthetic test company via admin direct DSN so local runs leave 0 zombie rows.

    Uses superuser-only ``session_replication_role = 'replica'`` strictly inside the test cleanup
    transaction; application role ``pgcompany_app`` never has permission to bypass triggers.
    """
    with (
        psycopg.connect(cfg.direct_dsn, connect_timeout=10, autocommit=False) as admin_conn,
        admin_conn.transaction(),
        admin_conn.cursor() as cur,
    ):
        cur.execute("SET LOCAL session_replication_role = 'replica'")
        for tbl in _COMPANY_SCOPED_TABLES:
            cur.execute(
                sql.SQL("DELETE FROM {} WHERE company_id = %s").format(sql.Identifier(tbl)),
                (company_id,),
            )


@pytest.fixture
def db_cfg() -> DatabaseConfig:
    return get_test_db_config()


@pytest.fixture
def company_purger(db_cfg: DatabaseConfig) -> Callable[[uuid.UUID], None]:
    def _purge(company_id: uuid.UUID) -> None:
        purge_test_company(db_cfg, company_id)

    return _purge


@pytest.fixture
def meridian_company_factory(
    db_cfg: DatabaseConfig,
) -> Iterator[Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]]:
    """Create isolated Project Meridian companies and purge each created company on teardown."""
    created_companies: list[uuid.UUID] = []

    def _create(conn: psycopg.Connection[Any]) -> tuple[uuid.UUID, dict[str, int]]:
        company_id = uuid.uuid4()
        now = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
        actors: list[tuple[str, str, str, str, dict[str, Any]]] = [
            ("actor:daniel", "internal", "Daniel Okafor", "Account Manager", {}),
            ("actor:maya", "internal", "Maya Patel", "Project Analyst", {}),
            ("actor:priya", "internal", "Priya Nair", "Finance Specialist", {}),
            (
                "actor:helena",
                "internal",
                "Helena Lindqvist",
                "Project Director",
                {"capabilities": ["budget_approver", "group_admin", "acl_admin"]},
            ),
            (
                "actor:lucas",
                "internal",
                "Lucas Moreau",
                "Delivery Lead",
                {"can_edit_docs": False},
            ),
            (
                "actor:kenji",
                "internal",
                "Kenji Sato",
                "Operations Coordinator",
                {"capabilities": ["group_admin"]},
            ),
            ("actor:ext_claire", "external", "Claire Bennett", "External Client", {}),
        ]
        tokens: dict[str, int] = {}
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO companies (
                    company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, sim_clock, horizon_end, schema_version,
                    policy_version, config_json
                ) VALUES (
                    %s, 'Northstar Advisory', 'knowledge_collab', '0.1.0', 'running',
                    1, %s, %s, 'v1', 'v1', '{}'::jsonb
                )
                """,
                (company_id, now, now + timedelta(days=7)),
            )
            for actor_id, kind, name, role_title, profile in actors:
                cur.execute(
                    """
                    INSERT INTO actors (
                        company_id, actor_id, actor_kind, display_name, role_title, profile_json
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (company_id, actor_id, kind, name, role_title, Jsonb(profile)),
                )
                tokens[actor_id] = register_actor_acl(
                    cur,
                    company_id=company_id,
                    actor_id=actor_id,
                    actor_kind=kind,  # type: ignore[arg-type]
                    policy_seq=0,
                )
        created_companies.append(company_id)
        return company_id, tokens

    try:
        yield _create
    finally:
        for wid in created_companies:
            purge_test_company(db_cfg, wid)
