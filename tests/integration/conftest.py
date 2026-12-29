"""Shared PostgreSQL integration fixtures with isolated per-world teardown (zero zombie rows)."""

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

_WORLD_SCOPED_TABLES: tuple[str, ...] = (
    "llm_usage_buckets",
    "world_snapshots",
    "task_cases",
    "jobs",
    "world_index_watermarks",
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
    "worlds",
)


def get_test_db_config() -> DatabaseConfig:
    defaults = DatabaseConfig()
    return DatabaseConfig(
        direct_dsn=os.environ.get("PGCOMPANY_TEST_DIRECT_DSN", defaults.direct_dsn),
        pooled_dsn=os.environ.get("PGCOMPANY_TEST_POOLED_DSN", defaults.pooled_dsn),
    )


def purge_test_world(cfg: DatabaseConfig, world_id: uuid.UUID) -> None:
    """Purge a single synthetic test world via admin direct DSN so local runs leave 0 zombie rows.

    Uses superuser-only ``session_replication_role = 'replica'`` strictly inside the test cleanup
    transaction; application role ``pgcompany_app`` never has permission to bypass triggers.
    """
    with (
        psycopg.connect(cfg.direct_dsn, connect_timeout=10, autocommit=False) as admin_conn,
        admin_conn.transaction(),
        admin_conn.cursor() as cur,
    ):
        cur.execute("SET LOCAL session_replication_role = 'replica'")
        for tbl in _WORLD_SCOPED_TABLES:
            cur.execute(
                sql.SQL("DELETE FROM {} WHERE world_id = %s").format(sql.Identifier(tbl)),
                (world_id,),
            )


@pytest.fixture
def db_cfg() -> DatabaseConfig:
    return get_test_db_config()


@pytest.fixture
def world_purger(db_cfg: DatabaseConfig) -> Callable[[uuid.UUID], None]:
    def _purge(world_id: uuid.UUID) -> None:
        purge_test_world(db_cfg, world_id)

    return _purge


@pytest.fixture
def meridian_world_factory(
    db_cfg: DatabaseConfig,
) -> Iterator[Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]]:
    """Create isolated Project Meridian worlds and purge every created world at test teardown."""
    created_worlds: list[uuid.UUID] = []

    def _create(conn: psycopg.Connection[Any]) -> tuple[uuid.UUID, dict[str, int]]:
        world_id = uuid.uuid4()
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
                INSERT INTO worlds (
                    world_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, sim_clock, horizon_end, schema_version,
                    policy_version, config_json
                ) VALUES (
                    %s, 'Northstar Advisory', 'knowledge_collab', '0.1.0', 'running',
                    1, %s, %s, 'v1', 'v1', '{}'::jsonb
                )
                """,
                (world_id, now, now + timedelta(days=7)),
            )
            for actor_id, kind, name, role_title, profile in actors:
                cur.execute(
                    """
                    INSERT INTO actors (
                        world_id, actor_id, actor_kind, display_name, role_title, profile_json
                    ) VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (world_id, actor_id, kind, name, role_title, Jsonb(profile)),
                )
                tokens[actor_id] = register_actor_acl(
                    cur,
                    world_id=world_id,
                    actor_id=actor_id,
                    actor_kind=kind,  # type: ignore[arg-type]
                    policy_seq=0,
                )
        created_worlds.append(world_id)
        return world_id, tokens

    try:
        yield _create
    finally:
        for wid in created_worlds:
            purge_test_world(db_cfg, wid)
