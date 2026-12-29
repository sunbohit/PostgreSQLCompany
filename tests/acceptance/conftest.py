"""Fast pooled PostgreSQL fixtures with guaranteed per-company purge for TC-10 (< 3 s SLA)."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Callable, Coroutine, Iterator
from contextlib import AbstractContextManager
from typing import Any, TypeVar

import psycopg
import pytest
from psycopg import sql
from psycopg_pool import ConnectionPool

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.domains import build_default_registry
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.store.pool import create_sync_pool
from tests.acceptance.golden_fixture import (
    GoldenCompanyInfo,
    build_meridian_company,
    clone_meridian_company,
)

T = TypeVar("T")

_COMPANY_TABLES: tuple[str, ...] = (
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


def _db_config() -> DatabaseConfig:
    defaults = DatabaseConfig()
    return DatabaseConfig(
        direct_dsn=os.environ.get("PGCOMPANY_TEST_DIRECT_DSN", defaults.direct_dsn),
        pooled_dsn=os.environ.get("PGCOMPANY_TEST_POOLED_DSN", defaults.pooled_dsn),
        pool_min_size=1,
        pool_max_size=8,
        prepare_threshold=1,
    )


@pytest.fixture(scope="package")
def acc_run() -> Iterator[Callable[[Coroutine[Any, Any, T]], T]]:
    """Reuse a single event loop across the acceptance package."""
    loop = asyncio.new_event_loop()
    try:
        yield loop.run_until_complete
    finally:
        loop.close()


@pytest.fixture(scope="package")
def acc_db_cfg() -> DatabaseConfig:
    return _db_config()


@pytest.fixture(scope="package")
def acc_pool(acc_db_cfg: DatabaseConfig) -> Iterator[ConnectionPool[Any]]:
    pool = create_sync_pool(acc_db_cfg)
    try:
        yield pool
    finally:
        pool.close()


@pytest.fixture(scope="package")
def acc_registry() -> DomainPackRegistry:
    return build_default_registry()


@pytest.fixture
def acc_conn_factory(
    acc_pool: ConnectionPool[Any],
) -> Callable[[], AbstractContextManager[psycopg.Connection[Any]]]:
    return acc_pool.connection


@pytest.fixture(scope="package")
def _golden_template_and_tracker(
    acc_pool: ConnectionPool[Any],
    acc_db_cfg: DatabaseConfig,
    acc_registry: DomainPackRegistry,
) -> Iterator[tuple[GoldenCompanyInfo, list[uuid.UUID]]]:
    """Build ONE authentic 12-step company via execute_tool/commit_command; batch-purge at end."""
    with acc_pool.connection() as conn:
        template = build_meridian_company(conn, registry=acc_registry)
    all_companies: list[uuid.UUID] = [template.company_id]
    try:
        yield template, all_companies
        # Assert immutable read-only template company was NEVER mutated by any read-only test!
        with acc_pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT current_commit_seq, current_epoch FROM companies WHERE company_id = %s",
                (template.company_id,),
            )
            assert cur.fetchone() == (12, 1)
    finally:
        with (
            psycopg.connect(acc_db_cfg.direct_dsn, connect_timeout=10, autocommit=False) as aconn,
            aconn.transaction(),
            aconn.pipeline(),
            aconn.cursor() as cur,
        ):
            cur.execute("SET LOCAL session_replication_role = 'replica'")
            for tbl in _COMPANY_TABLES:
                cur.execute(
                    sql.SQL("DELETE FROM {} WHERE company_id = ANY(%s)").format(
                        sql.Identifier(tbl)
                    ),
                    (all_companies,),
                )


@pytest.fixture
def golden_readonly_company(
    _golden_template_and_tracker: tuple[GoldenCompanyInfo, list[uuid.UUID]],
) -> GoldenCompanyInfo:
    """Immutable 12-step company shared strictly by pure read-only acceptance tests."""
    return _golden_template_and_tracker[0]


@pytest.fixture
def golden_company_builder(
    acc_pool: ConnectionPool[Any],
    _golden_template_and_tracker: tuple[GoldenCompanyInfo, list[uuid.UUID]],
) -> Callable[..., GoldenCompanyInfo]:
    """Return a fast (~25ms) isolated single-transaction clone per test case."""
    template, all_companies = _golden_template_and_tracker

    def _build(**kwargs: Any) -> GoldenCompanyInfo:
        with acc_pool.connection() as conn:
            info = clone_meridian_company(conn, template, **kwargs)
        all_companies.append(info.company_id)
        return info

    return _build
