"""PostgreSQL connection pool helpers and daily partition maintenance (TC-05).

This module belongs to the read-only/infrastructure store whitelist; it creates connection
pools and partition helpers without performing business entity writes directly.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import psycopg
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from pgcompany.contracts.config import DatabaseConfig


def create_sync_pool(
    cfg: DatabaseConfig,
    *,
    use_direct: bool = False,
    open_pool: bool = True,
) -> ConnectionPool[psycopg.Connection[Any]]:
    """Create a synchronous psycopg3 connection pool (defaults to PgBouncer pooled DSN)."""
    dsn = cfg.direct_dsn if use_direct else cfg.pooled_dsn
    return ConnectionPool(
        conninfo=dsn,
        min_size=cfg.pool_min_size,
        max_size=cfg.pool_max_size,
        open=open_pool,
        kwargs={"autocommit": False, "prepare_threshold": cfg.prepare_threshold},
    )


def create_async_pool(
    cfg: DatabaseConfig,
    *,
    use_direct: bool = False,
) -> AsyncConnectionPool[psycopg.AsyncConnection[Any]]:
    """Create an async psycopg3 connection pool (caller should ``await pool.open()``).

    On Windows, psycopg3 async mode requires ``asyncio.SelectorEventLoop`` (e.g.
    ``asyncio.run(..., loop_factory=asyncio.SelectorEventLoop)``) rather than the default
    ``ProactorEventLoop``.
    """
    dsn = cfg.direct_dsn if use_direct else cfg.pooled_dsn
    return AsyncConnectionPool(
        conninfo=dsn,
        min_size=cfg.pool_min_size,
        max_size=cfg.pool_max_size,
        open=False,
        kwargs={"autocommit": False, "prepare_threshold": cfg.prepare_threshold},
    )


def ensure_daily_partitions(conn: psycopg.Connection[Any], target_day: date) -> None:
    """Ensure UTC daily partitions exist for outbox, action_ledger, and llm_usage_buckets."""
    with conn.cursor() as cur:
        cur.execute("SELECT pgcompany_ensure_daily_partitions(%s)", (target_day,))
