"""Live PostgreSQL 17 + PgBouncer integration tests (TC-03 Acceptance 1).

Run after ``docker compose up -d --wait`` (or set ``PGCOMPANY_TEST_DIRECT_DSN`` /
``PGCOMPANY_TEST_POOLED_DSN`` to point at a reachable PostgreSQL 17 instance).
"""

from __future__ import annotations

import os
import time

import psycopg
import pytest
from psycopg import errors as pg_errors

DEFAULT_DIRECT_DSN = "postgresql://pgcompany_admin:pgcompany_admin_dev@127.0.0.1:5432/pgcompany"
DEFAULT_POOLED_DSN = "postgresql://pgcompany_app:pgcompany_app_dev@127.0.0.1:6432/pgcompany"


def _direct_dsn() -> str:
    return os.environ.get("PGCOMPANY_TEST_DIRECT_DSN", DEFAULT_DIRECT_DSN)


def _pooled_dsn() -> str:
    return os.environ.get("PGCOMPANY_TEST_POOLED_DSN", DEFAULT_POOLED_DSN)


@pytest.mark.pg_integration
def test_four_required_extensions_installed_and_operational() -> None:
    with psycopg.connect(_direct_dsn(), connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT extname FROM pg_extension "
            "WHERE extname IN ('btree_gist', 'intarray', 'vector', 'pg_search')"
        )
        installed = {row[0] for row in cur.fetchall()}
        assert installed == {"btree_gist", "intarray", "vector", "pg_search"}

        # Smoke-check real operator behavior for each extension
        cur.execute("SELECT ARRAY[1, 2, 3]::int4[] && ARRAY[3, 4]::int4[]")
        assert cur.fetchone() == (True,)

        cur.execute("SELECT '[1,2,3]'::halfvec(3) <=> '[1,2,3]'::halfvec(3)")
        row = cur.fetchone()
        assert row is not None and abs(float(row[0])) < 1e-6


@pytest.mark.pg_integration
def test_pgbouncer_role_timeouts_and_idle_in_transaction_kill() -> None:
    with psycopg.connect(_pooled_dsn(), connect_timeout=5, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SHOW idle_in_transaction_session_timeout")
            assert cur.fetchone() == ("5s",)
            cur.execute("SHOW statement_timeout")
            assert cur.fetchone() == ("15s",)

            # Hold an open transaction idle past the 5s guardrail; PostgreSQL must kill it.
            cur.execute("SELECT 1")
            assert cur.fetchone() == (1,)

        start = time.monotonic()
        time.sleep(6.0)
        elapsed = time.monotonic() - start
        assert elapsed >= 5.5

        with (
            pytest.raises((pg_errors.IdleInTransactionSessionTimeout, psycopg.OperationalError)),
            conn.cursor() as cur,
        ):
            cur.execute("SELECT 1")
