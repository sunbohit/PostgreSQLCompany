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

        # 1. intarray operator
        cur.execute("SELECT ARRAY[1, 2, 3]::int4[] && ARRAY[3, 4]::int4[]")
        assert cur.fetchone() == (True,)

        # 2. pgvector halfvec cosine distance + 0.8+ iterative_scan setting
        cur.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
        cur.execute("SELECT '[1,2,3]'::halfvec(3) <=> '[1,2,3]'::halfvec(3)")
        row = cur.fetchone()
        assert row is not None and abs(float(row[0])) < 1e-6

        # 3. btree_gist partial exclusion + 4. ParadeDB 0.28.4 pg_search BM25 index & score
        cur.execute("DROP TABLE IF EXISTS _tc03_bm25_smoke")
        cur.execute(
            """
            CREATE TEMP TABLE _tc03_excl_smoke (
                id INT PRIMARY KEY,
                resource_id TEXT NOT NULL,
                r TSTZRANGE NOT NULL,
                active BOOLEAN NOT NULL DEFAULT TRUE,
                EXCLUDE USING gist (resource_id WITH =, r WITH &&) WHERE (active)
            ) ON COMMIT DROP
            """
        )
        cur.execute(
            "INSERT INTO _tc03_excl_smoke VALUES "
            "(1, 'actor:maya', '[2026-09-15T14:00:00Z, 2026-09-15T14:30:00Z)', TRUE)"
        )
        cur.execute(
            "INSERT INTO _tc03_excl_smoke VALUES "
            "(2, 'actor:maya', '[2026-09-15T14:30:00Z, 2026-09-15T15:00:00Z)', TRUE)"
        )

        cur.execute(
            """
            CREATE TABLE _tc03_bm25_smoke (
                id BIGINT PRIMARY KEY,
                body TEXT NOT NULL
            )
            """
        )
        cur.execute(
            "CREATE INDEX _tc03_bm25_idx ON _tc03_bm25_smoke "
            "USING bm25 (id, body) WITH (key_field = 'id')"
        )
        cur.execute(
            "INSERT INTO _tc03_bm25_smoke VALUES "
            "(1, 'Project Meridian HP-2601 review moved to Sep 28'), "
            "(2, 'Unrelated lunch menu')"
        )
        cur.execute(
            "SELECT id, paradedb.score(id) FROM _tc03_bm25_smoke "
            "WHERE id @@@ paradedb.parse('body:HP-2601') ORDER BY 2 DESC"
        )
        bm25_rows = cur.fetchall()
        assert len(bm25_rows) == 1
        assert bm25_rows[0][0] == 1
        assert float(bm25_rows[0][1]) > 0.0
        cur.execute("DROP TABLE _tc03_bm25_smoke")


@pytest.mark.pg_integration
def test_app_role_cannot_create_tables_in_public_schema() -> None:
    """Least-privilege pgcompany_app must be denied DDL and trigger-bypass commands."""
    with psycopg.connect(_pooled_dsn(), connect_timeout=5, autocommit=False) as conn:
        for forbidden_sql in (
            "CREATE TABLE public._unauthorized_app_ddl (id INT)",
            "DROP TABLE public.companies",
            "SET LOCAL session_replication_role = 'replica'",
        ):
            with (
                pytest.raises(pg_errors.InsufficientPrivilege),
                conn.transaction(),
                conn.cursor() as cur,
            ):
                cur.execute(forbidden_sql)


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
