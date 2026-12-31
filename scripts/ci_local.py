"""Unified cross-platform CI entrypoint shared by local dev and GitHub Actions (TC-04).

Usage:
    python scripts/ci_local.py fast
    python scripts/ci_local.py pg [--skip-compose] [--down]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import psycopg

from pgcompany.contracts.config import DatabaseConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], *, cwd: Path = REPO_ROOT) -> int:
    print(f"==> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    return proc.returncode


def _tool_cmd(module_or_exe: str) -> list[str]:
    """Prefer binaries inside the active Python environment's bin/Scripts directory."""
    py_dir = Path(sys.executable).resolve().parent
    for name in (f"{module_or_exe}.exe", module_or_exe):
        candidate = py_dir / name
        if candidate.is_file():
            return [str(candidate)]
    found = shutil.which(module_or_exe)
    if found:
        return [found]
    return [sys.executable, "-m", module_or_exe]


def run_fast() -> int:
    steps: list[list[str]] = [
        [
            *_tool_cmd("ruff"),
            "check",
            "src",
            "tests",
            "scripts",
            "alembic",
            "benchmarks",
            "examples",
        ],
        [
            *_tool_cmd("ruff"),
            "format",
            "--check",
            "src",
            "tests",
            "scripts",
            "alembic",
            "benchmarks",
            "examples",
        ],
        [*_tool_cmd("mypy"), "--strict", "src", "tests", "scripts", "benchmarks", "examples"],
        [sys.executable, "scripts/check_architecture.py"],
        [
            *_tool_cmd("pytest"),
            "-q",
            "--disable-socket",
            "--allow-hosts=127.0.0.1,::1",
            "tests/unit",
        ],
    ]
    for step in steps:
        rc = _run(step)
        if rc != 0:
            return rc
    print("ci_local fast: ALL CHECKS PASSED.")
    return 0


def _verify_clean_downgrade_base() -> int:
    """Assert ``alembic downgrade base`` leaves 0 user tables, functions, or triggers in public."""
    direct_dsn = os.environ.get("PGCOMPANY_TEST_DIRECT_DSN", DatabaseConfig().direct_dsn)
    with (
        psycopg.connect(direct_dsn, connect_timeout=10, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            """
            SELECT c.relname
              FROM pg_class c
              JOIN pg_namespace n ON n.oid = c.relnamespace
             WHERE n.nspname = 'public'
               AND c.relkind IN ('r', 'p')
               AND c.relname <> 'alembic_version'
               AND NOT EXISTS (
                   SELECT 1 FROM pg_depend d
                    WHERE d.classid = 'pg_class'::regclass
                      AND d.objid = c.oid
                      AND d.deptype = 'e'
               )
             ORDER BY c.relname
            """
        )
        leftover_tables = [r[0] for r in cur.fetchall()]

        cur.execute(
            """
            SELECT p.proname
              FROM pg_proc p
              JOIN pg_namespace n ON n.oid = p.pronamespace
             WHERE n.nspname = 'public'
               AND NOT EXISTS (
                   SELECT 1 FROM pg_depend d
                    WHERE d.classid = 'pg_proc'::regclass
                      AND d.objid = p.oid
                      AND d.deptype = 'e'
               )
             ORDER BY p.proname
            """
        )
        leftover_funcs = [r[0] for r in cur.fetchall()]

        cur.execute(
            """
            SELECT t.tgname
              FROM pg_trigger t
              JOIN pg_class c ON c.oid = t.tgrelid
              JOIN pg_namespace n ON n.oid = c.relnamespace
             WHERE n.nspname = 'public'
               AND NOT t.tgisinternal
             ORDER BY t.tgname
            """
        )
        leftover_triggers = [r[0] for r in cur.fetchall()]

    if leftover_tables or leftover_funcs or leftover_triggers:
        print(
            "ERROR: alembic downgrade base left residual objects in public schema: "
            f"tables={leftover_tables}, functions={leftover_funcs}, triggers={leftover_triggers}",
            file=sys.stderr,
        )
        return 1
    print(
        "==> Verified clean downgrade base (0 residual user tables/functions/triggers in public)."
    )
    return 0


def run_pg(*, skip_compose: bool, tear_down: bool) -> int:
    started_compose = False
    if not skip_compose:
        docker_exe = shutil.which("docker")
        if not docker_exe:
            print(
                "ERROR: 'docker' not found in PATH. Install Docker or pass --skip-compose "
                "with PGCOMPANY_TEST_DIRECT_DSN / PGCOMPANY_TEST_POOLED_DSN set.",
                file=sys.stderr,
            )
            return 2
        rc = _run([docker_exe, "compose", "up", "-d", "--wait"])
        if rc != 0:
            return rc
        started_compose = True

    try:
        for step in (
            [*_tool_cmd("alembic"), "upgrade", "head"],
            [*_tool_cmd("alembic"), "downgrade", "base"],
        ):
            rc = _run(step)
            if rc != 0:
                return rc

        rc = _verify_clean_downgrade_base()
        if rc != 0:
            return rc

        rc = _run([*_tool_cmd("alembic"), "upgrade", "head"])
        if rc != 0:
            return rc

        rc = _run(
            [
                *_tool_cmd("pytest"),
                "-v",
                "-m",
                "pg_integration",
                "tests/integration",
            ]
        )
        if rc == 0:
            rc = _run(
                [
                    *_tool_cmd("pytest"),
                    "-v",
                    "-m",
                    "acceptance",
                    "tests/acceptance",
                ]
            )
    finally:
        if started_compose and tear_down:
            docker_exe = shutil.which("docker")
            if docker_exe:
                _run([docker_exe, "compose", "down", "-v"])

    if rc == 0:
        print("ci_local pg: ALL INTEGRATION CHECKS PASSED.")
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PostgreSQLCompany unified local/CI runner.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fast", help="Run ruff, mypy --strict, architecture redlines, and offline tests")
    pg_parser = sub.add_parser("pg", help="Start PG 17 + PgBouncer and run integration tests")
    pg_parser.add_argument(
        "--skip-compose",
        action="store_true",
        help="Skip docker compose up (use pre-existing PostgreSQL via env DSNs)",
    )
    pg_parser.add_argument(
        "--down",
        action="store_true",
        help="Tear down docker compose containers and volumes after tests",
    )
    args = parser.parse_args(argv)

    if args.command == "fast":
        return run_fast()
    return run_pg(skip_compose=bool(args.skip_compose), tear_down=bool(args.down))


if __name__ == "__main__":
    raise SystemExit(main())
