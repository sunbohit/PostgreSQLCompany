"""Unified cross-platform CI entrypoint shared by local dev and GitHub Actions (TC-04).

Usage:
    python scripts/ci_local.py fast
    python scripts/ci_local.py pg [--skip-compose] [--down]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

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
        [*_tool_cmd("ruff"), "check", "src", "tests", "scripts", "alembic"],
        [*_tool_cmd("ruff"), "format", "--check", "src", "tests", "scripts", "alembic"],
        [*_tool_cmd("mypy"), "--strict", "src", "tests", "scripts"],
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
        alembic_steps: list[list[str]] = [
            [*_tool_cmd("alembic"), "upgrade", "head"],
            [*_tool_cmd("alembic"), "downgrade", "base"],
            [*_tool_cmd("alembic"), "upgrade", "head"],
        ]
        for step in alembic_steps:
            rc = _run(step)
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
