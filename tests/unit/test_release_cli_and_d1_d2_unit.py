"""Unit tests for v0.1.1 PyPI packaging hygiene, CLI wrappers & migration discovery."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pgcompany
from pgcompany.store.migrate import (
    build_alembic_config,
    resolve_migrations_dir,
)
from pgcompany.store.migrate import main as migrate_main


def test_pep561_py_typed_marker_and_packaged_migrations_discovery() -> None:
    pkg_root = Path(pgcompany.__file__).resolve().parent
    assert (pkg_root / "py.typed").is_file(), "PEP 561 py.typed marker must exist in pgcompany"

    mig_dir = resolve_migrations_dir()
    assert (mig_dir / "env.py").is_file()
    versions = sorted((mig_dir / "versions").glob("[0-9][0-9][0-9][0-9]_*.py"))
    assert len(versions) >= 11, f"Expected >= 11 migration files, found {len(versions)}"

    cfg = build_alembic_config(dsn="postgresql://u:p@127.0.0.1:5432/db")
    assert cfg.attributes["pgcompany_dsn"] == "postgresql://u:p@127.0.0.1:5432/db"
    assert cfg.get_main_option("sqlalchemy.url") == "postgresql+psycopg://u:p@127.0.0.1:5432/db"


def test_pgcompany_db_upgrade_cli_offline_help_and_heads() -> None:
    assert migrate_main(["heads"]) == 0
    proc = subprocess.run(
        [sys.executable, "-m", "pgcompany.store.migrate", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "pgcompany-db-upgrade" in proc.stdout


def test_pgcompany_llm_probe_cli_graceful_without_httpx() -> None:
    # 1. --help MUST exit 0 even when optional httpx is absent (pure [core] install)
    help_script = (
        "import importlib.util as _u\n"
        "_orig = _u.find_spec\n"
        "_u.find_spec = lambda n, *a, **k: None if n == 'httpx' else _orig(n, *a, **k)\n"
        "from pgcompany._cli_llm_probe import main\n"
        "try:\n"
        "    main(['--help'])\n"
        "except SystemExit as e:\n"
        "    raise SystemExit(e.code)\n"
    )
    p_help = subprocess.run(
        [sys.executable, "-c", help_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_help.returncode == 0, p_help.stderr
    assert "--confirm-live" in p_help.stdout

    # 2. Real invocation without httpx prints clean pip install hint (exit 2, no traceback)
    run_script = (
        "import importlib.util as _u\n"
        "_orig = _u.find_spec\n"
        "_u.find_spec = lambda n, *a, **k: None if n == 'httpx' else _orig(n, *a, **k)\n"
        "from pgcompany._cli_llm_probe import main\n"
        "raise SystemExit(main(['primary_reasoning', '--config', 'configs/llm.example.yaml']))\n"
    )
    p_run = subprocess.run(
        [sys.executable, "-c", run_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_run.returncode == 2
    assert "pgcompany[llm]" in p_run.stderr
    assert "Traceback" not in p_run.stderr
