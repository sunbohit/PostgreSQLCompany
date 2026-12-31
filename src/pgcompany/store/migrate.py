"""Packaged Alembic database migration runner & ``pgcompany-db-upgrade`` CLI.

Enables zero-``git clone`` ``pip install pgcompany`` users to initialize, inspect, and
upgrade a PostgreSQL 17 database using the migration scripts bundled inside the wheel
(``pgcompany/_migrations/``), falling back transparently to the repository root ``alembic/``
directory in editable/source checkouts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig

from pgcompany.contracts.config import load_config


def resolve_migrations_dir() -> Path:
    """Locate the packaged ``_migrations`` directory or source-tree ``alembic/`` folder."""
    packaged = Path(__file__).resolve().parent.parent / "_migrations"
    if (packaged / "env.py").is_file() and (packaged / "versions").is_dir():
        return packaged
    repo_alembic = Path(__file__).resolve().parents[3] / "alembic"
    if (repo_alembic / "env.py").is_file() and (repo_alembic / "versions").is_dir():
        return repo_alembic
    raise FileNotFoundError(
        "PostgreSQLCompany Alembic migration scripts not found in package or source tree"
    )


def build_alembic_config(*, dsn: str | None = None) -> AlembicConfig:
    """Construct an in-memory ``AlembicConfig`` bound to the resolved migrations directory."""
    migrations_dir = resolve_migrations_dir()
    cfg = AlembicConfig()
    cfg.set_main_option("script_location", str(migrations_dir))
    cfg.set_main_option("version_path_separator", "os")
    if dsn is not None:
        cfg.attributes["pgcompany_dsn"] = dsn
        sa_url = (
            dsn.replace("postgresql://", "postgresql+psycopg://", 1)
            if dsn.startswith("postgresql://")
            else dsn
        )
        cfg.set_main_option("sqlalchemy.url", sa_url)
    return cfg


def upgrade_database(revision: str = "head", *, dsn: str | None = None) -> None:
    """Apply Alembic migrations up to ``revision`` (default ``'head'``)."""
    alembic_command.upgrade(build_alembic_config(dsn=dsn), revision)


def downgrade_database(revision: str, *, dsn: str | None = None) -> None:
    """Revert Alembic migrations down to ``revision`` (e.g. ``'base'`` or ``'-1'``)."""
    alembic_command.downgrade(build_alembic_config(dsn=dsn), revision)


def show_current_revision(*, dsn: str | None = None, verbose: bool = False) -> None:
    """Print the current Alembic revision applied on the target PostgreSQL database."""
    alembic_command.current(build_alembic_config(dsn=dsn), verbose=verbose)


def show_head_revisions(*, verbose: bool = False) -> None:
    """Print the latest packaged Alembic head revision(s) without connecting to PostgreSQL."""
    alembic_command.heads(build_alembic_config(), verbose=verbose)


def _resolve_cli_dsn(dsn: str | None, config_path: str | None) -> str | None:
    if dsn is not None and config_path is not None:
        raise ValueError("Pass at most one of --dsn or --config")
    if dsn is not None:
        if not dsn.strip():
            raise ValueError("--dsn must be non-empty")
        return dsn.strip()
    if config_path is not None:
        return load_config(config_path).database.direct_dsn
    return None


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``pgcompany-db-upgrade``."""
    parser = argparse.ArgumentParser(
        prog="pgcompany-db-upgrade",
        description=(
            "Initialize, inspect, or migrate a PostgreSQL 17 database using "
            "PostgreSQLCompany's packaged Alembic migrations (zero git clone required)."
        ),
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="upgrade",
        choices=("upgrade", "downgrade", "current", "heads"),
        help="Migration command to execute (default: upgrade)",
    )
    parser.add_argument(
        "revision",
        nargs="?",
        default=None,
        help="Target revision (default: 'head' for upgrade; required for downgrade)",
    )
    parser.add_argument(
        "--dsn",
        default=None,
        help=(
            "Direct PostgreSQL admin DSN (overrides PGCOMPANY_ALEMBIC_DSN / "
            "DatabaseConfig().direct_dsn)"
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional YAML AppConfig path from which database.direct_dsn is read",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed revision output for 'current' or 'heads'",
    )
    args = parser.parse_args(argv)

    try:
        effective_dsn = _resolve_cli_dsn(args.dsn, args.config)
        if args.action == "heads":
            show_head_revisions(verbose=args.verbose)
            return 0
        if args.action == "current":
            show_current_revision(dsn=effective_dsn, verbose=args.verbose)
            return 0
        if args.action == "upgrade":
            rev = args.revision or "head"
            upgrade_database(rev, dsn=effective_dsn)
            return 0
        if args.action == "downgrade":
            if not args.revision:
                parser.error("downgrade requires an explicit target revision (e.g. 'base' or '-1')")
            downgrade_database(args.revision, dsn=effective_dsn)
            return 0
    except Exception as exc:
        print(f"pgcompany-db-upgrade error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = [
    "build_alembic_config",
    "downgrade_database",
    "main",
    "resolve_migrations_dir",
    "show_current_revision",
    "show_head_revisions",
    "upgrade_database",
]


if __name__ == "__main__":
    raise SystemExit(main())
