"""Unit tests for TC-03 strict versioned configuration & infra file contracts."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from pgcompany.contracts.config import (
    CURRENT_CONFIG_SCHEMA_VERSION,
    AppConfig,
    ConfigValidationError,
    load_config,
    main,
    migrate_config_file,
    parse_config_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_load_tracked_example_config_matches_schema_defaults() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "local.example.yaml")
    defaults = AppConfig()
    assert cfg.config_version == CURRENT_CONFIG_SCHEMA_VERSION
    assert cfg == defaults

    llm_cfg = load_config(REPO_ROOT / "configs" / "llm.example.yaml")
    assert llm_cfg.budget.mode == "live_llm"
    assert llm_cfg.llm is not None
    assert "actor_default" in llm_cfg.llm.roles


def test_top_level_unknown_key_is_strictly_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_top.yaml"
    bad_file.write_text("config_version: 2\ntypo_section:\n  x: 1\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="typo_section"):
        load_config(bad_file)


def test_nested_unknown_key_is_strictly_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_nested.yaml"
    bad_file.write_text(
        "config_version: 2\ndatabase:\n  pooled_dsn: postgresql://u:p@127.0.0.1:6432/db\n"
        "  unknwon_timeout: 5000\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigValidationError, match="unknwon_timeout"):
        load_config(bad_file)


def test_retired_key_is_rejected_with_rename_hint(tmp_path: Path) -> None:
    old_file = tmp_path / "v1_retired.yaml"
    old_file.write_text(
        "config_version: 1\ndatabase:\n  dsn: postgresql://u:p@127.0.0.1:6432/custom\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigValidationError) as exc_info:
        load_config(old_file)
    msg = str(exc_info.value)
    assert "database.dsn" in msg
    assert "database.pooled_dsn" in msg
    assert "--dry-run" in msg


def test_bool_config_version_is_rejected_as_type_error() -> None:
    with pytest.raises(ConfigValidationError) as exc_info:
        parse_config_dict({"config_version": False})
    assert "Outdated config_version" not in str(exc_info.value)


def test_inline_binary_limit_enforces_64kb_redline() -> None:
    with pytest.raises(ConfigValidationError, match="max_inline_binary_bytes"):
        parse_config_dict(
            {
                "config_version": 2,
                "storage": {"max_inline_binary_bytes": 65_537},
            }
        )


def test_live_llm_mode_requires_explicit_positive_budget_caps() -> None:
    with pytest.raises(ConfigValidationError, match="max_usd_per_company"):
        parse_config_dict({"config_version": 2, "budget": {"mode": "live_llm"}})

    with pytest.raises(ConfigValidationError, match="max_tokens_per_company"):
        parse_config_dict(
            {
                "config_version": 2,
                "budget": {
                    "mode": "live_llm",
                    "max_usd_per_company": 10.0,
                    "max_tokens_per_company": 0,
                },
            }
        )

    # live_llm mode MUST also declare an explicit llm configuration section (Plan 07 #4)
    with pytest.raises(ConfigValidationError, match="llm"):
        parse_config_dict(
            {
                "config_version": 2,
                "budget": {
                    "mode": "live_llm",
                    "max_usd_per_company": 10.0,
                    "max_tokens_per_company": 200_000,
                },
            }
        )

    valid = parse_config_dict(
        {
            "config_version": 2,
            "budget": {
                "mode": "live_llm",
                "max_usd_per_company": 10.0,
                "max_tokens_per_company": 200_000,
            },
            "llm": {
                "providers": {
                    "local": {
                        "dialect": "openai_chat",
                        "base_url": "http://127.0.0.1:8000/v1",
                        "auth": {"kind": "none"},
                    }
                },
                "profiles": {"p1": {"provider": "local", "model": "qwen2.5"}},
                "roles": {"actor_default": "p1"},
            },
        }
    )
    assert valid.budget.max_usd_per_company == 10.0
    assert valid.budget.max_tokens_per_company == 200_000
    assert valid.llm is not None


@pytest.mark.parametrize(
    "bad_dir", ["plans/cas", "internal-docs/blobs", "reports/spool", "papers/drafts"]
)
def test_runtime_storage_rejects_gitignored_doc_folders(bad_dir: str) -> None:
    with pytest.raises(ConfigValidationError, match="gitignored"):
        parse_config_dict({"config_version": 2, "storage": {"cas_root": bad_dir}})


def test_migration_dry_run_preserves_values_without_modifying_file(tmp_path: Path) -> None:
    v1_yaml = (
        "config_version: 1\n"
        "database:\n"
        "  dsn: postgresql://custom_app:secret@127.0.0.1:6432/custom_db\n"
        "storage:\n"
        "  binary_dir: .local-data/custom_cas\n"
        "company_defaults:\n"
        "  revocation_policy: human_like\n"
    )
    cfg_file = tmp_path / "legacy.yaml"
    cfg_file.write_text(v1_yaml, encoding="utf-8")

    res = migrate_config_file(cfg_file, dry_run=True)
    assert res.from_version == 1
    assert res.to_version == 2
    assert res.wrote_file is False
    assert cfg_file.read_text(encoding="utf-8") == v1_yaml
    assert res.validated_config.database.pooled_dsn == (
        "postgresql://custom_app:secret@127.0.0.1:6432/custom_db"
    )
    assert res.validated_config.storage.cas_root == ".local-data/custom_cas"
    assert res.validated_config.company_defaults.memory_revocation_mode == "human_like"


def test_migration_apply_and_cli_exit_codes(tmp_path: Path) -> None:
    cfg_file = tmp_path / "legacy_cli.yaml"
    cfg_file.write_text(
        "config_version: 1\ndatabase:\n  dsn: postgresql://app:pw@127.0.0.1:6432/appdb\n",
        encoding="utf-8",
    )

    assert main(["--dry-run", str(cfg_file)]) == 0
    assert "dsn:" in cfg_file.read_text(encoding="utf-8")

    assert main([str(cfg_file)]) == 0
    migrated = load_config(cfg_file)
    assert migrated.database.pooled_dsn == "postgresql://app:pw@127.0.0.1:6432/appdb"


def test_migration_refuses_to_silently_drop_unknown_keys(tmp_path: Path) -> None:
    cfg_file = tmp_path / "legacy_bad.yaml"
    cfg_file.write_text(
        "config_version: 1\ndatabase:\n  dsn: postgresql://a:b@127.0.0.1:6432/db\n"
        "  mystery_knob: 42\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigValidationError, match="mystery_knob"):
        migrate_config_file(cfg_file, dry_run=True)
    assert main(["--dry-run", str(cfg_file)]) == 1


def test_docker_compose_and_init_sql_contracts() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]

    for svc_name in ("postgres", "pgbouncer"):
        svc = services[svc_name]
        assert "@sha256:" in svc["image"], f"{svc_name} image must be pinned by sha256 digest"
        assert re.search(r"@sha256:[0-9a-f]{64}$", svc["image"])
        assert "healthcheck" in svc

    assert services["pgbouncer"]["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert services["pgbouncer"]["environment"]["POOL_MODE"] == "transaction"

    init_sql = (REPO_ROOT / "infra" / "postgres" / "init.sql").read_text(encoding="utf-8")
    for ext in ("btree_gist", "intarray", "vector", "pg_search"):
        assert f"CREATE EXTENSION IF NOT EXISTS {ext}" in init_sql
    assert "idle_in_transaction_session_timeout = '5s'" in init_sql
    assert "statement_timeout = '15s'" in init_sql
    assert "CREATE TABLE" not in init_sql.upper()
