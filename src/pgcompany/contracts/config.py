"""Strict versioned configuration models and value-preserving migration CLI.

Design invariants (TC-03 / ADR-0001):
1. Single source of truth: Pydantic v2 models define all defaults and constraints.
2. Fail-closed parsing: ``extra="forbid"`` rejects any unknown or typo key; retired keys
   raise explicit rename diagnostics rather than silently falling back to defaults.
3. Git-tracked runtime boundary: runtime storage paths must never point into local-only
   gitignored documentation/planning folders (``plans/``, ``internal-docs/``, ``reports/``,
   ``papers/``).
4. Value-preserving migration: ``migrate_config_file(..., dry_run=True)`` previews exact
   renames without mutating disk, and refuses to drop unknown unmapped keys.
"""

from __future__ import annotations

import argparse
import copy
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from pgcompany.contracts._llm_config import (
    LLMAuthConfig,
    LLMAuthKind,
    LLMCacheStyle,
    LLMConfig,
    LLMDialect,
    LLMPricingConfig,
    LLMProfileCapabilities,
    LLMProfileConfig,
    LLMProviderConfig,
    LLMUrlStyle,
    MaxTokensField,
)

CURRENT_CONFIG_SCHEMA_VERSION: int = 2
MAX_PG_INLINE_BINARY_BYTES: int = 65_536
_FORBIDDEN_GITIGNORED_ROOTS: frozenset[str] = frozenset(
    {"plans", "internal-docs", "reports", "papers"}
)

# Explicit v1 -> v2 key renames. Retired keys are rejected at load time and migrated
# losslessly by ``migrate_config_dict``.
RETIRED_KEY_RENAMES: dict[tuple[str, ...], tuple[str, ...]] = {
    ("database", "dsn"): ("database", "pooled_dsn"),
    ("storage", "binary_dir"): ("storage", "cas_root"),
    ("company_defaults", "revocation_policy"): ("company_defaults", "memory_revocation_mode"),
}


class ConfigValidationError(ValueError):
    """Raised when configuration parsing, validation, or migration violates the contract."""


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _reject_gitignored_doc_path(raw_path: str, field_name: str) -> str:
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty path")
    parts = [part.lower() for part in Path(cleaned).parts if part not in ("", ".")]
    if parts and parts[0] in _FORBIDDEN_GITIGNORED_ROOTS:
        raise ValueError(f"{field_name} must not point into gitignored local folder '{parts[0]}/'")
    return cleaned


class DatabaseConfig(_StrictModel):
    direct_dsn: str = Field(
        default="postgresql://pgcompany_admin:pgcompany_admin_dev@127.0.0.1:5432/pgcompany",
        min_length=1,
    )
    pooled_dsn: str = Field(
        default="postgresql://pgcompany_app:pgcompany_app_dev@127.0.0.1:6432/pgcompany",
        min_length=1,
    )
    idle_in_transaction_timeout_ms: int = Field(default=5_000, ge=500, le=30_000)
    statement_timeout_ms: int = Field(default=15_000, ge=1_000, le=60_000)
    pool_min_size: int = Field(default=2, ge=1, le=100)
    pool_max_size: int = Field(default=20, ge=1, le=500)
    prepare_threshold: int | None = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _validate_pool_bounds(self) -> DatabaseConfig:
        if self.pool_min_size > self.pool_max_size:
            raise ValueError("pool_min_size cannot exceed pool_max_size")
        return self


class StorageConfig(_StrictModel):
    cas_root: str = Field(default=".local-data/cas")
    max_inline_binary_bytes: int = Field(
        default=MAX_PG_INLINE_BINARY_BYTES,
        ge=1,
        le=MAX_PG_INLINE_BINARY_BYTES,
    )
    log_spool_dir: str = Field(default=".local-data/log_spool")
    log_spool_max_bytes: int = Field(default=256 * 1024 * 1024, ge=65_536)

    @field_validator("cas_root", "log_spool_dir")
    @classmethod
    def _validate_runtime_dir(cls, value: str, info: Any) -> str:
        return _reject_gitignored_doc_path(value, str(info.field_name))


class CompanyDefaultsConfig(_StrictModel):
    domain_pack: str = Field(default="knowledge_collab", min_length=1)
    policy_version: str = Field(default="v1", min_length=1)
    memory_revocation_mode: Literal["strict_revoke", "human_like"] = "strict_revoke"
    barrier_timeout_policy: Literal["halt", "skip_with_disclosure"] = "halt"
    max_actors_per_company: int = Field(default=500, ge=1, le=5_000)


class BudgetConfig(_StrictModel):
    mode: Literal["stub_zero_cost", "live_llm"] = "stub_zero_cost"
    max_usd_per_company: float | None = Field(default=0.0, ge=0.0)
    max_tokens_per_company: int | None = Field(default=0, ge=0)
    cached_token_weight: float = Field(default=0.1, ge=0.0, le=1.0)
    strict_raw_tokens: bool = False

    @model_validator(mode="after")
    def _validate_live_llm_caps(self) -> BudgetConfig:
        if self.mode == "live_llm":
            if self.max_usd_per_company is None or self.max_usd_per_company <= 0:
                raise ValueError("live_llm mode requires an explicit positive max_usd_per_company")
            if self.max_tokens_per_company is None or self.max_tokens_per_company <= 0:
                raise ValueError(
                    "live_llm mode requires an explicit positive max_tokens_per_company"
                )
        return self


class AppConfig(_StrictModel):
    config_version: int = Field(
        default=CURRENT_CONFIG_SCHEMA_VERSION,
        ge=CURRENT_CONFIG_SCHEMA_VERSION,
        le=CURRENT_CONFIG_SCHEMA_VERSION,
    )
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    company_defaults: CompanyDefaultsConfig = Field(default_factory=CompanyDefaultsConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    llm: LLMConfig | None = None

    @model_validator(mode="after")
    def _validate_live_llm_requires_llm_section(self) -> AppConfig:
        if self.budget.mode == "live_llm" and self.llm is None:
            raise ValueError(
                "budget.mode='live_llm' requires an explicit 'llm' configuration section"
            )
        return self


def _has_nested_key(data: Mapping[str, Any], path: tuple[str, ...]) -> bool:
    cur: Any = data
    for segment in path:
        if not isinstance(cur, Mapping) or segment not in cur:
            return False
        cur = cur[segment]
    return True


def _detect_retired_keys(data: Mapping[str, Any]) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    found: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    for old_path, new_path in RETIRED_KEY_RENAMES.items():
        if _has_nested_key(data, old_path):
            found.append((old_path, new_path))
    return found


def parse_config_dict(raw: Any) -> AppConfig:
    """Validate a raw mapping into an immutable ``AppConfig`` with zero silent fallbacks."""
    if not isinstance(raw, Mapping):
        raise ConfigValidationError("Configuration root must be a YAML mapping")

    retired = _detect_retired_keys(raw)
    if retired:
        details = "; ".join(
            f"'{'.'.join(old)}' was renamed to '{'.'.join(new)}'" for old, new in retired
        )
        raise ConfigValidationError(
            f"Retired configuration key(s) detected: {details}. "
            "Run 'pgcompany-config-migrate --dry-run <file>' to migrate while preserving values."
        )

    raw_version = raw.get("config_version")
    if type(raw_version) is int and raw_version < CURRENT_CONFIG_SCHEMA_VERSION:
        raise ConfigValidationError(
            f"Outdated config_version={raw_version} (expected {CURRENT_CONFIG_SCHEMA_VERSION}). "
            "Run 'pgcompany-config-migrate --dry-run <file>' to upgrade."
        )

    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigValidationError(f"Invalid configuration:\n{exc}") from exc


def load_config(path: str | Path) -> AppConfig:
    """Load and strictly validate a YAML configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise ConfigValidationError(f"Configuration file not found: {cfg_path}")
    try:
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigValidationError(f"Failed to parse YAML in {cfg_path}: {exc}") from exc
    return parse_config_dict(loaded)


@dataclass(frozen=True)
class ConfigMigrationResult:
    from_version: int
    to_version: int
    applied_renames: tuple[tuple[str, str], ...]
    migrated_dict: dict[str, Any]
    validated_config: AppConfig
    wrote_file: bool


def _pop_nested(data: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = data
    for segment in path[:-1]:
        cur = cur[segment]
    return cur.pop(path[-1])


def _set_nested(data: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cur: Any = data
    for segment in path[:-1]:
        nxt = cur.get(segment)
        if nxt is None:
            nxt = {}
            cur[segment] = nxt
        if not isinstance(nxt, dict):
            raise ConfigValidationError(f"Cannot set '{'.'.join(path)}': parent is not a mapping")
        cur = nxt
    if path[-1] in cur:
        raise ConfigValidationError(
            f"Migration conflict: both old and new key exist for '{'.'.join(path)}'"
        )
    cur[path[-1]] = value


def migrate_config_dict(raw: Mapping[str, Any]) -> ConfigMigrationResult:
    """Migrate a v1/v2 config mapping to ``CURRENT_CONFIG_SCHEMA_VERSION`` preserving all values."""
    if not isinstance(raw, Mapping):
        raise ConfigValidationError("Configuration root must be a YAML mapping")

    working: dict[str, Any] = copy.deepcopy(dict(raw))
    raw_version = working.get("config_version", 1)
    if type(raw_version) is not int:
        raise ConfigValidationError("config_version must be an integer")
    if raw_version > CURRENT_CONFIG_SCHEMA_VERSION:
        raise ConfigValidationError(
            f"Unsupported future config_version={raw_version} "
            f"(max supported {CURRENT_CONFIG_SCHEMA_VERSION})"
        )
    if raw_version < 1:
        raise ConfigValidationError(f"Invalid config_version={raw_version}")

    applied: list[tuple[str, str]] = []
    if raw_version == 1:
        for old_path, new_path in RETIRED_KEY_RENAMES.items():
            if _has_nested_key(working, old_path):
                value = _pop_nested(working, old_path)
                _set_nested(working, new_path, value)
                applied.append((".".join(old_path), ".".join(new_path)))
        working["config_version"] = CURRENT_CONFIG_SCHEMA_VERSION

    # Validate migrated output strictly so unmapped unknown keys are never silently dropped.
    validated = parse_config_dict(working)
    return ConfigMigrationResult(
        from_version=raw_version,
        to_version=CURRENT_CONFIG_SCHEMA_VERSION,
        applied_renames=tuple(applied),
        migrated_dict=working,
        validated_config=validated,
        wrote_file=False,
    )


def migrate_config_file(
    path: str | Path,
    *,
    dry_run: bool = True,
    output_path: str | Path | None = None,
) -> ConfigMigrationResult:
    """Migrate a YAML configuration file with mandatory value preservation and ``--dry-run``."""
    src_path = Path(path)
    if not src_path.is_file():
        raise ConfigValidationError(f"Configuration file not found: {src_path}")
    try:
        loaded = yaml.safe_load(src_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigValidationError(f"Failed to parse YAML in {src_path}: {exc}") from exc

    result = migrate_config_dict(loaded)
    if dry_run:
        return result

    target = Path(output_path) if output_path is not None else src_path
    rendered = yaml.safe_dump(result.migrated_dict, sort_keys=False, allow_unicode=True)
    target.write_text(rendered, encoding="utf-8")
    return ConfigMigrationResult(
        from_version=result.from_version,
        to_version=result.to_version,
        applied_renames=result.applied_renames,
        migrated_dict=result.migrated_dict,
        validated_config=result.validated_config,
        wrote_file=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pgcompany-config-migrate",
        description="Migrate PostgreSQLCompany YAML configuration files while preserving values.",
    )
    parser.add_argument("config_file", help="Path to YAML configuration file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview migration and validate output without modifying files on disk",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output path (defaults to in-place update when not --dry-run)",
    )
    args = parser.parse_args(argv)

    try:
        res = migrate_config_file(args.config_file, dry_run=args.dry_run, output_path=args.output)
    except ConfigValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mode = "DRY-RUN" if args.dry_run else "APPLIED"
    print(f"[{mode}] config_version: {res.from_version} -> {res.to_version}")
    if res.applied_renames:
        for old_key, new_key in res.applied_renames:
            print(f"  rename: {old_key} -> {new_key}")
    else:
        print("  no key renames required")
    return 0


__all__ = [
    "CURRENT_CONFIG_SCHEMA_VERSION",
    "MAX_PG_INLINE_BINARY_BYTES",
    "RETIRED_KEY_RENAMES",
    "AppConfig",
    "BudgetConfig",
    "CompanyDefaultsConfig",
    "ConfigMigrationResult",
    "ConfigValidationError",
    "DatabaseConfig",
    "LLMAuthConfig",
    "LLMAuthKind",
    "LLMCacheStyle",
    "LLMConfig",
    "LLMDialect",
    "LLMPricingConfig",
    "LLMProfileCapabilities",
    "LLMProfileConfig",
    "LLMProviderConfig",
    "LLMUrlStyle",
    "MaxTokensField",
    "StorageConfig",
    "load_config",
    "main",
    "migrate_config_dict",
    "migrate_config_file",
    "parse_config_dict",
]


if __name__ == "__main__":
    raise SystemExit(main())
