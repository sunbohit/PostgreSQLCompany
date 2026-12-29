"""Pure data contracts and strict versioned configuration models."""

from pgcompany.contracts.config import (
    CURRENT_CONFIG_SCHEMA_VERSION,
    AppConfig,
    BudgetConfig,
    ConfigMigrationResult,
    ConfigValidationError,
    DatabaseConfig,
    StorageConfig,
    WorldDefaultsConfig,
    load_config,
    migrate_config_dict,
    migrate_config_file,
)

__all__ = [
    "CURRENT_CONFIG_SCHEMA_VERSION",
    "AppConfig",
    "BudgetConfig",
    "ConfigMigrationResult",
    "ConfigValidationError",
    "DatabaseConfig",
    "StorageConfig",
    "WorldDefaultsConfig",
    "load_config",
    "migrate_config_dict",
    "migrate_config_file",
]
