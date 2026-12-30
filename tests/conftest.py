"""Root pytest collection guards preventing silent marker/directory drift."""

from __future__ import annotations

from pathlib import Path

import pytest

_TESTS_ROOT = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Enforce 1:1 alignment between test directory and CI selection markers.

    ``scripts/ci_local.py pg`` selects tests via ``-m pg_integration`` / ``-m acceptance``;
    without this guard, forgetting a marker on a new integration or acceptance test would
    silently skip it while reporting a green CI run.
    """
    violations: list[str] = []
    for item in items:
        try:
            rel_parts = Path(item.path).resolve().relative_to(_TESTS_ROOT).parts
        except ValueError:
            continue
        if not rel_parts:
            continue
        bucket = rel_parts[0]
        has_pg = item.get_closest_marker("pg_integration") is not None
        has_acc = item.get_closest_marker("acceptance") is not None

        if bucket == "integration" and not has_pg:
            violations.append(f"{item.nodeid}: under tests/integration/ without @pg_integration")
        elif bucket == "acceptance" and not has_acc:
            violations.append(f"{item.nodeid}: under tests/acceptance/ without @acceptance")
        elif bucket == "unit" and (has_pg or has_acc):
            violations.append(
                f"{item.nodeid}: under tests/unit/ must not carry @pg_integration or @acceptance"
            )

    if violations:
        joined = "\n  - ".join(violations)
        raise pytest.UsageError(
            "Pytest directory/marker contract violation (prevents silent CI test skips):\n"
            f"  - {joined}"
        )
