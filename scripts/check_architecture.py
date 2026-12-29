"""Static architecture redlines, .gitignore isolation, and line-count gate (TC-04).

Enforces the six non-negotiable module boundaries of PostgreSQLCompany:
1. ``contracts/`` has zero dependencies on any other ``pgcompany.*`` layer.
2. ``agents/`` must never import ``store/`` (especially write interfaces).
3. ``evaluation/`` must never import ``kernel/`` or ``store/`` write modules.
4. ``operations/`` must never bypass ``kernel/`` by importing direct business-write store modules.
5. ``domains/`` may only depend on ``contracts/`` and ``kernel/`` (plus its own pack).
6. Core modules and Path A (``env_adapters/``) must never import Path B heavy platform modules
   or heavy web frameworks (``fastapi``, ``uvicorn``, ``starlette``).

Plus:
- Tracked runtime code (``src/``, ``scripts/``) must never perform filesystem I/O targeting
  local-only gitignored folders (``plans/``, ``docs/``, ``reports/``).
- Single-file line-count gate: ``> 800`` lines emits a warning; ``> 1,200`` lines fails CI.
"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass
from pathlib import Path

WARN_LINE_LIMIT = 800
HARD_LINE_LIMIT = 1_200

_GITIGNORED_LOCAL_DIRS: frozenset[str] = frozenset({"plans", "docs", "reports"})
_IO_CALL_NAMES: frozenset[str] = frozenset({"open", "Path", "PurePath", "PosixPath", "WindowsPath"})

_STORE_WRITE_MODULES: frozenset[str] = frozenset(
    {
        "writer",
        "kernel_repo",
        "entity_repo",
        "entity_writer",
        "commit",
        "bulk_copy",
        "snapshot_fork",
    }
)

_CORE_TOP_LAYERS: frozenset[str] = frozenset(
    {"contracts", "store", "kernel", "domains", "retrieval"}
)
_CORE_EXACT_MODULES: frozenset[str] = frozenset(
    {
        "pgcompany.simulation.observe",
        "pgcompany.agents.env_session",
        "pgcompany.evaluation.contract",
        "pgcompany.evaluation.sql_verifier",
        "pgcompany.evaluation.calibration",
    }
)

_PATH_B_PLATFORM_PREFIXES: tuple[str, ...] = (
    "pgcompany.operations",
    "pgcompany.simulation.scheduler",
    "pgcompany.simulation.barrier",
    "pgcompany.simulation.genesis",
    "pgcompany.simulation.work_supply",
    "pgcompany.simulation.arrivals",
    "pgcompany.simulation.local_clock",
    "pgcompany.agents.llm_gateway",
    "pgcompany.agents.llm_adapter",
    "pgcompany.agents.memory",
    "pgcompany.agents.context_builder",
    "pgcompany.agents.compaction",
    "pgcompany.evaluation.generators",
    "pgcompany.evaluation.slot_rewrite",
    "pgcompany.evaluation.distribution",
    "pgcompany.evaluation.suite_worker",
    "pgcompany.evaluation.scorecard",
    "pgcompany.evaluation.reliability",
    "pgcompany.evaluation.judge_calibration",
    "pgcompany.evaluation.health_report",
)

_HEAVY_PLATFORM_THIRD_PARTY: frozenset[str] = frozenset({"fastapi", "uvicorn", "starlette"})


@dataclass(frozen=True)
class Finding:
    severity: str  # "ERROR" or "WARNING"
    file: str
    line: int
    rule: str
    message: str


def _module_name_for_src_file(src_root: Path, py_file: Path) -> str:
    rel = py_file.relative_to(src_root).with_suffix("")
    parts = list(rel.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_import_targets(
    node: ast.Import | ast.ImportFrom,
    current_module: str,
    is_package_init: bool,
) -> list[str]:
    targets: list[str] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append(alias.name)
        return targets

    if node.level == 0:
        base = node.module or ""
    else:
        pkg_parts = current_module.split(".") if is_package_init else current_module.split(".")[:-1]
        up = node.level - 1
        prefix = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
        base = ".".join([*prefix, node.module]) if node.module else ".".join(prefix)

    if base:
        targets.append(base)
    for alias in node.names:
        if alias.name == "*":
            continue
        targets.append(f"{base}.{alias.name}" if base else alias.name)
    return targets


def _matches_prefix(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(f"{prefix}.")


def _is_store_write_target(target: str) -> bool:
    if not _matches_prefix(target, "pgcompany.store"):
        return False
    parts = target.split(".")
    if len(parts) < 3:
        return True
    return parts[2] in _STORE_WRITE_MODULES


def _is_core_or_path_a(module_name: str, top_layer: str) -> bool:
    return (
        top_layer in _CORE_TOP_LAYERS
        or top_layer == "env_adapters"
        or module_name in _CORE_EXACT_MODULES
    )


def _check_imports_for_module(
    rel_file: str,
    module_name: str,
    is_package_init: bool,
    tree: ast.AST,
) -> list[Finding]:
    findings: list[Finding] = []
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "pgcompany":
        return findings
    top_layer = parts[1]

    for node in ast.walk(tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        lineno = getattr(node, "lineno", 1)
        for target in _resolve_import_targets(node, module_name, is_package_init):
            # Rule 1: contracts/ has zero internal dependencies outside contracts/
            if (
                top_layer == "contracts"
                and _matches_prefix(target, "pgcompany")
                and not _matches_prefix(target, "pgcompany.contracts")
                and target != "pgcompany"
            ):
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        lineno,
                        "R1-CONTRACTS-PURE",
                        f"contracts/ must not import internal module '{target}'",
                    )
                )

            # Rule 2: agents/ must not import store/
            if top_layer == "agents" and _matches_prefix(target, "pgcompany.store"):
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        lineno,
                        "R2-AGENTS-NO-STORE",
                        f"agents/ must not import '{target}' (use simulation.observe() only)",
                    )
                )

            # Rule 3: evaluation/ must not import kernel/ or store write modules
            if top_layer == "evaluation" and (
                _matches_prefix(target, "pgcompany.kernel") or _is_store_write_target(target)
            ):
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        lineno,
                        "R3-EVAL-READONLY",
                        f"evaluation/ must not import world write path '{target}'",
                    )
                )

            # Rule 4: operations/ must not bypass kernel/ via direct store write modules
            if top_layer == "operations" and _is_store_write_target(target):
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        lineno,
                        "R4-OPS-VIA-KERNEL",
                        f"operations/ must not bypass kernel/ by importing '{target}'",
                    )
                )

            # Rule 5: domains/ may only depend on contracts/, kernel/, or its own domain pack
            if top_layer == "domains" and _matches_prefix(target, "pgcompany"):
                allowed = (
                    target in {"pgcompany", "pgcompany.domains"}
                    or _matches_prefix(target, "pgcompany.contracts")
                    or _matches_prefix(target, "pgcompany.kernel")
                )
                if not allowed and len(parts) >= 3:
                    own_pack = f"pgcompany.domains.{parts[2]}"
                    allowed = _matches_prefix(target, own_pack)
                if not allowed:
                    findings.append(
                        Finding(
                            "ERROR",
                            rel_file,
                            lineno,
                            "R5-DOMAINS-ISOLATED",
                            f"domains/ may only depend on contracts/ and kernel/, got '{target}'",
                        )
                    )

            # Rule 6: core & Path A (env_adapters) must not import Path B heavy platform modules
            if _is_core_or_path_a(module_name, top_layer):
                root_pkg = target.split(".")[0]
                if root_pkg in _HEAVY_PLATFORM_THIRD_PARTY or any(
                    _matches_prefix(target, p) for p in _PATH_B_PLATFORM_PREFIXES
                ):
                    findings.append(
                        Finding(
                            "ERROR",
                            rel_file,
                            lineno,
                            "R6-PACKAGE-DECOUPLING",
                            f"core/env module '{module_name}' must not import Path B '{target}'",
                        )
                    )

    return findings


def _check_gitignored_runtime_io(rel_file: str, tree: ast.AST) -> list[Finding]:
    """Detect filesystem I/O calls referencing local-only gitignored folders."""
    findings: list[Finding] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = ""
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        if func_name not in _IO_CALL_NAMES:
            continue

        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                parts = [p.lower() for p in Path(arg.value).parts if p not in ("", ".")]
                if parts and parts[0] in _GITIGNORED_LOCAL_DIRS:
                    findings.append(
                        Finding(
                            "ERROR",
                            rel_file,
                            getattr(node, "lineno", 1),
                            "R7-NO-GITIGNORED-IO",
                            f"Tracked runtime code must not access gitignored '{arg.value}'",
                        )
                    )
    return findings


def check_repository(
    repo_root: Path,
    *,
    warn_lines: int = WARN_LINE_LIMIT,
    max_lines: int = HARD_LINE_LIMIT,
) -> list[Finding]:
    findings: list[Finding] = []
    src_root = repo_root / "src"

    scan_dirs = [src_root, repo_root / "scripts"]
    for scan_dir in scan_dirs:
        if not scan_dir.is_dir():
            continue
        for py_file in sorted(scan_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel_file = py_file.relative_to(repo_root).as_posix()
            text = py_file.read_text(encoding="utf-8")
            line_count = len(text.splitlines())

            if line_count > max_lines:
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        line_count,
                        "R8-LINE-LIMIT",
                        f"File has {line_count} lines (hard limit is {max_lines})",
                    )
                )
            elif line_count > warn_lines:
                findings.append(
                    Finding(
                        "WARNING",
                        rel_file,
                        line_count,
                        "R8-LINE-WARN",
                        f"File has {line_count} lines (warning threshold is {warn_lines})",
                    )
                )

            tree = ast.parse(text, filename=rel_file)
            if py_file.is_relative_to(src_root):
                mod_name = _module_name_for_src_file(src_root, py_file)
                findings.extend(
                    _check_imports_for_module(
                        rel_file, mod_name, py_file.name == "__init__.py", tree
                    )
                )

            if py_file.name != "check_architecture.py":
                findings.extend(_check_gitignored_runtime_io(rel_file, tree))

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Enforce PostgreSQLCompany architecture redlines.")
    parser.add_argument("--root", default=".", help="Repository root path")
    parser.add_argument("--warn-lines", type=int, default=WARN_LINE_LIMIT)
    parser.add_argument("--max-lines", type=int, default=HARD_LINE_LIMIT)
    args = parser.parse_args(argv)

    repo_root = Path(args.root).resolve()
    findings = check_repository(
        repo_root,
        warn_lines=args.warn_lines,
        max_lines=args.max_lines,
    )

    errors = [f for f in findings if f.severity == "ERROR"]
    warnings = [f for f in findings if f.severity == "WARNING"]

    for item in warnings:
        print(f"[WARNING] {item.file}:{item.line} ({item.rule}) {item.message}")
    for item in errors:
        print(f"[ERROR]   {item.file}:{item.line} ({item.rule}) {item.message}", file=sys.stderr)

    if errors:
        print(
            f"Architecture check FAILED: {len(errors)} error(s), {len(warnings)} warning(s).",
            file=sys.stderr,
        )
        return 1

    print(f"Architecture check PASSED (0 errors, {len(warnings)} warning(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
