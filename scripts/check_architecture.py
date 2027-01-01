"""Static architecture redlines, .gitignore isolation, and line-count gate (TC-04 / TC-05).

Enforces the six non-negotiable module boundaries of PostgreSQLCompany using strict whitelists
(fail-closed by default when new modules are added):
1. ``contracts/`` has zero dependencies on any other ``pgcompany.*`` layer.
2. ``agents/`` must never import ``store/`` (especially write interfaces).
3. ``evaluation/`` must never import ``kernel/`` or any non-readonly ``store/`` module.
4. ``operations/`` must never bypass ``kernel/`` via non-readonly ``store/`` modules.
5. ``domains/`` may only depend on ``contracts/`` and ``kernel/`` (plus its own pack).
6. Core modules may only import core whitelist modules (never ``env_adapters`` or Path B);
   Path A (``env_adapters/``) may only import core whitelist + ``env_adapters/``; neither may
   import heavy web frameworks (``fastapi``, ``uvicorn``, ``starlette``).

Plus:
- Tracked runtime code (``src/``, ``scripts/``) must never perform filesystem I/O targeting
  local-only gitignored folders (``plans/``, ``internal-docs/``, ``reports/``, ``papers/``),
  checking both positional and keyword arguments.
- Single-file line-count gate: ``> 800`` lines emits a warning; ``> 1,200`` lines fails CI.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

WARN_LINE_LIMIT = 800
HARD_LINE_LIMIT = 1_200

_GITIGNORED_LOCAL_DIRS: frozenset[str] = frozenset({"plans", "internal-docs", "reports", "papers"})
_IO_CALL_NAMES: frozenset[str] = frozenset({"open", "Path", "PurePath", "PosixPath", "WindowsPath"})

# Explicit read-only / infrastructure whitelist inside pgcompany.store.
# Any other pgcompany.store.<submodule> (including cas and future write repos) is treated as
# write-capable so evaluation/ and operations/ cannot bypass kernel/ or mutate storage directly.
_STORE_READONLY_MODULES: frozenset[str] = frozenset(
    {
        "pool",
        "readonly",
        "_exploration_reads",
        "_directory_reads",
        "tool_queries",
        "inspector_queries",
        "_story_queries",
        "_director_diag_queries",
        "health_queries",
        "_health_material_queries",
        "_archive_parquet",
        "_archive_verify",
        "export_queries",
        "_overlay_reads",
        "_overlay_tool_reads",
        "_overlay_verify",
        "verify_queries",
        "log_segments",
        "_log_object_store",
        "_log_reader",
        "_log_spool",
        "store_map",
    }
)

# Layer-4 Verification Metadata store modules (touch ONLY task_cases, NEVER Layer 1-3 company
# state): allowed ONLY for pgcompany.evaluation; strictly forbidden for operations/ & Director!
_STORE_EVAL_METADATA_MODULES: frozenset[str] = frozenset({"task_cases_repo"})

_FORBIDDEN_DIRECTOR_TRANSITIVE_PREFIXES: tuple[str, ...] = (
    "pgcompany.evaluation",
    "pgcompany.store.verify_queries",
    "pgcompany.store.task_cases_repo",
)
_TASK_CASES_SQL_RE = re.compile(
    r"\b(?:from|join|into|update|table)\s+(?:public\.)?task_cases\b",
    flags=re.IGNORECASE,
)
_TYPE_IGNORE_RE = re.compile(r"#\s*type:\s*ignore\b")

_CORE_TOP_LAYERS: frozenset[str] = frozenset(
    {"contracts", "prompts", "store", "kernel", "domains", "retrieval"}
)
_CORE_EXACT_MODULES: frozenset[str] = frozenset(
    {
        "pgcompany.simulation.observe",
        "pgcompany.agents._session_helpers",
        "pgcompany.agents.env_session",
        "pgcompany.evaluation.contract",
        "pgcompany.evaluation.sql_verifier",
        "pgcompany.evaluation._refusal_guards",
        "pgcompany.evaluation._verifier_guards",
        "pgcompany.evaluation.calibration",
    }
)

_HEAVY_PLATFORM_THIRD_PARTY: frozenset[str] = frozenset({"fastapi", "uvicorn", "starlette"})
_LLM_TRANSPORT_THIRD_PARTY: frozenset[str] = frozenset({"httpx", "openai", "anthropic", "litellm"})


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
    """Resolve concrete imported targets without emitting misleading parent-package false hits.

    Example: ``from pgcompany.simulation import observe`` yields
    ``["pgcompany.simulation.observe"]`` (NOT bare ``"pgcompany.simulation"``), whereas
    ``["pgcompany.simulation"]`` and ``from pgcompany.simulation import *`` yields
    ``["pgcompany.simulation"]``.
    """
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]

    if node.level == 0:
        base = node.module or ""
    else:
        pkg_parts = current_module.split(".") if is_package_init else current_module.split(".")[:-1]
        up = node.level - 1
        prefix = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
        base = ".".join([*prefix, node.module]) if node.module else ".".join(prefix)

    targets: list[str] = []
    for alias in node.names:
        if alias.name == "*":
            if base:
                targets.append(base)
            continue
        targets.append(f"{base}.{alias.name}" if base else alias.name)
    if not targets and base:
        targets.append(base)
    return targets


def _matches_prefix(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(f"{prefix}.")


def _is_disallowed_store_target(target: str, *, allow_eval_metadata: bool = False) -> bool:
    """Fail-closed check: only explicitly whitelisted readonly store submodules are permitted."""
    if not _matches_prefix(target, "pgcompany.store"):
        return False
    parts = target.split(".")
    if len(parts) < 3:
        return True
    allowed = (
        _STORE_READONLY_MODULES | _STORE_EVAL_METADATA_MODULES
        if allow_eval_metadata
        else _STORE_READONLY_MODULES
    )
    return parts[2] not in allowed


def _is_core_module(module_name: str, top_layer: str) -> bool:
    return top_layer in _CORE_TOP_LAYERS or module_name in _CORE_EXACT_MODULES


def _is_allowed_pgcompany_import_for_core(target: str) -> bool:
    if target == "pgcompany":
        return True
    parts = target.split(".")
    if len(parts) >= 2 and parts[0] == "pgcompany" and parts[1] in _CORE_TOP_LAYERS:
        return True
    return any(_matches_prefix(target, exact) for exact in _CORE_EXACT_MODULES)


def _check_imports_for_module(
    rel_file: str,
    module_name: str,
    raw_imports: list[tuple[int, str]],
) -> list[Finding]:
    findings: list[Finding] = []
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "pgcompany":
        return findings
    top_layer = parts[1]

    for lineno, target in raw_imports:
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

        # Rule 2: agents/ must not import store/ or raw HTTP/LLM/web transport SDKs
        if top_layer == "agents":
            root_pkg = target.split(".")[0]
            if _matches_prefix(target, "pgcompany.store"):
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        lineno,
                        "R2-AGENTS-NO-STORE",
                        f"agents/ must not import '{target}' (use simulation.observe() only)",
                    )
                )
            elif root_pkg in (_LLM_TRANSPORT_THIRD_PARTY | _HEAVY_PLATFORM_THIRD_PARTY):
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        lineno,
                        "R2-AGENTS-NO-TRANSPORT",
                        (
                            f"agents/ must not import transport/web package '{target}' "
                            "(route all LLM calls through pgcompany.contracts.llm.LLMProvider)"
                        ),
                    )
                )

        # Rule 3: evaluation/ must not import kernel/ or non-readonly enterprise store/ modules
        # (Layer-4 task_cases_repo is allowed strictly for evaluation metadata persistence)
        if top_layer == "evaluation" and (
            _matches_prefix(target, "pgcompany.kernel")
            or _is_disallowed_store_target(target, allow_eval_metadata=True)
        ):
            findings.append(
                Finding(
                    "ERROR",
                    rel_file,
                    lineno,
                    "R3-EVAL-READONLY",
                    f"evaluation/ must not import company write path '{target}'",
                )
            )

        # Rule 4: operations/ must not bypass kernel/ via non-readonly store/ modules
        if top_layer == "operations" and _is_disallowed_store_target(target):
            findings.append(
                Finding(
                    "ERROR",
                    rel_file,
                    lineno,
                    "R4-OPS-VIA-KERNEL",
                    f"operations/ must not bypass kernel/ by importing '{target}'",
                )
            )

        # Rule 5: domains/ may only depend on contracts/, kernel/, or its own domain pack.
        # The top-level package facade ``pgcompany.domains`` (__init__.py) may register
        # built-in subpacks, while each concrete pack remains isolated from sibling packs.
        if top_layer == "domains" and _matches_prefix(target, "pgcompany"):
            allowed = (
                target in {"pgcompany", "pgcompany.domains"}
                or _matches_prefix(target, "pgcompany.domains._common")
                or _matches_prefix(target, "pgcompany.contracts")
                or _matches_prefix(target, "pgcompany.kernel")
                or (
                    module_name == "pgcompany.domains"
                    and _matches_prefix(target, "pgcompany.domains")
                )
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

        # Rule 6 (Whitelist): core modules may only import core whitelist;
        # Path A (env_adapters) may only import core whitelist + env_adapters.
        # Neither core nor env_adapters may depend on heavy web frameworks or HTTP/LLM SDKs.
        is_core = _is_core_module(module_name, top_layer)
        is_path_a = top_layer == "env_adapters"
        if is_core or is_path_a:
            root_pkg = target.split(".")[0]
            if root_pkg in (_HEAVY_PLATFORM_THIRD_PARTY | _LLM_TRANSPORT_THIRD_PARTY):
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        lineno,
                        "R6-PACKAGE-DECOUPLING",
                        f"core/env module '{module_name}' must not import '{target}'",
                    )
                )
            elif _matches_prefix(target, "pgcompany"):
                allowed_pkg = _is_allowed_pgcompany_import_for_core(target) or (
                    is_path_a and _matches_prefix(target, "pgcompany.env_adapters")
                )
                if not allowed_pkg:
                    findings.append(
                        Finding(
                            "ERROR",
                            rel_file,
                            lineno,
                            "R6-PACKAGE-DECOUPLING",
                            f"core/env module '{module_name}' cannot import '{target}'",
                        )
                    )

        # Rule 9: pgcompany.llm is a pure neutral transport layer (only contracts/ + llm/)
        if top_layer == "llm":
            root_pkg = target.split(".")[0]
            if root_pkg in _HEAVY_PLATFORM_THIRD_PARTY:
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        lineno,
                        "R9-LLM-PURE-TRANSPORT",
                        f"llm/ must not import heavy platform framework '{target}'",
                    )
                )
            elif _matches_prefix(target, "pgcompany"):
                allowed_llm = (
                    target == "pgcompany"
                    or _matches_prefix(target, "pgcompany.contracts")
                    or _matches_prefix(target, "pgcompany.llm")
                )
                if not allowed_llm:
                    findings.append(
                        Finding(
                            "ERROR",
                            rel_file,
                            lineno,
                            "R9-LLM-PURE-TRANSPORT",
                            f"llm/ may only depend on contracts/ and llm/, got '{target}'",
                        )
                    )

        # Rule 10: pgcompany.prompts is a pure stdlib leaf asset package (zero internal deps)
        if (
            top_layer == "prompts"
            and _matches_prefix(target, "pgcompany")
            and not _matches_prefix(target, "pgcompany.prompts")
            and target != "pgcompany"
        ):
            findings.append(
                Finding(
                    "ERROR",
                    rel_file,
                    lineno,
                    "R10-PROMPTS-PURE",
                    f"prompts/ must not import internal module '{target}'",
                )
            )

        # Rule 12: pgcompany.store is the strict bottom persistence layer (only contracts/ & store/)
        if (
            top_layer == "store"
            and _matches_prefix(target, "pgcompany")
            and target != "pgcompany"
            and not _matches_prefix(target, "pgcompany.contracts")
            and not _matches_prefix(target, "pgcompany.store")
        ):
            findings.append(
                Finding(
                    "ERROR",
                    rel_file,
                    lineno,
                    "R12-STORE-BOTTOM-LAYER",
                    f"store/ must stay bottom-layer (only contracts/ and store/), got '{target}'",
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

        candidate_exprs: list[ast.expr] = list(node.args) + [kw.value for kw in node.keywords]
        for expr in candidate_exprs:
            if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                parts = [p.lower() for p in Path(expr.value).parts if p not in ("", ".")]
                if parts and parts[0] in _GITIGNORED_LOCAL_DIRS:
                    findings.append(
                        Finding(
                            "ERROR",
                            rel_file,
                            getattr(node, "lineno", 1),
                            "R7-NO-GITIGNORED-IO",
                            f"Tracked runtime code must not access gitignored '{expr.value}'",
                        )
                    )
    return findings


def _is_director_or_inspector_module(module_name: str) -> bool:
    parts = module_name.split(".")
    if len(parts) < 3 or parts[0] != "pgcompany":
        return False
    if parts[1] == "operations":
        leaf = parts[2]
        return leaf in {"director", "inspector", "exporter", "story_viewer"} or leaf.startswith(
            (
                "_director",
                "_inspector",
                "_exporter",
                "_story",
                "_visibility",
                "director_",
                "inspector_",
                "exporter_",
                "story_",
            )
        )
    return module_name in {
        "pgcompany.store.inspector_queries",
        "pgcompany.store._story_queries",
        "pgcompany.store._director_diag_queries",
        "pgcompany.store.export_queries",
        "pgcompany.simulation._visibility_gap",
        "pgcompany.simulation._blockage_diag",
    }


def _resolve_import_module_edge(target: str, known_modules: set[str]) -> str | None:
    """Resolve an import target (e.g. ``pgcompany.a.b.func``) to its containing module."""
    cur = target
    while cur:
        if cur in known_modules:
            return cur
        if "." not in cur:
            return None
        cur = cur.rsplit(".", 1)[0]
    return None


def _check_director_no_eval_secrets(
    module_files: dict[str, str],
    module_imports: dict[str, list[tuple[int, str]]],
    module_trees: dict[str, ast.AST],
) -> list[Finding]:
    """Enforce TC-18 stop condition: ZERO direct or transitive path to evaluation/task_cases."""
    findings: list[Finding] = []
    known_modules = set(module_files.keys())

    adjacency: dict[str, list[str]] = {}
    for mod, raw_targets in module_imports.items():
        neighbors: list[str] = []
        for _ln, target in raw_targets:
            if any(_matches_prefix(target, bad) for bad in _FORBIDDEN_DIRECTOR_TRANSITIVE_PREFIXES):
                neighbors.append(target)
                continue
            resolved = _resolve_import_module_edge(target, known_modules)
            if resolved is not None and resolved != mod:
                neighbors.append(resolved)
        adjacency[mod] = neighbors

    for root_mod in sorted(known_modules):
        if not _is_director_or_inspector_module(root_mod):
            continue
        rel_file = module_files[root_mod]

        # 1. Direct & transitive BFS over the full src/pgcompany module import graph
        queue: deque[tuple[str, list[str]]] = deque([(root_mod, [root_mod])])
        visited: set[str] = {root_mod}
        found_bad_paths: list[str] = []
        while queue:
            cur_mod, chain = queue.popleft()
            for nxt in adjacency.get(cur_mod, ()):
                if any(
                    _matches_prefix(nxt, bad) for bad in _FORBIDDEN_DIRECTOR_TRANSITIVE_PREFIXES
                ):
                    found_bad_paths.append(" -> ".join([*chain, nxt]))
                    continue
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, [*chain, nxt]))

        for bad_chain in sorted(set(found_bad_paths)):
            findings.append(
                Finding(
                    "ERROR",
                    rel_file,
                    1,
                    "R11-DIRECTOR-NO-EVAL-SECRETS",
                    f"Director/Inspector module reaches forbidden evaluation path: {bad_chain}",
                )
            )

        # 2. Block SQL queries referencing hidden task_cases table
        tree = module_trees[root_mod]
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and _TASK_CASES_SQL_RE.search(node.value)
            ):
                findings.append(
                    Finding(
                        "ERROR",
                        rel_file,
                        getattr(node, "lineno", 1),
                        "R11-DIRECTOR-NO-EVAL-SECRETS",
                        "Director/Inspector SQL must never query hidden table 'task_cases'",
                    )
                )

    return findings


def _iter_import_nodes(root: ast.AST) -> list[ast.Import | ast.ImportFrom]:
    """Collect top-level & nested ``Import``/``ImportFrom`` nodes by walking statement blocks."""
    found: list[ast.Import | ast.ImportFrom] = []
    stack: list[ast.AST] = [root]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
            continue
        for attr in ("body", "orelse", "finalbody", "handlers", "cases"):
            children = getattr(node, attr, None)
            if isinstance(children, list):
                stack.extend(children)
    return found


def check_repository(
    repo_root: Path,
    *,
    warn_lines: int = WARN_LINE_LIMIT,
    max_lines: int = HARD_LINE_LIMIT,
) -> list[Finding]:
    findings: list[Finding] = []
    src_root = repo_root / "src"
    module_files: dict[str, str] = {}
    module_imports: dict[str, list[tuple[int, str]]] = {}
    module_trees: dict[str, ast.AST] = {}

    scan_dirs = [src_root, repo_root / "scripts"]
    for scan_dir in scan_dirs:
        if not scan_dir.is_dir():
            continue
        py_files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(scan_dir):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for fn in sorted(filenames):
                if fn.endswith(".py"):
                    py_files.append(Path(dirpath) / fn)
        for py_file in py_files:
            rel_file = py_file.relative_to(repo_root).as_posix()
            text = py_file.read_text(encoding="utf-8")
            line_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)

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

            in_src = py_file.is_relative_to(src_root)
            if py_file.name != "check_architecture.py" and "type:" in text and "ignore" in text:
                for ln_no, raw_ln in enumerate(text.splitlines(), start=1):
                    if _TYPE_IGNORE_RE.search(raw_ln):
                        findings.append(
                            Finding(
                                "ERROR",
                                rel_file,
                                ln_no,
                                "R13-NO-TYPE-IGNORE",
                                "Forbidden '# type: ignore' in src/ or scripts/ (fix strict types)",
                            )
                        )

            check_r7 = py_file.name != "check_architecture.py" and any(
                d in text.lower() for d in _GITIGNORED_LOCAL_DIRS
            )
            if not in_src and not check_r7:
                continue

            tree = ast.parse(text, filename=rel_file)
            if in_src:
                mod_name = _module_name_for_src_file(src_root, py_file)
                is_init = py_file.name == "__init__.py"
                module_files[mod_name] = rel_file
                if _is_director_or_inspector_module(mod_name):
                    module_trees[mod_name] = tree
                raw_imps: list[tuple[int, str]] = []
                for imp_node in _iter_import_nodes(tree):
                    ln = getattr(imp_node, "lineno", 1)
                    for tgt in _resolve_import_targets(imp_node, mod_name, is_init):
                        raw_imps.append((ln, tgt))
                module_imports[mod_name] = raw_imps
                findings.extend(_check_imports_for_module(rel_file, mod_name, raw_imps))

            if check_r7:
                findings.extend(_check_gitignored_runtime_io(rel_file, tree))

    findings.extend(_check_director_no_eval_secrets(module_files, module_imports, module_trees))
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
