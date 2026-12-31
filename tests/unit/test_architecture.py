"""Unit tests for TC-04 static architecture redlines, .gitignore isolation, and line limits."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER = REPO_ROOT / "scripts" / "check_architecture.py"


def _load_checker_module() -> Any:
    spec = importlib.util.spec_from_file_location("pgc_check_architecture", CHECKER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_CHECKER_MOD = _load_checker_module()


def _run_checker(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECKER), "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


def _write_py(root: Path, rel_path: str, content: str) -> None:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def test_real_repository_passes_under_two_seconds() -> None:
    start = time.monotonic()
    res = _run_checker(REPO_ROOT)
    elapsed = time.monotonic() - start
    assert res.returncode == 0, res.stderr
    assert elapsed < 2.0, f"Architecture check took {elapsed:.2f}s (expected < 2.0s)"


def test_cli_subprocess_exits_nonzero_on_violation(tmp_path: Path) -> None:
    _write_py(tmp_path, "src/pgcompany/__init__.py", "")
    _write_py(tmp_path, "src/pgcompany/agents/bad_httpx.py", "import httpx\n")
    res = _run_checker(tmp_path)
    assert res.returncode == 1
    assert "R2-AGENTS-NO-TRANSPORT" in res.stderr


@pytest.mark.parametrize(
    ("rel_path", "code", "expected_rule"),
    [
        (
            "src/pgcompany/contracts/bad.py",
            "from pgcompany.kernel import commit\n",
            "R1-CONTRACTS-PURE",
        ),
        (
            "src/pgcompany/agents/bad.py",
            "from pgcompany.store import writer\n",
            "R2-AGENTS-NO-STORE",
        ),
        (
            "src/pgcompany/agents/bad_relative.py",
            "from ..store import writer\n",
            "R2-AGENTS-NO-STORE",
        ),
        (
            "src/pgcompany/agents/bad_httpx.py",
            "import httpx\n",
            "R2-AGENTS-NO-TRANSPORT",
        ),
        (
            "src/pgcompany/agents/bad_openai.py",
            "from openai import AsyncOpenAI\n",
            "R2-AGENTS-NO-TRANSPORT",
        ),
        (
            "src/pgcompany/agents/bad_anthropic.py",
            "import anthropic\n",
            "R2-AGENTS-NO-TRANSPORT",
        ),
        (
            "src/pgcompany/agents/bad_fastapi.py",
            "from fastapi import APIRouter\n",
            "R2-AGENTS-NO-TRANSPORT",
        ),
        (
            "src/pgcompany/evaluation/bad.py",
            "import pgcompany.kernel.commit\n",
            "R3-EVAL-READONLY",
        ),
        (
            "src/pgcompany/operations/bad.py",
            "from pgcompany.store import kernel_repo\n",
            "R4-OPS-VIA-KERNEL",
        ),
        (
            "src/pgcompany/operations/bad_new_store_module.py",
            "from pgcompany.store import company_mutations\n",
            "R4-OPS-VIA-KERNEL",
        ),
        (
            "src/pgcompany/evaluation/bad_new_store_module.py",
            "from pgcompany.store import outbox_repo\n",
            "R3-EVAL-READONLY",
        ),
        (
            "src/pgcompany/evaluation/bad_cas_write.py",
            "from pgcompany.store import cas\n",
            "R3-EVAL-READONLY",
        ),
        (
            "src/pgcompany/domains/pack_a/bad_store.py",
            "from pgcompany.store import writer\n",
            "R5-DOMAINS-ISOLATED",
        ),
        (
            "src/pgcompany/domains/pack_a/bad_agents.py",
            "import pgcompany.agents\n",
            "R5-DOMAINS-ISOLATED",
        ),
        (
            "src/pgcompany/domains/knowledge_collab/bad_sibling.py",
            "from pgcompany.domains.software_eng import pack\n",
            "R5-DOMAINS-ISOLATED",
        ),
        (
            "src/pgcompany/domains/knowledge_collab/bad_readonly.py",
            "from pgcompany.store import readonly\n",
            "R5-DOMAINS-ISOLATED",
        ),
        (
            "src/pgcompany/env_adapters/bad_ops.py",
            "from pgcompany.operations import director\n",
            "R6-PACKAGE-DECOUPLING",
        ),
        (
            "src/pgcompany/env_adapters/bad_fastapi.py",
            "import fastapi\n",
            "R6-PACKAGE-DECOUPLING",
        ),
        (
            "src/pgcompany/env_adapters/bad_unknown_platform.py",
            "from pgcompany.simulation import new_heavy_engine\n",
            "R6-PACKAGE-DECOUPLING",
        ),
        (
            "src/pgcompany/kernel/bad_core_to_env.py",
            "from pgcompany.env_adapters import openenv_server\n",
            "R6-PACKAGE-DECOUPLING",
        ),
        (
            "src/pgcompany/retrieval/bad_sched.py",
            "from pgcompany.simulation import scheduler\n",
            "R6-PACKAGE-DECOUPLING",
        ),
        (
            "src/pgcompany/kernel/bad_httpx.py",
            "import httpx\n",
            "R6-PACKAGE-DECOUPLING",
        ),
        (
            "src/pgcompany/env_adapters/bad_httpx.py",
            "import httpx\n",
            "R6-PACKAGE-DECOUPLING",
        ),
        (
            "src/pgcompany/kernel/bad_core_to_llm.py",
            "from pgcompany.llm import registry\n",
            "R6-PACKAGE-DECOUPLING",
        ),
        (
            "src/pgcompany/llm/bad_store.py",
            "from pgcompany.store import pool\n",
            "R9-LLM-PURE-TRANSPORT",
        ),
        (
            "src/pgcompany/llm/bad_agents.py",
            "from pgcompany.agents import env_session\n",
            "R9-LLM-PURE-TRANSPORT",
        ),
        (
            "src/pgcompany/llm/bad_fastapi.py",
            "import fastapi\n",
            "R9-LLM-PURE-TRANSPORT",
        ),
        (
            "src/pgcompany/prompts/bad_internal.py",
            "from pgcompany.contracts import config\n",
            "R10-PROMPTS-PURE",
        ),
        (
            "src/pgcompany/store/bad_kernel_import.py",
            "from pgcompany.kernel import acl\n",
            "R12-STORE-BOTTOM-LAYER",
        ),
        (
            "src/pgcompany/store/bad_domains_import.py",
            "from pgcompany.domains import build_default_registry\n",
            "R12-STORE-BOTTOM-LAYER",
        ),
        (
            "src/pgcompany/store/bad_sim_import.py",
            "from pgcompany.simulation import observe\n",
            "R12-STORE-BOTTOM-LAYER",
        ),
        (
            "src/pgcompany/store/bad_type_ignore.py",
            "x: int = 'oops'  # type: ignore[assignment]\n",
            "R13-NO-TYPE-IGNORE",
        ),
        (
            "src/pgcompany/kernel/bad_io.py",
            'from pathlib import Path\nP = Path("internal-docs/contracts/golden.md")\n',
            "R7-NO-GITIGNORED-IO",
        ),
        (
            "src/pgcompany/kernel/bad_io_kwarg.py",
            'F = open(file="plans/README.md")\n',
            "R7-NO-GITIGNORED-IO",
        ),
    ],
)
def test_architecture_violations_fail_hard(
    tmp_path: Path, rel_path: str, code: str, expected_rule: str
) -> None:
    _write_py(tmp_path, "src/pgcompany/__init__.py", "")
    _write_py(tmp_path, rel_path, code)
    findings = _CHECKER_MOD.check_repository(tmp_path)
    errors = [f for f in findings if f.severity == "ERROR"]
    assert errors, f"Expected failure for {rel_path}, got 0 errors"
    assert any(f.rule == expected_rule for f in errors), f"Got rules {[f.rule for f in errors]}"


def test_whitelisted_readonly_and_core_imports_are_allowed(tmp_path: Path) -> None:
    _write_py(tmp_path, "src/pgcompany/__init__.py", "")
    _write_py(
        tmp_path,
        "src/pgcompany/evaluation/sql_verifier.py",
        "from pgcompany.store import pool, store_map\nfrom pgcompany.simulation import observe\n",
    )
    _write_py(
        tmp_path,
        "src/pgcompany/env_adapters/sandbox.py",
        (
            "from pgcompany.simulation import observe\n"
            "from pgcompany.agents.env_session import EnvSession\n"
            "from pgcompany.evaluation import sql_verifier\n"
        ),
    )
    _write_py(
        tmp_path,
        "src/pgcompany/llm/good_driver.py",
        "import httpx\nfrom pgcompany.contracts.llm import LLMRequest\n",
    )
    findings = _CHECKER_MOD.check_repository(tmp_path)
    assert not [f for f in findings if f.severity == "ERROR"]


def test_domains_allowed_to_import_contracts_kernel_and_own_pack(tmp_path: Path) -> None:
    _write_py(tmp_path, "src/pgcompany/__init__.py", "")
    _write_py(
        tmp_path,
        "src/pgcompany/domains/knowledge_collab/tools.py",
        (
            "from pgcompany.contracts import config\n"
            "from pgcompany.kernel import domain_pack\n"
            "from pgcompany.domains.knowledge_collab import rules\n"
        ),
    )
    findings = _CHECKER_MOD.check_repository(tmp_path)
    assert not [f for f in findings if f.severity == "ERROR"]


def test_line_count_warning_and_hard_limit(tmp_path: Path) -> None:
    _write_py(tmp_path, "src/pgcompany/__init__.py", "")
    _write_py(tmp_path, "src/pgcompany/kernel/warn_file.py", "x = 1\n" * 801)
    findings_warn = _CHECKER_MOD.check_repository(tmp_path)
    assert not [f for f in findings_warn if f.severity == "ERROR"]
    assert any(f.rule == "R8-LINE-WARN" for f in findings_warn)

    _write_py(tmp_path, "src/pgcompany/kernel/too_big.py", "x = 1\n" * 1_201)
    findings_fail = _CHECKER_MOD.check_repository(tmp_path)
    assert any(f.rule == "R8-LINE-LIMIT" and f.severity == "ERROR" for f in findings_fail)


def test_director_and_inspector_block_direct_transitive_eval_and_task_cases_sql(
    tmp_path: Path,
) -> None:
    """TC-18 Stop Condition (R11-DIRECTOR-NO-EVAL-SECRETS): direct, 2-hop transitive & SQL."""
    # 1. Direct import of pgcompany.evaluation from operations/director.py
    d1 = tmp_path / "direct_eval"
    _write_py(d1, "src/pgcompany/__init__.py", "")
    _write_py(
        d1,
        "src/pgcompany/operations/director.py",
        "from pgcompany.evaluation import sql_verifier\n",
    )
    f1 = _CHECKER_MOD.check_repository(d1)
    assert any(f.rule == "R11-DIRECTOR-NO-EVAL-SECRETS" and f.severity == "ERROR" for f in f1)

    # 2. Direct import of pgcompany.store.verify_queries from operations/inspector.py
    d2 = tmp_path / "direct_vq"
    _write_py(d2, "src/pgcompany/__init__.py", "")
    _write_py(
        d2,
        "src/pgcompany/operations/inspector.py",
        "from pgcompany.store import verify_queries\n",
    )
    f2 = _CHECKER_MOD.check_repository(d2)
    assert any(f.rule == "R11-DIRECTOR-NO-EVAL-SECRETS" and f.severity == "ERROR" for f in f2)

    # 3. 2-hop TRANSITIVE import: operations/director -> simulation/bridge -> evaluation/contract
    d3 = tmp_path / "transitive_eval"
    _write_py(d3, "src/pgcompany/__init__.py", "")
    _write_py(d3, "src/pgcompany/evaluation/contract.py", "SECRET = 1\n")
    _write_py(
        d3,
        "src/pgcompany/simulation/bridge.py",
        "from pgcompany.evaluation.contract import SECRET\n",
    )
    _write_py(
        d3,
        "src/pgcompany/operations/director.py",
        "from pgcompany.simulation import bridge\n",
    )
    f3 = _CHECKER_MOD.check_repository(d3)
    assert any(
        f.rule == "R11-DIRECTOR-NO-EVAL-SECRETS"
        and "pgcompany.simulation.bridge" in f.message
        and "pgcompany.evaluation" in f.message
        for f in f3
    )

    # 4. SQL query targeting hidden table task_cases inside store/inspector_queries.py
    d4 = tmp_path / "sql_task_cases"
    _write_py(d4, "src/pgcompany/__init__.py", "")
    _write_py(
        d4,
        "src/pgcompany/store/inspector_queries.py",
        'SQL = "SELECT bundle_json FROM task_cases WHERE company_id = %s"\n',
    )
    f4 = _CHECKER_MOD.check_repository(d4)
    assert any(f.rule == "R11-DIRECTOR-NO-EVAL-SECRETS" and "task_cases" in f.message for f in f4)

    # 5. TC-26 R11: operations/exporter.py cannot import evaluation/ or task_cases_repo
    d5 = tmp_path / "exporter_eval_leak"
    _write_py(d5, "src/pgcompany/__init__.py", "")
    _write_py(
        d5,
        "src/pgcompany/operations/exporter.py",
        "from pgcompany.evaluation import release_approval\n",
    )
    f5 = _CHECKER_MOD.check_repository(d5)
    assert any(f.rule == "R11-DIRECTOR-NO-EVAL-SECRETS" and f.severity == "ERROR" for f in f5)

    # 6. TC-26 R11: store/export_queries.py cannot touch task_cases in SQL
    d6 = tmp_path / "export_queries_task_cases"
    _write_py(d6, "src/pgcompany/__init__.py", "")
    _write_py(
        d6,
        "src/pgcompany/store/export_queries.py",
        'SQL = "SELECT contract_json FROM task_cases WHERE suite_id = %s"\n',
    )
    f6 = _CHECKER_MOD.check_repository(d6)
    assert any(f.rule == "R11-DIRECTOR-NO-EVAL-SECRETS" and "task_cases" in f.message for f in f6)
