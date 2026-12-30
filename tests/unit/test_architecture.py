"""Unit tests for TC-04 static architecture redlines, .gitignore isolation, and line limits."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER = REPO_ROOT / "scripts" / "check_architecture.py"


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
            "src/pgcompany/kernel/bad_io.py",
            'from pathlib import Path\nP = Path("docs/contracts/golden.md")\n',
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
    res = _run_checker(tmp_path)
    assert res.returncode == 1, f"Expected failure for {rel_path}, stdout={res.stdout}"
    assert expected_rule in res.stderr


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
    res = _run_checker(tmp_path)
    assert res.returncode == 0, res.stderr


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
    res = _run_checker(tmp_path)
    assert res.returncode == 0, res.stderr


def test_line_count_warning_and_hard_limit(tmp_path: Path) -> None:
    _write_py(tmp_path, "src/pgcompany/__init__.py", "")
    _write_py(tmp_path, "src/pgcompany/kernel/warn_file.py", "x = 1\n" * 801)
    res_warn = _run_checker(tmp_path)
    assert res_warn.returncode == 0, res_warn.stderr
    assert "R8-LINE-WARN" in res_warn.stdout

    _write_py(tmp_path, "src/pgcompany/kernel/too_big.py", "x = 1\n" * 1_201)
    res_fail = _run_checker(tmp_path)
    assert res_fail.returncode == 1
    assert "R8-LINE-LIMIT" in res_fail.stderr
