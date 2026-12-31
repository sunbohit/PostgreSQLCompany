"""Offline unit tests for PR-Facade: strict validation, live LLM guards & core dep isolation."""

from __future__ import annotations

import inspect
import subprocess
import sys
import uuid
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from pgcompany.contracts.bootstrap_sampler import sample_enterprise_structures
from pgcompany.contracts.config import (
    AppConfig,
    LLMAuthConfig,
    LLMConfig,
    LLMProfileConfig,
    LLMProviderConfig,
)
from pgcompany.simulation.facade import (
    create_company,
    load_bootstrap_spec_file,
    resolve_company_bootstrap_spec,
    run_company_simulation,
    validate_live_llm_guard,
)


def _dummy_llm_cfg() -> LLMConfig:
    return LLMConfig(
        providers={
            "p": LLMProviderConfig(
                dialect="openai_chat",
                base_url="https://example.invalid/v1",
                auth=LLMAuthConfig(kind="env_api_key", env_var="PGCOMPANY_FAKE_KEY"),
            )
        },
        profiles={
            "prof": LLMProfileConfig(provider="p", model="fake-model", allow_zero_pricing=True)
        },
        roles={"actor_default": "prof"},
    )


def test_facade_acceptance_1_strict_params_yaml_extra_forbid_and_fail_closed_split_tag(
    tmp_path: Path,
) -> None:
    """Acceptance #1: spec+scalar conflict, YAML extra='forbid', bad bounds & eval_holdout."""
    # Fail-closed default split_tag MUST be 'eval_holdout' (never 'train'!)
    sig = inspect.signature(create_company)
    assert sig.parameters["split_tag"].default == "eval_holdout"
    sig_res = inspect.signature(resolve_company_bootstrap_spec)
    assert sig_res.parameters["split_tag"].default == "eval_holdout"

    sample_spec = sample_enterprise_structures(root_seed="u-facade", count=1)[0].spec

    # Combining explicit spec with any scalar sampling override MUST raise ValueError
    for bad_kw in (
        {"domain_pack": "software_eng"},
        {"actors": 6},
        {"external_actors": 2},
        {"days": 3},
        {"seed": "other"},
        {"visibility_posture": "open"},
    ):
        with pytest.raises(ValueError, match="Cannot combine explicit 'spec'"):
            resolve_company_bootstrap_spec(spec=sample_spec, **cast(dict[str, Any], bad_kw))

    # YAML with unknown extra key MUST fail (extra='forbid')
    raw = sample_spec.model_dump(mode="json")
    raw["unexpected_extra_field"] = "forbidden"
    bad_yaml = tmp_path / "bad_spec.yaml"
    bad_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected_extra_field"):
        load_bootstrap_spec_file(bad_yaml)

    # Valid YAML loads cleanly
    raw.pop("unexpected_extra_field")
    good_yaml = tmp_path / "good_spec.yaml"
    good_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")
    loaded = load_bootstrap_spec_file(good_yaml)
    assert loaded.org_name == sample_spec.org_name

    # Invalid domain_pack, actors < 2, days < 1, external_actors < 0, invalid split_tag
    with pytest.raises(ValueError, match="Unknown domain_pack"):
        resolve_company_bootstrap_spec(domain_pack="nonexistent_pack")
    with pytest.raises(ValueError, match="actors must be an integer >= 2"):
        resolve_company_bootstrap_spec(actors=1)
    with pytest.raises(ValueError, match="days must be an integer >= 1"):
        resolve_company_bootstrap_spec(days=0)
    with pytest.raises(ValueError, match="external_actors must be an integer >= 0"):
        resolve_company_bootstrap_spec(external_actors=-1)
    with pytest.raises(ValueError, match="Unsupported split_tag"):
        resolve_company_bootstrap_spec(split_tag=cast(Any, "public_leak"))


def test_facade_acceptance_2_live_llm_confirmation_and_positive_budget_guards() -> None:
    """Acceptance #2: confirm_live=False or non-positive caps hard-fail before any network I/O."""
    llm_cfg = _dummy_llm_cfg()

    with pytest.raises(ValueError, match="confirm_live=True"):
        validate_live_llm_guard(
            llm_config=llm_cfg, confirm_live=False, max_usd=5.0, max_tokens=500_000
        )

    for bad_usd in (None, 0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive max_usd"):
            validate_live_llm_guard(
                llm_config=llm_cfg, confirm_live=True, max_usd=bad_usd, max_tokens=500_000
            )

    for bad_tok in (None, 0, -100):
        with pytest.raises(ValueError, match="positive integer max_tokens"):
            validate_live_llm_guard(
                llm_config=llm_cfg, confirm_live=True, max_usd=5.0, max_tokens=bad_tok
            )

    # AppConfig without llm section also rejected
    with pytest.raises(ValueError, match="no 'llm' section"):
        validate_live_llm_guard(
            llm_config=AppConfig(), confirm_live=True, max_usd=5.0, max_tokens=500_000
        )

    # run_company_simulation fails BEFORE calling conn_factory when confirm_live=False!
    conn_opened = 0

    @contextmanager
    def _never_open() -> Any:
        nonlocal conn_opened
        conn_opened += 1
        yield None

    def _cf() -> AbstractContextManager[Any]:
        return _never_open()

    with pytest.raises(ValueError, match="confirm_live=True"):
        run_company_simulation(
            _cf,
            company_id=uuid.uuid4(),
            llm_config=llm_cfg,
            confirm_live=False,
            max_usd=1.0,
            max_tokens=1000,
        )
    assert conn_opened == 0


def test_facade_acceptance_3_core_zero_httpx_pyarrow_isolation_and_cli_missing_llm() -> None:
    """Acceptance #3: blocking httpx & pyarrow keeps facade import + --help green & clean exit 2."""
    script = r"""
import builtins, importlib.util, io, sys
from contextlib import redirect_stderr, redirect_stdout

blocked = {"httpx", "pyarrow", "fastapi", "uvicorn", "starlette"}
orig_import = builtins.__import__
orig_find_spec = importlib.util.find_spec

def guarded_import(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        raise ModuleNotFoundError(f"Blocked optional dep: {name}")
    return orig_import(name, *args, **kwargs)

def guarded_find_spec(name, *args, **kwargs):
    if name.split(".")[0] in blocked:
        return None
    return orig_find_spec(name, *args, **kwargs)

builtins.__import__ = guarded_import
importlib.util.find_spec = guarded_find_spec

# 1. Pure [core] import of pgcompany.simulation.facade must succeed
import pgcompany.simulation.facade as fac
assert hasattr(fac, "create_company") and hasattr(fac, "run_company_simulation")

# 2. Pure stdlib CLI --help exits 0 without httpx/pyarrow
import pgcompany._cli_create as cli
out = io.StringIO()
try:
    with redirect_stdout(out):
        cli.main(["--help"])
    raise AssertionError("--help should raise SystemExit(0)")
except SystemExit as exc:
    assert exc.code == 0, exc.code
assert "--freeze-snapshot" in out.getvalue()

# 3. Live LLM request without httpx returns exit code 2 with clear install hint (NO traceback!)
err = io.StringIO()
with redirect_stderr(err):
    rc = cli.main([
        "--mode", "simulate",
        "--llm-config", "configs/llm.example.yaml",
        "--confirm-live",
        "--max-usd", "1.0",
        "--max-tokens", "1000",
    ])
assert rc == 2, rc
err_text = err.getvalue()
assert "pgcompany[llm]" in err_text, err_text
assert "Traceback" not in err_text, err_text
print("ISOLATION_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "ISOLATION_OK" in res.stdout
