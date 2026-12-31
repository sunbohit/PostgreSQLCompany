"""Offline unit tests for PR-Facade: strict validation, live LLM guards & core dep isolation."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import subprocess
import sys
import uuid
from contextlib import AbstractContextManager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml

import pgcompany._cli_create as cli_create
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


def test_facade_hardening_probes_f2_f3_f4_f5b_f6_two_actor_acl_and_cli_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Close Probes F2, F3, F4, F5b, F6, 2-actor ACL boundary, --env-file & CLI coverage."""
    llm_cfg = _dummy_llm_cfg()

    # Probe F5b (P1-2): unknown llm_role rejected in preflight before any DB/network I/O
    with pytest.raises(ValueError, match="Unknown llm_role"):
        validate_live_llm_guard(
            llm_config=llm_cfg,
            confirm_live=True,
            max_usd=5.0,
            max_tokens=500_000,
            llm_role="nonexistent_role",
        )

    # Probe F4 (P2-1): sync run_company_simulation in active loop fails cleanly (0 RuntimeWarning)
    @contextmanager
    def _dummy_conn() -> Any:
        yield object()

    async def _check_sync_in_loop() -> None:
        with pytest.raises(RuntimeError, match="running asyncio event loop"):
            run_company_simulation(_dummy_conn, company_id=uuid.uuid4())

    asyncio.run(_check_sync_in_loop())

    # Probe F6 (P2-2): snapshot_label / snapshot_kind require freeze_snapshot=True
    with pytest.raises(ValueError, match="snapshot_label requires freeze_snapshot=True"):
        run_company_simulation(_dummy_conn, company_id=uuid.uuid4(), snapshot_label="q1-final")
    with pytest.raises(ValueError, match="snapshot_kind requires freeze_snapshot=True"):
        run_company_simulation(_dummy_conn, company_id=uuid.uuid4(), snapshot_kind="daily")
    with pytest.raises(ValueError, match="snapshot_label must be a non-empty"):
        run_company_simulation(
            _dummy_conn, company_id=uuid.uuid4(), freeze_snapshot=True, snapshot_label="   "
        )

    # P2-3: 2-actor company keeps strict space:restricted_exec ACL boundary (1 exec, 1 non-exec)
    spec_2, _ = resolve_company_bootstrap_spec(actors=2, external_actors=0, days=2, seed="two-act")
    exec_grp = next(g for g in spec_2.groups if g.group_id == "space:restricted_exec")
    assert exec_grp.member_actor_ids == ("actor:emp_00",)

    # Probe F2 (P1-3): CLI fails closed (exit 2) BEFORE opening any DB connection!
    seen_dsns: list[str] = []
    cid_fake = uuid.uuid4()
    snap_fake = uuid.uuid4()
    t0 = datetime(2026, 10, 5, 8, 0, tzinfo=UTC)

    @contextmanager
    def _fake_pg_connect(dsn: str, **_kw: Any) -> Any:
        seen_dsns.append(dsn)
        yield SimpleNamespace(dsn=dsn)

    import psycopg

    import pgcompany.env_adapters.procedural_synth as ps_mod
    import pgcompany.simulation.facade as fac_mod

    monkeypatch.setattr(psycopg, "connect", _fake_pg_connect)
    monkeypatch.setattr(
        ps_mod,
        "synthesize_light_companies",
        lambda _conn, _cfg: (
            SimpleNamespace(
                company_id=cid_fake,
                org_name="Light Org",
                domain_pack="knowledge_collab",
                anchors=SimpleNamespace(late_seq=5),
            ),
        ),
    )

    bad_argvs = (
        ["--mode", "light", "--freeze-snapshot"],
        ["--mode", "light", "--days", "7"],
        ["--mode", "light", "--max-ticks", "5"],
        ["--mode", "light", "--spec", "x.yaml"],
        ["--mode", "light", "--mark-finished"],
        ["--mode", "light", "--llm-config", "x.yaml"],
        ["--mode", "bootstrap", "--freeze-snapshot"],
        ["--mode", "bootstrap", "--count", "2"],
        ["--mode", "bootstrap", "--log-dir", "logs"],
        ["--mode", "simulate", "--count", "3"],
        ["--mode", "simulate", "--snapshot-label", "q1-final"],
        ["--mode", "simulate", "--snapshot-kind", "daily"],
        ["--mode", "simulate", "--confirm-live"],
        ["--mode", "simulate", "--llm-role", "actor_default"],
        ["--mode", "simulate", "--env-file", ".env"],
    )
    for argv in bad_argvs:
        rc = cli_create.main(argv)
        captured = capsys.readouterr()
        assert rc == 2, f"Expected rc=2 for {argv}, got {rc}"
        assert "ERROR:" in captured.err
    assert seen_dsns == [], f"Invalid CLI flags must never open PG connections: {seen_dsns}"

    # Probe F3 (P1-1) + --env-file (P2-3) + full in-process CLI mode coverage (P2-4)
    custom_dsn = "postgresql://custom_user:custom_pw@127.0.0.1:15432/custom_db"
    llm_yaml = tmp_path / "llm_with_dsn.yaml"
    llm_yaml.write_text(
        yaml.safe_dump(
            {
                "config_version": 2,
                "database": {"pooled_dsn": custom_dsn},
                "llm": llm_cfg.model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )
    env_file = tmp_path / "local.env"
    env_file.write_text(
        "# comment\nexport PGCOMPANY_CLI_ENV_TEST='from-file'\nPGCOMPANY_CLI_KEEP=\"ignored\"\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("PGCOMPANY_CLI_ENV_TEST", raising=False)
    monkeypatch.setenv("PGCOMPANY_CLI_KEEP", "preexisting")

    monkeypatch.setattr(
        fac_mod,
        "create_company",
        lambda _conn, **_kw: SimpleNamespace(
            company_id=cid_fake,
            org_name="Boot Org",
            domain_pack="software_eng",
            internal_actor_count=4,
            external_actor_count=1,
            tick0_snapshot_id=snap_fake,
            tick0_commit_seq=2,
        ),
    )
    monkeypatch.setattr(
        fac_mod,
        "run_company_simulation",
        lambda _cf, **_kw: SimpleNamespace(
            to_dict=lambda: {
                "company_id": str(cid_fake),
                "org_name": "Boot Org",
                "domain_pack": "software_eng",
                "split_tag": "eval_holdout",
                "lifecycle_state": "finished",
                "start_clock": t0.isoformat(),
                "end_clock": t0.isoformat(),
                "timestamps_processed": 2,
                "total_events_processed": 4,
                "total_decisions_attempted": 1,
                "stop_reason": "queue_empty",
                "final_commit_seq": 6,
                "snapshot_id": str(snap_fake),
                "snapshot_seq": 6,
                "snapshot_kind": "daily",
                "snapshot_label": "stage0-b",
                "log_segments_uploaded": 0,
                "log_segments_failed": 0,
                "llm_enabled": True,
            }
        ),
    )

    # 1. --mode simulate + --llm-config (no --dsn/--config) inherits custom_dsn & loads .env
    rc_sim = cli_create.main(
        [
            "--mode",
            "simulate",
            "--llm-config",
            str(llm_yaml),
            "--env-file",
            str(env_file),
            "--confirm-live",
            "--max-usd",
            "2.0",
            "--max-tokens",
            "10000",
            "--freeze-snapshot",
            "--snapshot-kind",
            "daily",
            "--snapshot-label",
            "stage0-b",
            "--mark-finished",
            "--json",
        ]
    )
    out_sim = capsys.readouterr()
    assert rc_sim == 0, out_sim.err
    assert seen_dsns[-1] == custom_dsn
    assert os.environ.get("PGCOMPANY_CLI_ENV_TEST") == "from-file"
    assert os.environ.get("PGCOMPANY_CLI_KEEP") == "preexisting"
    parsed_sim = json.loads(out_sim.out)
    assert parsed_sim["lifecycle_state"] == "finished"
    assert parsed_sim["snapshot_kind"] == "daily"

    # 2. --mode bootstrap (plain text & --json)
    rc_boot = cli_create.main(["--mode", "bootstrap", "--dsn", custom_dsn, "--actors", "4"])
    out_boot = capsys.readouterr()
    assert rc_boot == 0 and "[bootstrap]" in out_boot.out

    # 3. --mode light (--count 1 plain text + invalid --count 0 -> exit 2)
    rc_light = cli_create.main(["--mode", "light", "--dsn", custom_dsn, "--count", "1"])
    out_light = capsys.readouterr()
    assert rc_light == 0 and "[light]" in out_light.out
    assert cli_create.main(["--mode", "light", "--dsn", custom_dsn, "--count", "0"]) == 2
    capsys.readouterr()

    # 4. Missing --env-file fails cleanly with rc=2
    rc_noenv = cli_create.main(
        [
            "--mode",
            "simulate",
            "--llm-config",
            str(llm_yaml),
            "--env-file",
            str(tmp_path / "missing.env"),
            "--confirm-live",
            "--max-usd",
            "1.0",
            "--max-tokens",
            "1000",
        ]
    )
    assert rc_noenv == 2
    capsys.readouterr()

    # 5. Default DSN resolution fallback (no --dsn, no --config)
    assert "pgcompany" in cli_create._resolve_dsn(None, None)
