"""Stdlib-only thin CLI wrapper for ``pgcompany-create``.

Guarantees ``pgcompany-create --help`` exits 0 in pure ``pip install pgcompany`` (``[core]``)
installations with zero optional ``httpx`` / ``pyarrow`` dependencies, and prints actionable
install guidance (never a raw traceback) when ``--llm-config`` is requested without ``[llm]``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _load_dotenv_file(path: str | Path) -> tuple[str, ...]:
    """Pure-stdlib explicit ``.env`` loader (never overwrites existing ``os.environ`` keys)."""
    env_path = Path(path)
    if not env_path.is_file():
        raise FileNotFoundError(f"Environment file not found: {env_path}")
    loaded: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val
            loaded.append(key)
    return tuple(sorted(loaded))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pgcompany-create",
        description=(
            "Create, bootstrap, or simulate a PostgreSQLCompany organization with fail-closed "
            "eval_holdout defaults and optional logical snapshot freezing."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("light", "bootstrap", "simulate"),
        default="light",
        help="Execution mode: light ($0 synth), bootstrap (tick-0), or simulate (N-day run)",
    )
    parser.add_argument("--dsn", default=None, help="PostgreSQL DSN (defaults to env/config)")
    parser.add_argument("--config", default=None, help="Optional AppConfig YAML for DB DSN")
    parser.add_argument(
        "--spec",
        default=None,
        help="Path to YAML/JSON CompanyBootstrapSpec (for bootstrap/simulate)",
    )
    parser.add_argument(
        "--domain-pack",
        default=None,
        help="DomainPack ID (knowledge_collab, software_eng, supply_chain)",
    )
    parser.add_argument("--actors", type=int, default=None, help="Internal actor count (>= 2)")
    parser.add_argument(
        "--external-actors", type=int, default=None, help="External counterparty count (>= 0)"
    )
    parser.add_argument("--days", type=int, default=None, help="Simulation horizon in days (>= 1)")
    parser.add_argument("--seed", default=None, help="Deterministic root seed")
    parser.add_argument(
        "--visibility-posture",
        choices=("open", "need_to_know", "strict"),
        default=None,
        help="Visibility posture for sampled organizations",
    )
    parser.add_argument(
        "--split-tag",
        choices=("train", "val", "eval_holdout"),
        default=None,
        help="Split firewall tag persisted in companies.config_json (default: eval_holdout)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Number of light companies to synthesize (--mode light only, default: 1)",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Optional maximum scheduler timestamps (--mode simulate)",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Max concurrent LLM/barrier actor proposals (--mode simulate, default: 16)",
    )
    parser.add_argument(
        "--max-barrier-retries",
        type=int,
        default=None,
        help="Bounded retries on retryable halted decision barriers (--mode simulate, default: 3)",
    )
    parser.add_argument(
        "--max-read-rounds",
        type=int,
        default=None,
        help="Max in-barrier read-only inspection rounds (--mode simulate, default: 4)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing halted company via recover_in_flight() (--company-id required)",
    )
    parser.add_argument(
        "--company-id",
        default=None,
        help="Existing company UUID to resume (--mode simulate + --resume)",
    )
    parser.add_argument(
        "--freeze-snapshot",
        action="store_true",
        help="Freeze a logical snapshot at end of simulation (--mode simulate)",
    )
    parser.add_argument(
        "--snapshot-kind",
        choices=("tick_0", "daily", "pre_fork", "manual"),
        default=None,
        help="Persisted company_snapshots.snapshot_kind (--mode simulate + --freeze-snapshot)",
    )
    parser.add_argument(
        "--snapshot-label",
        default=None,
        help="Optional output metadata label echoed with snapshot (--freeze-snapshot required)",
    )
    parser.add_argument(
        "--mark-finished",
        action="store_true",
        help="Transition company to read-only lifecycle_state='finished' after simulate",
    )
    parser.add_argument(
        "--log-dir", default=None, help="Optional directory for zstd zero-body log segments"
    )
    parser.add_argument(
        "--llm-config",
        default=None,
        help="AppConfig YAML with 'llm' section for live LLM simulation (requires [llm])",
    )
    parser.add_argument(
        "--llm-role",
        default=None,
        help="Logical LLM role name when --llm-config is set (default: actor_default)",
    )
    parser.add_argument(
        "--role-routing",
        action="append",
        default=None,
        help=(
            "Repeatable actor-to-LLM-role rule: "
            "'actor:<id>=<role>' | 'capability:<cap>=<role>' | "
            "'department:<dept>=<role>' | 'role_title:<title>=<role>'"
        ),
    )
    parser.add_argument(
        "--cached-token-weight",
        type=float,
        default=None,
        help="Billing weight [0.0, 1.0] for cached input tokens under --max-tokens (default: 0.1)",
    )
    parser.add_argument(
        "--strict-raw-tokens",
        action="store_true",
        help="Count raw un-discounted total_tokens against --max-tokens",
    )
    parser.add_argument(
        "--max-cooldown-wait-s",
        type=float,
        default=None,
        help="Maximum cumulative 429 cooldown wait in seconds per request (--llm-config)",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional local .env file loaded explicitly before LLM auth resolution",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required explicit confirmation before sending live LLM requests",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="Required positive USD cap per company when --llm-config is set",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Required positive token cap per company when --llm-config is set",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON summary to stdout",
    )
    return parser


def _parse_role_routing_args(raw_items: list[str] | None) -> tuple[Any, ...]:
    """Parse repeatable ``--role-routing selector:value=llm_role`` CLI flags."""
    if not raw_items:
        return ()
    from pgcompany.contracts.simulation import RoleRoutingRule

    rules: list[RoleRoutingRule] = []
    for item in raw_items:
        if "=" not in item:
            raise ValueError(
                f"Invalid --role-routing value {item!r}: expected '<kind>:<value>=<llm_role>'"
            )
        lhs, rhs = item.split("=", 1)
        llm_role = rhs.strip()
        if ":" not in lhs:
            raise ValueError(
                f"Invalid --role-routing selector {lhs!r}: expected "
                "'actor:<id>', 'capability:<cap>', 'department:<dept>', or 'role_title:<title>'"
            )
        kind, val = lhs.split(":", 1)
        kind_l = kind.strip().lower()
        val_s = val.strip()
        if not val_s or not llm_role:
            raise ValueError(f"Empty selector or role in --role-routing {item!r}")
        if kind_l == "actor":
            rules.append(RoleRoutingRule(llm_role=llm_role, actor_ids=(val_s,)))
        elif kind_l == "capability":
            rules.append(RoleRoutingRule(llm_role=llm_role, capabilities=(val_s,)))
        elif kind_l == "department":
            rules.append(RoleRoutingRule(llm_role=llm_role, departments=(val_s,)))
        elif kind_l == "role_title":
            rules.append(RoleRoutingRule(llm_role=llm_role, role_titles=(val_s,)))
        else:
            raise ValueError(
                f"Unsupported --role-routing selector kind {kind!r}; "
                "expected actor, capability, department, or role_title"
            )
    return tuple(rules)


def _validate_cli_args(args: argparse.Namespace) -> None:
    """Fail-closed validation preventing cross-mode flags from being silently ignored."""
    mode = str(args.mode)
    if mode != "light" and args.count is not None:
        raise ValueError("--count is only supported with --mode light")
    if mode == "light":
        for flag, active in (
            ("--spec", args.spec is not None),
            ("--days", args.days is not None),
        ):
            if active:
                raise ValueError(f"{flag} is not supported with --mode light")

    sim_only = (
        ("--max-ticks", args.max_ticks is not None),
        ("--max-concurrency", args.max_concurrency is not None),
        ("--max-barrier-retries", args.max_barrier_retries is not None),
        ("--max-read-rounds", args.max_read_rounds is not None),
        ("--resume", bool(args.resume)),
        ("--company-id", args.company_id is not None),
        ("--freeze-snapshot", bool(args.freeze_snapshot)),
        ("--snapshot-kind", args.snapshot_kind is not None),
        ("--snapshot-label", args.snapshot_label is not None),
        ("--mark-finished", bool(args.mark_finished)),
        ("--log-dir", args.log_dir is not None),
        ("--llm-config", args.llm_config is not None),
        ("--llm-role", args.llm_role is not None),
        ("--role-routing", bool(args.role_routing)),
        ("--cached-token-weight", args.cached_token_weight is not None),
        ("--strict-raw-tokens", bool(args.strict_raw_tokens)),
        ("--max-cooldown-wait-s", args.max_cooldown_wait_s is not None),
        ("--env-file", args.env_file is not None),
        ("--confirm-live", bool(args.confirm_live)),
        ("--max-usd", args.max_usd is not None),
        ("--max-tokens", args.max_tokens is not None),
    )
    if mode != "simulate":
        for flag, active in sim_only:
            if active:
                raise ValueError(f"{flag} is only supported with --mode simulate")
    else:
        if args.resume and args.company_id is None:
            raise ValueError("--resume requires --company-id")
        if args.company_id is not None and not args.resume:
            raise ValueError("--company-id requires --resume")
        if args.resume:
            for flag, active in (
                ("--spec", args.spec is not None),
                ("--domain-pack", args.domain_pack is not None),
                ("--actors", args.actors is not None),
                ("--external-actors", args.external_actors is not None),
                ("--days", args.days is not None),
                ("--seed", args.seed is not None),
                ("--visibility-posture", args.visibility_posture is not None),
                ("--split-tag", args.split_tag is not None),
            ):
                if active:
                    raise ValueError(
                        f"{flag} cannot be combined with --resume (resuming an existing company)"
                    )
        if args.snapshot_kind is not None and not args.freeze_snapshot:
            raise ValueError("--snapshot-kind requires --freeze-snapshot")
        if args.snapshot_label is not None and not args.freeze_snapshot:
            raise ValueError("--snapshot-label requires --freeze-snapshot")
        if args.llm_config is None:
            for flag, active in (
                ("--llm-role", args.llm_role is not None),
                ("--role-routing", bool(args.role_routing)),
                ("--cached-token-weight", args.cached_token_weight is not None),
                ("--strict-raw-tokens", bool(args.strict_raw_tokens)),
                ("--max-cooldown-wait-s", args.max_cooldown_wait_s is not None),
                ("--env-file", args.env_file is not None),
                ("--confirm-live", bool(args.confirm_live)),
                ("--max-usd", args.max_usd is not None),
                ("--max-tokens", args.max_tokens is not None),
            ):
                if active:
                    raise ValueError(f"{flag} requires --llm-config")


def _resolve_dsn(dsn: str | None, config_path: str | None) -> str:
    if dsn:
        return dsn
    if config_path:
        from pgcompany.contracts.config import load_config

        return load_config(config_path).database.pooled_dsn
    from pgcompany.contracts.config import DatabaseConfig

    return DatabaseConfig().pooled_dsn


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False))
        return
    mode = payload.get("mode", "unknown")
    cid = payload.get("company_id")
    snap = payload.get("snapshot_id")
    print(
        f"[{mode}] company_id={cid} domain_pack={payload.get('domain_pack')} "
        f"split_tag={payload.get('split_tag')} snapshot_id={snap}"
    )


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for ``pgcompany-create``."""
    args = _build_parser().parse_args(argv)

    try:
        _validate_cli_args(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.llm_config is not None and importlib.util.find_spec("httpx") is None:
        print(
            "pgcompany-create --llm-config requires the optional [llm] extra (httpx). "
            "Install it with: pip install 'pgcompany[llm]'",
            file=sys.stderr,
        )
        return 2

    try:
        import psycopg

        from pgcompany.simulation.facade import (
            create_company,
            resolve_company_bootstrap_spec,
            run_company_simulation,
            validate_live_llm_guard,
        )

        eff_llm_role = args.llm_role or "actor_default"
        parsed_routing = _parse_role_routing_args(args.role_routing)
        eff_cached_weight = (
            0.1 if args.cached_token_weight is None else float(args.cached_token_weight)
        )
        if args.env_file is not None:
            _load_dotenv_file(args.env_file)

        if args.llm_config is not None:
            validate_live_llm_guard(
                llm_config=args.llm_config,
                confirm_live=args.confirm_live,
                max_usd=args.max_usd,
                max_tokens=args.max_tokens,
                llm_role=eff_llm_role,
                role_routing=parsed_routing,
                cached_token_weight=eff_cached_weight,
                strict_raw_tokens=bool(args.strict_raw_tokens),
            )

        from pgcompany.contracts.verification import SplitTag

        raw_split = args.split_tag
        eff_split_tag: SplitTag = (
            "train" if raw_split == "train" else "val" if raw_split == "val" else "eval_holdout"
        )
        if args.mode in ("bootstrap", "simulate") and not args.resume:
            resolve_company_bootstrap_spec(
                spec=args.spec,
                domain_pack=args.domain_pack,
                actors=args.actors,
                external_actors=args.external_actors,
                days=args.days,
                seed=args.seed,
                visibility_posture=args.visibility_posture,
                split_tag=eff_split_tag,
            )

        dsn = _resolve_dsn(args.dsn, args.config or args.llm_config)

        @contextlib.contextmanager
        def _conn_factory() -> Iterator[psycopg.Connection[Any]]:
            with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
                yield conn

        if args.mode == "light":
            eff_count = 1 if args.count is None else args.count
            if eff_count < 1:
                raise ValueError("--count must be >= 1")
            from pgcompany.contracts.bootstrap_sampler import SamplingBounds, VisibilityPosture
            from pgcompany.env_adapters.procedural_synth import (
                ProceduralSynthesisConfig,
                synthesize_light_companies,
            )

            eff_pack = args.domain_pack or "knowledge_collab"
            eff_actors = 6 if args.actors is None else args.actors
            eff_ext = 1 if args.external_actors is None else args.external_actors
            raw_vis = args.visibility_posture or "strict"
            eff_vis: VisibilityPosture = (
                "open"
                if raw_vis == "open"
                else "need_to_know"
                if raw_vis == "need_to_know"
                else "strict"
            )
            bounds = SamplingBounds(
                internal_size_range=(eff_actors, eff_actors),
                hierarchy_depth_range=(min(2, eff_actors), min(2, eff_actors)),
                external_count_range=(eff_ext, eff_ext),
                visibility_postures=(eff_vis,),
                domain_packs=(eff_pack,),
            )
            with _conn_factory() as conn:
                comps = synthesize_light_companies(
                    conn,
                    ProceduralSynthesisConfig(
                        root_seed=args.seed or "default",
                        count=eff_count,
                        split_tag=eff_split_tag,
                        bounds=bounds,
                    ),
                )
            items = [
                {
                    "company_id": str(c.company_id),
                    "org_name": c.org_name,
                    "domain_pack": c.domain_pack,
                    "snapshot_seq": c.anchors.late_seq,
                }
                for c in comps
            ]
            payload: dict[str, Any] = {
                "mode": "light",
                "split_tag": eff_split_tag,
                "count": len(items),
                "company_id": items[0]["company_id"] if len(items) == 1 else None,
                "domain_pack": eff_pack,
                "companies": items,
            }
            _emit(payload, as_json=args.as_json)
            return 0

        if args.mode == "simulate" and args.resume:
            from uuid import UUID

            target_cid = UUID(str(args.company_id))
            tick0_snap_str: str | None = None
        else:
            with _conn_factory() as conn:
                boot = create_company(
                    conn,
                    spec=args.spec,
                    domain_pack=args.domain_pack,
                    actors=args.actors,
                    external_actors=args.external_actors,
                    days=args.days,
                    seed=args.seed,
                    visibility_posture=args.visibility_posture,
                    split_tag=eff_split_tag,
                )

            if args.mode == "bootstrap":
                payload = {
                    "mode": "bootstrap",
                    "company_id": str(boot.company_id),
                    "org_name": boot.org_name,
                    "domain_pack": boot.domain_pack,
                    "split_tag": eff_split_tag,
                    "internal_actor_count": boot.internal_actor_count,
                    "external_actor_count": boot.external_actor_count,
                    "tick0_snapshot_id": str(boot.tick0_snapshot_id),
                    "tick0_commit_seq": boot.tick0_commit_seq,
                }
                _emit(payload, as_json=args.as_json)
                return 0
            target_cid = boot.company_id
            tick0_snap_str = str(boot.tick0_snapshot_id)

        sim_res = run_company_simulation(
            _conn_factory,
            company_id=target_cid,
            max_ticks=args.max_ticks,
            llm_config=args.llm_config,
            llm_role=eff_llm_role,
            role_routing=parsed_routing,
            confirm_live=args.confirm_live,
            max_usd=args.max_usd,
            max_tokens=args.max_tokens,
            cached_token_weight=eff_cached_weight,
            strict_raw_tokens=bool(args.strict_raw_tokens),
            max_concurrency=16 if args.max_concurrency is None else args.max_concurrency,
            max_barrier_retries=(
                3 if args.max_barrier_retries is None else args.max_barrier_retries
            ),
            max_read_rounds=4 if args.max_read_rounds is None else args.max_read_rounds,
            resume=bool(args.resume),
            max_cooldown_wait_s=args.max_cooldown_wait_s,
            log_dir=args.log_dir,
            freeze_snapshot=args.freeze_snapshot,
            snapshot_kind=args.snapshot_kind,
            snapshot_label=args.snapshot_label,
            mark_finished=args.mark_finished,
        )
        payload = {
            "mode": "simulate",
            "tick0_snapshot_id": tick0_snap_str,
            **sim_res.to_dict(),
        }
        _emit(payload, as_json=args.as_json)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
