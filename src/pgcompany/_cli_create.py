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
import sys
from collections.abc import Iterator
from typing import Any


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
        default="eval_holdout",
        help="Split firewall tag persisted in companies.config_json (default: eval_holdout)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of light companies to synthesize (--mode light only, default: 1)",
    )
    parser.add_argument(
        "--max-ticks",
        type=int,
        default=None,
        help="Optional maximum scheduler timestamps (--mode simulate)",
    )
    parser.add_argument(
        "--freeze-snapshot",
        action="store_true",
        help="Freeze a logical snapshot at end of simulation (--mode simulate)",
    )
    parser.add_argument("--snapshot-label", default=None, help="Optional logical snapshot label")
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
        default="actor_default",
        help="Logical LLM role name when --llm-config is set (default: actor_default)",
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

    if args.llm_config is not None:
        if args.mode != "simulate":
            print("ERROR: --llm-config is only supported with --mode simulate", file=sys.stderr)
            return 2
        if importlib.util.find_spec("httpx") is None:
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
            run_company_simulation,
            validate_live_llm_guard,
        )

        if args.llm_config is not None:
            validate_live_llm_guard(
                llm_config=args.llm_config,
                confirm_live=args.confirm_live,
                max_usd=args.max_usd,
                max_tokens=args.max_tokens,
            )

        dsn = _resolve_dsn(args.dsn, args.config)

        @contextlib.contextmanager
        def _conn_factory() -> Iterator[psycopg.Connection[Any]]:
            with psycopg.connect(dsn, connect_timeout=10, autocommit=False) as conn:
                yield conn

        if args.mode == "light":
            if args.spec is not None:
                raise ValueError("--spec is only supported with --mode bootstrap or simulate")
            if args.count < 1:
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
                        count=args.count,
                        split_tag=args.split_tag,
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
                "split_tag": args.split_tag,
                "count": len(items),
                "company_id": items[0]["company_id"] if len(items) == 1 else None,
                "domain_pack": eff_pack,
                "companies": items,
            }
            _emit(payload, as_json=args.as_json)
            return 0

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
                split_tag=args.split_tag,
            )

        if args.mode == "bootstrap":
            payload = {
                "mode": "bootstrap",
                "company_id": str(boot.company_id),
                "org_name": boot.org_name,
                "domain_pack": boot.domain_pack,
                "split_tag": args.split_tag,
                "internal_actor_count": boot.internal_actor_count,
                "external_actor_count": boot.external_actor_count,
                "tick0_snapshot_id": str(boot.tick0_snapshot_id),
                "tick0_commit_seq": boot.tick0_commit_seq,
            }
            _emit(payload, as_json=args.as_json)
            return 0

        sim_res = run_company_simulation(
            _conn_factory,
            company_id=boot.company_id,
            max_ticks=args.max_ticks,
            llm_config=args.llm_config,
            llm_role=args.llm_role,
            confirm_live=args.confirm_live,
            max_usd=args.max_usd,
            max_tokens=args.max_tokens,
            log_dir=args.log_dir,
            freeze_snapshot=args.freeze_snapshot,
            snapshot_label=args.snapshot_label,
        )
        payload = {
            "mode": "simulate",
            "tick0_snapshot_id": str(boot.tick0_snapshot_id),
            **sim_res.to_dict(),
        }
        _emit(payload, as_json=args.as_json)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
