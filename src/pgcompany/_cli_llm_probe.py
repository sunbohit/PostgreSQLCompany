"""Stdlib-only CLI wrapper for ``pgcompany-llm-probe``.

Ensures ``pgcompany-llm-probe --help`` exits cleanly (code 0) even in pure
``pip install pgcompany`` (``[core]``) environments where optional ``httpx`` is not
installed, and emits an actionable install hint instead of a raw traceback when invoked
without ``pgcompany[llm]``.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys

_MAX_PROBE_OUTPUT_TOKENS = 512


def _build_fallback_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pgcompany-llm-probe",
        description=(
            "Run live connectivity, tool-calling, multi-turn & cache telemetry probe "
            "(requires optional extra: pip install 'pgcompany[llm]')."
        ),
    )
    parser.add_argument("profile", help="Profile ID or logical role name to probe")
    parser.add_argument("--config", required=True, help="Path to YAML AppConfig file")
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required explicit confirmation before sending live API requests",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional path to local .env file loaded explicitly before auth resolution",
    )
    parser.add_argument(
        "--llm-role",
        action="append",
        default=[],
        help="Temporary role override in the form role=profile (repeatable)",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=64,
        help=f"Hard token cap per probe call (1..{_MAX_PROBE_OUTPUT_TOKENS}, default 64)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Delegate to ``pgcompany.llm.probe:main`` when ``httpx`` is installed."""
    if importlib.util.find_spec("httpx") is not None:
        from pgcompany.llm.probe import main as probe_main

        return probe_main(argv)

    # Allow ``--help`` (exit 0) without optional httpx; give a clean hint for real runs.
    _build_fallback_parser().parse_args(argv)
    print(
        "pgcompany-llm-probe requires the optional [llm] extra (httpx). "
        "Install it with: pip install 'pgcompany[llm]'",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
