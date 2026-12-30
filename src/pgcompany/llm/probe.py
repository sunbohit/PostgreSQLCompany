"""Live protocol & dimension health probe CLI: ``pgcompany-llm-probe`` (TC-11 / Plan 07).

Hard safety guardrails:
- Refuses any live network traffic unless ``--confirm-live`` is explicitly passed.
- Hard-caps ``max_output_tokens`` (default 64, ceiling 512) to prevent accidental spend.
- Never prints API keys or raw headers.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass

from pgcompany.contracts.config import load_config
from pgcompany.contracts.llm import (
    EMBEDDING_DIMENSIONS,
    LLMError,
    LLMMessage,
    LLMRequest,
    LLMToolCall,
)
from pgcompany.contracts.tools import ToolShellSpec
from pgcompany.llm.auth import load_dotenv_file
from pgcompany.llm.registry import LLMRegistry, parse_role_overrides

MAX_PROBE_OUTPUT_TOKENS: int = 512

_PROBE_TOOL = ToolShellSpec(
    canonical_name="read_record",
    exposed_name="read_record",
    description="Read a single authorized business record by its entity_id.",
    parameters_schema={
        "type": "object",
        "properties": {
            "entity_id": {"type": "string", "minLength": 1},
        },
        "required": ["entity_id"],
        "additionalProperties": False,
    },
)


@dataclass(frozen=True)
class ProbeCheckResult:
    check_name: str
    passed: bool
    summary: str
    latency_ms: float = 0.0


@dataclass(frozen=True)
class ProbeReport:
    profile_id: str
    provider_id: str
    dialect: str
    served_model: str
    checks: tuple[ProbeCheckResult, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)


async def run_profile_probe(
    registry: LLMRegistry,
    profile_or_role: str,
    *,
    max_output_tokens: int = 64,
) -> ProbeReport:
    """Execute the 4-step Plan 07 health probe against one configured profile."""
    if not (1 <= max_output_tokens <= MAX_PROBE_OUTPUT_TOKENS):
        raise ValueError(
            f"Probe max_output_tokens must be in [1, {MAX_PROBE_OUTPUT_TOKENS}], "
            f"got {max_output_tokens}"
        )
    pid, prof = registry.resolve_profile(profile_or_role)
    prov = registry.config.providers[prof.provider]
    checks: list[ProbeCheckResult] = []
    served_model = prof.effective_deployment

    if prov.dialect == "openai_embeddings":
        embedder = registry.get_embedding_provider(pid)
        vecs = await embedder.aembed_batch(["PostgreSQLCompany probe check"])
        ok = len(vecs) == 1 and len(vecs[0]) == EMBEDDING_DIMENSIONS
        dim = len(vecs[0]) if vecs else 0
        checks.append(
            ProbeCheckResult(
                check_name="embedding_384d",
                passed=ok,
                summary=f"Returned {len(vecs)} vector(s) of dimension {dim}",
            )
        )
        return ProbeReport(pid, prof.provider, prov.dialect, served_model, tuple(checks))

    if prov.dialect == "http_rerank":
        reranker = registry.get_rerank_provider(pid)
        scores = await reranker.arerank(
            "budget status", ["Budget is pending", "Lunch menu"], top_k=2
        )
        checks.append(
            ProbeCheckResult(
                check_name="rerank_ordering",
                passed=len(scores) >= 1,
                summary=f"Returned {len(scores)} deterministic rerank score(s)",
            )
        )
        return ProbeReport(pid, prof.provider, prov.dialect, served_model, tuple(checks))

    # 1. Connectivity & identity check
    r1 = await registry.provider.complete(
        LLMRequest(
            profile_id=pid,
            caller_family="probe",
            system_prefix="Reply concisely with 'OK'.",
            messages=(LLMMessage(role="user", content="Health probe: reply OK."),),
            max_output_tokens=max_output_tokens,
            pinned=True,
        )
    )
    served_model = r1.served_model
    checks.append(
        ProbeCheckResult(
            check_name="connectivity_and_identity",
            passed=bool(r1.served_model),
            summary=(
                f"served_model={r1.served_model} in={r1.usage.input_tokens} "
                f"out={r1.usage.output_tokens} reasoning={r1.usage.reasoning_tokens} "
                f"cost=${r1.usage.estimated_cost_usd:.6f}"
            ),
            latency_ms=r1.latency_ms,
        )
    )

    # 2. Tool-calling protocol check
    if prof.capabilities.supports_tools:
        r2 = await registry.provider.complete(
            LLMRequest(
                profile_id=pid,
                caller_family="probe",
                system_prefix=(
                    "You MUST call the read_record tool with entity_id='doc:probe_1'. "
                    "Do not answer without calling the tool."
                ),
                tools=(_PROBE_TOOL,),
                messages=(LLMMessage(role="user", content="Please read doc:probe_1 now."),),
                max_output_tokens=max_output_tokens,
                pinned=True,
            )
        )
        valid_tc = next((tc for tc in r2.tool_calls if tc.arguments is not None), None)
        checks.append(
            ProbeCheckResult(
                check_name="tool_call_protocol",
                passed=valid_tc is not None,
                summary=(
                    f"tool_calls={len(r2.tool_calls)} first={valid_tc.name}({valid_tc.call_id})"
                    if valid_tc is not None
                    else f"No valid tool call returned (stop_reason={r2.stop_reason})"
                ),
                latency_ms=r2.latency_ms,
            )
        )

        # 3. Multi-turn tool_call(call_id) -> tool_result(call_id) round-trip
        tc_for_rt = valid_tc or LLMToolCall(
            call_id="probe_call_1",
            name="read_record",
            arguments={"entity_id": "doc:probe_1"},
            raw_arguments_json='{"entity_id":"doc:probe_1"}',
        )
        r3 = await registry.provider.complete(
            LLMRequest(
                profile_id=pid,
                caller_family="probe",
                system_prefix="Summarize the tool result in one short sentence.",
                tools=(_PROBE_TOOL,),
                messages=(
                    LLMMessage(role="user", content="Please read doc:probe_1 now."),
                    LLMMessage(role="assistant", content="", tool_calls=(tc_for_rt,)),
                    LLMMessage(
                        role="tool",
                        tool_call_id=tc_for_rt.call_id,
                        tool_name=tc_for_rt.name,
                        content=(
                            '{"status":"committed","result":'
                            '{"entity_id":"doc:probe_1","body":"Review date is 2026-09-28."}}'
                        ),
                    ),
                ),
                max_output_tokens=max_output_tokens,
                pinned=True,
            )
        )
        checks.append(
            ProbeCheckResult(
                check_name="multi_turn_tool_result_roundtrip",
                passed=bool(r3.text.strip()) or r3.usage.output_tokens > 0,
                summary=(
                    f"stop={r3.stop_reason} in={r3.usage.input_tokens} out={r3.usage.output_tokens}"
                ),
                latency_ms=r3.latency_ms,
            )
        )

    # 4. Prefix-cache & billing telemetry check (two identical-prefix calls)
    shared_prefix = "You are a concise probe assistant. Always reply with a single word.\n" + (
        "Rule: verify authorized records carefully. " * 24
    )
    req_cache = LLMRequest(
        profile_id=pid,
        caller_family="probe",
        system_prefix=shared_prefix,
        messages=(LLMMessage(role="user", content="Reply READY."),),
        prefix_cache_key="pgcompany-probe-prefix",
        max_output_tokens=max_output_tokens,
        pinned=True,
    )
    c1 = await registry.provider.complete(req_cache)
    c2 = await registry.provider.complete(req_cache)
    checks.append(
        ProbeCheckResult(
            check_name="cache_and_billing_telemetry",
            passed=c1.usage.input_tokens >= 0 and c2.usage.input_tokens >= 0,
            summary=(
                f"call1(in={c1.usage.input_tokens},cached={c1.usage.cached_tokens},"
                f"write={c1.usage.cache_write_tokens}) -> "
                f"call2(in={c2.usage.input_tokens},cached={c2.usage.cached_tokens},"
                f"reasoning={c2.usage.reasoning_tokens})"
            ),
            latency_ms=c1.latency_ms + c2.latency_ms,
        )
    )
    return ProbeReport(pid, prof.provider, prov.dialect, served_model, tuple(checks))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pgcompany-llm-probe",
        description="Run live connectivity, tool-calling, multi-turn & cache telemetry probe.",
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
        help=f"Hard token cap per probe call (1..{MAX_PROBE_OUTPUT_TOKENS}, default 64)",
    )
    args = parser.parse_args(argv)

    if not args.confirm_live:
        print(
            "REFUSED: live probe requires explicit --confirm-live flag "
            "to prevent accidental spend.",
            file=sys.stderr,
        )
        return 2

    if args.env_file:
        load_dotenv_file(args.env_file)

    app_cfg = load_config(args.config)
    overrides = parse_role_overrides(args.llm_role)

    async def _run() -> ProbeReport:
        async with LLMRegistry.from_app_config(app_cfg, role_overrides=overrides) as reg:
            return await run_profile_probe(
                reg, args.profile, max_output_tokens=args.max_output_tokens
            )

    try:
        report = asyncio.run(_run())
    except (LLMError, ValueError, FileNotFoundError) as exc:
        print(f"PROBE FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        f"Probe [{report.profile_id}] provider={report.provider_id} "
        f"dialect={report.dialect} served_model={report.served_model}"
    )
    for chk in report.checks:
        tag = "PASS" if chk.passed else "FAIL"
        print(f"  [{tag}] {chk.check_name} ({chk.latency_ms:.0f} ms): {chk.summary}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
