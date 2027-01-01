"""Minimal, transparent reference LLM Harness: ``LLMDecisionAdapter`` (TC-11 / Plan 07).

Design philosophy (mini-swe-agent style):
- Thin, readable, zero magic, and 100% replaceable by any external Agent/RL framework.
- Strictly obeys ``R2-AGENTS-NO-STORE`` (zero ``store/`` imports) and imports zero ``httpx``
  (depends ONLY on pure ``pgcompany.contracts.*`` and ``LocalEnvSession``).
- Enforces strict 3-phase ``Zero-DB-During-LLM`` execution:
    Phase 1: ``session.reset()`` short READ ONLY PG transaction -> immediately closed.
    Phase 2: ``await provider.complete(req)`` with ZERO open database connections/transactions.
    Phase 3: ``session.step()`` short ACID write/read transaction -> immediately closed.
- Preserves exact multi-tool ``call_id`` pairing, audits malformed JSON ``parse_error`` with
  bounded retries (never fabricating arguments), and maps ``LLMError`` to ``InfraErrorInfo``
  so outages/rate-limits/budgets are NEVER misclassified as model failures (SF-10 / OQ-02).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pgcompany.agents.env_session import EnvSession
from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.llm import (
    LLMError,
    LLMMessage,
    LLMProvider,
    LLMRequest,
    LLMToolCall,
    LLMUsage,
    ReasoningEffort,
)
from pgcompany.contracts.observation import ObservationEnvelope
from pgcompany.contracts.tools import ToolShellSpec
from pgcompany.contracts.trajectory import (
    ActionProposal,
    InfraErrorInfo,
    SessionStateSnapshot,
    StepOutcome,
)
from pgcompany.contracts.verification import StepMode, TaskAnchor

_TRUNCATED_STOP_REASONS: frozenset[str] = frozenset(
    {"length", "max_tokens", "max_output_tokens", "incomplete"}
)


def _is_truncated_stop_reason(stop_reason: str) -> bool:
    low = stop_reason.strip().lower()
    return low in _TRUNCATED_STOP_REASONS or low.startswith("incomplete:")


class AdapterEnvSession(EnvSession, Protocol):
    """Structural session protocol satisfied by ``LocalEnvSession`` and Path A / offline fakes."""

    @property
    def system_prompt_text(self) -> str: ...

    @property
    def prefix_sha256(self) -> str: ...

    @property
    def visible_tools(self) -> tuple[ToolShellSpec, ...]: ...

    @property
    def done(self) -> bool: ...

    async def reset(
        self,
        anchor: TaskAnchor,
        branch: BranchScope | None = None,
        step_mode: StepMode | None = None,
    ) -> ObservationEnvelope: ...

    def snapshot_state(self) -> SessionStateSnapshot: ...

    def record_infra_error(self, infra: InfraErrorInfo, /) -> object: ...

    def record_parse_error_turn(
        self,
        *,
        raw_text: str,
        tool_name: str,
        raw_arguments_json: str,
        error_message: str,
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> object: ...

    def terminate_episode_without_response(
        self,
        reason: str,
        *,
        stop_reason: str | None = None,
        token_ids: tuple[int, ...] | None = None,
        logprobs: tuple[float, ...] | None = None,
    ) -> object: ...


class ContextBuilder(Protocol):
    """Optional sync context/compaction seam for TC-12 (3-tier memory + prefix + compaction).

    Returns ``(optional_system_prefix_override, messages_for_turn)``; returning ``None`` for the
    first element reuses ``session.system_prompt_text`` unchanged.
    """

    def build_turn_context(
        self,
        *,
        obs: ObservationEnvelope,
        task_prompt: str,
        history: Sequence[LLMMessage],
        turn_number: int,
    ) -> tuple[str | None, tuple[LLMMessage, ...]]: ...


class AsyncContextBuilder(Protocol):
    """Async context/compaction seam (used automatically when ``abuild_turn_context`` exists)."""

    async def abuild_turn_context(
        self,
        *,
        obs: ObservationEnvelope,
        task_prompt: str,
        history: Sequence[LLMMessage],
        turn_number: int,
    ) -> tuple[str | None, tuple[LLMMessage, ...]]: ...


@dataclass(frozen=True)
class ParseErrorRecord:
    """Faithful audit record for a malformed LLM tool-call JSON payload."""

    turn_number: int
    call_id: str
    tool_name: str
    raw_arguments_json: str
    error_message: str


@dataclass(frozen=True)
class AdapterCallTelemetry:
    """Per-call model provenance, usage, and raw output record (TC-11 contract #5)."""

    turn_number: int
    provider_id: str
    profile_id: str
    dialect: str
    requested_model: str
    served_model: str
    stop_reason: str
    latency_ms: float
    usage: LLMUsage
    raw_text: str
    tool_calls: tuple[LLMToolCall, ...]
    request_id: str | None = None


@dataclass(frozen=True)
class AdapterEpisodeResult:
    """Structured summary of one ``LLMDecisionAdapter.run_episode()`` execution."""

    final_response: str | None
    terminated_reason: str
    calls: tuple[AdapterCallTelemetry, ...]
    parse_errors: tuple[ParseErrorRecord, ...]
    step_outcomes: tuple[StepOutcome, ...]
    infra_error: InfraErrorInfo | None

    @property
    def total_usage(self) -> LLMUsage:
        return LLMUsage(
            input_tokens=sum(c.usage.input_tokens for c in self.calls),
            cached_tokens=sum(c.usage.cached_tokens for c in self.calls),
            cache_write_tokens=sum(c.usage.cache_write_tokens for c in self.calls),
            output_tokens=sum(c.usage.output_tokens for c in self.calls),
            reasoning_tokens=sum(c.usage.reasoning_tokens for c in self.calls),
            estimated_cost_usd=round(sum(c.usage.estimated_cost_usd for c in self.calls), 8),
        )


def render_observation_prompt(
    obs: ObservationEnvelope,
    task_prompt: str,
    *,
    max_records: int = 40,
) -> str:
    """Render role-visible ``ObservationEnvelope`` + task prompt with zero hidden columns."""
    lines: list[str] = [
        f"Current simulation time: {obs.as_of.isoformat()}",
        f"Acting principal: {obs.principal_id} (snapshot_seq={obs.snapshot_seq})",
        "",
        f"Authorized visible records ({len(obs.records)} total):",
    ]
    if not obs.records:
        lines.append("  (none)")
    else:
        for rec in obs.records[:max_records]:
            parent_note = f" [in {rec.parent_title}]" if rec.parent_title else ""
            snippet = rec.summary_snippet.replace("\n", " ").strip()
            lines.append(
                f"  - {rec.entity_id} (v{rec.version}, {rec.entity_type}, "
                f"available={rec.available_at.isoformat()}){parent_note}: "
                f"{rec.title} — {snippet}"
            )
        if len(obs.records) > max_records:
            lines.append(f"  ... ({len(obs.records) - max_records} more records omitted)")

    if obs.memories:
        lines.append("")
        lines.append(
            "Subjective memory notes (non-authoritative; verify against records/receipts):"
        )
        for mem in obs.memories[:15]:
            lines.append(f"  - [{mem.memory_kind}] {mem.content_text}")

    lines.extend(
        [
            "",
            "Use the provided tools (such as read_record) whenever you need full record bodies, "
            "metadata, or to perform authorized actions. When ready, provide your final response.",
            "",
            f"Task:\n{task_prompt}",
        ]
    )
    return "\n".join(lines)


class LLMDecisionAdapter:
    """Minimal 3-phase ``EnvSession`` driver backed by any ``LLMProvider`` Protocol."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        role: str | None = "actor_default",
        profile_id: str | None = None,
        caller_family: str = "agent_turn",
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        pinned: bool | None = None,
        max_turns: int = 12,
        max_parse_retries: int = 2,
        context_builder: ContextBuilder | AsyncContextBuilder | None = None,
        wrap_up_hint_threshold: int | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError("LLMDecisionAdapter.max_turns must be >= 1")
        if max_parse_retries < 0:
            raise ValueError("LLMDecisionAdapter.max_parse_retries must be >= 0")
        if wrap_up_hint_threshold is not None and (
            type(wrap_up_hint_threshold) is not int or wrap_up_hint_threshold < 1
        ):
            raise ValueError("LLMDecisionAdapter.wrap_up_hint_threshold must be an integer >= 1")
        self._provider = provider
        self._role = role
        self._profile_id = profile_id
        self._caller_family = caller_family
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._pinned = pinned
        self._max_turns = max_turns
        self._max_parse_retries = max_parse_retries
        self._context_builder: ContextBuilder | AsyncContextBuilder | None = context_builder
        self._wrap_up_hint_threshold = wrap_up_hint_threshold

    async def run_episode(
        self,
        session: AdapterEnvSession,
        anchor: TaskAnchor,
        task_prompt: str,
        *,
        branch: BranchScope | None = None,
        step_mode: StepMode | None = None,
    ) -> AdapterEpisodeResult:
        """Execute a complete episode strictly observing ``Zero-DB-During-LLM``."""
        # Phase 1: short READ ONLY PG transaction inside session.reset() -> closed immediately!
        current_obs = await session.reset(anchor, branch=branch, step_mode=step_mode)

        messages: list[LLMMessage] = [
            LLMMessage(role="user", content=render_observation_prompt(current_obs, task_prompt))
        ]
        calls: list[AdapterCallTelemetry] = []
        parse_errors: list[ParseErrorRecord] = []
        step_outcomes: list[StepOutcome] = []
        consecutive_parse_failures = 0

        for turn_num in range(1, self._max_turns + 1):
            sys_prefix = session.system_prompt_text
            prefix_key = session.prefix_sha256
            turn_tools = session.visible_tools
            turn_messages: tuple[LLMMessage, ...] = tuple(messages)
            if self._context_builder is not None:
                abuild = getattr(self._context_builder, "abuild_turn_context", None)
                if callable(abuild):
                    sys_override, turn_messages = await abuild(
                        obs=current_obs,
                        task_prompt=task_prompt,
                        history=messages,
                        turn_number=turn_num,
                    )
                else:
                    sync_build = getattr(self._context_builder, "build_turn_context")  # noqa: B009
                    sys_override, turn_messages = sync_build(
                        obs=current_obs,
                        task_prompt=task_prompt,
                        history=messages,
                        turn_number=turn_num,
                    )
                if sys_override is not None:
                    sys_prefix = sys_override
                static_bundle = getattr(self._context_builder, "static_prefix", None)
                if static_bundle is not None:
                    if isinstance(getattr(static_bundle, "sha256", None), str):
                        prefix_key = static_bundle.sha256
                    bundle_tools = getattr(static_bundle, "tools", None)
                    if isinstance(bundle_tools, tuple) and bundle_tools:
                        turn_tools = bundle_tools
                # Keep local history synced with what Turn 1 (or compaction/delta) actually sent
                # so Turn 1 -> Turn 2 preserve a byte-identical KV Prefix Cache!
                messages = list(turn_messages)

            req = LLMRequest(
                messages=turn_messages,
                system_prefix=sys_prefix,
                tools=turn_tools,
                role=self._role if self._profile_id is None else None,
                profile_id=self._profile_id,
                company_id=anchor.company_id,
                caller_family=self._caller_family,
                prefix_cache_key=prefix_key,
                max_output_tokens=self._max_output_tokens,
                temperature=self._temperature,
                reasoning_effort=self._reasoning_effort,
                pinned=self._pinned,
            )

            # Phase 2: ZERO database connections or transactions held during LLM inference!
            try:
                resp = await self._provider.complete(req)
            except LLMError as exc:
                infra = InfraErrorInfo(
                    error_type=type(exc).__name__,
                    message=str(exc),
                    retryable=exc.retryable,
                )
                session.record_infra_error(infra)
                return AdapterEpisodeResult(
                    final_response=None,
                    terminated_reason="llm_infra_error",
                    calls=tuple(calls),
                    parse_errors=tuple(parse_errors),
                    step_outcomes=tuple(step_outcomes),
                    infra_error=infra,
                )

            calls.append(
                AdapterCallTelemetry(
                    turn_number=turn_num,
                    provider_id=resp.provider_id,
                    profile_id=resp.profile_id,
                    dialect=resp.dialect,
                    requested_model=resp.requested_model,
                    served_model=resp.served_model,
                    stop_reason=resp.stop_reason,
                    latency_ms=resp.latency_ms,
                    usage=resp.usage,
                    raw_text=resp.text,
                    tool_calls=resp.tool_calls,
                    request_id=resp.request_id,
                )
            )

            # Phase 3A: No tool calls — detect reasoning/output truncation vs normal final answer
            if not resp.tool_calls:
                if not resp.text.strip() and _is_truncated_stop_reason(resp.stop_reason):
                    session.terminate_episode_without_response(
                        "output_truncated",
                        stop_reason=resp.stop_reason,
                        token_ids=resp.token_ids,
                        logprobs=resp.logprobs,
                    )
                    return AdapterEpisodeResult(
                        final_response=None,
                        terminated_reason="output_truncated",
                        calls=tuple(calls),
                        parse_errors=tuple(parse_errors),
                        step_outcomes=tuple(step_outcomes),
                        infra_error=None,
                    )
                outcome = await session.step(
                    ActionProposal.final_response(
                        resp.text,
                        token_ids=resp.token_ids,
                        logprobs=resp.logprobs,
                    )
                )
                step_outcomes.append(outcome)
                return AdapterEpisodeResult(
                    final_response=resp.text,
                    terminated_reason="final_response",
                    calls=tuple(calls),
                    parse_errors=tuple(parse_errors),
                    step_outcomes=tuple(step_outcomes),
                    infra_error=outcome.infra_error,
                )

            # Phase 3B: Validate tool-call JSON payloads; faithfully record in trajectory & retry.
            # Model formatting errors are NEVER infra_error (preserves SF-10 eval denominator!).
            bad_calls = [tc for tc in resp.tool_calls if tc.arguments is None]
            if bad_calls:
                consecutive_parse_failures += 1
                for idx, bc in enumerate(bad_calls):
                    err_msg = bc.parse_error or "Invalid tool arguments JSON"
                    parse_errors.append(
                        ParseErrorRecord(
                            turn_number=turn_num,
                            call_id=bc.call_id,
                            tool_name=bc.name,
                            raw_arguments_json=bc.raw_arguments_json,
                            error_message=err_msg,
                        )
                    )
                    session.record_parse_error_turn(
                        raw_text=resp.text if idx == 0 else "",
                        tool_name=bc.name,
                        raw_arguments_json=bc.raw_arguments_json,
                        error_message=err_msg,
                        token_ids=resp.token_ids if idx == 0 else None,
                        logprobs=resp.logprobs if idx == 0 else None,
                    )

                # Replay safe valid JSON ("{}") inside history tool_calls so strict gateways/vLLM
                # never reject the retry request with HTTP 400, while attaching raw preview in tool.
                safe_replay_calls = tuple(
                    tc
                    if tc.arguments is not None
                    else LLMToolCall(
                        call_id=tc.call_id,
                        name=tc.name,
                        arguments={},
                        raw_arguments_json="{}",
                    )
                    for tc in resp.tool_calls
                )
                messages.append(
                    LLMMessage(role="assistant", content=resp.text, tool_calls=safe_replay_calls)
                )
                for tc in resp.tool_calls:
                    if tc.arguments is None:
                        err_payload: dict[str, object] = {
                            "status": "parse_error",
                            "error": tc.parse_error or "Invalid tool arguments JSON",
                            "raw_arguments_preview": tc.raw_arguments_json[:200],
                        }
                    else:
                        err_payload = {
                            "status": "parse_error",
                            "error": (
                                "Skipped because a sibling tool call had malformed JSON arguments"
                            ),
                        }
                    messages.append(
                        LLMMessage(
                            role="tool",
                            tool_call_id=tc.call_id,
                            tool_name=tc.name,
                            content=json.dumps(err_payload, ensure_ascii=False),
                        )
                    )
                if consecutive_parse_failures > self._max_parse_retries:
                    session.terminate_episode_without_response("parse_error_exhausted")
                    return AdapterEpisodeResult(
                        final_response=None,
                        terminated_reason="parse_error_exhausted",
                        calls=tuple(calls),
                        parse_errors=tuple(parse_errors),
                        step_outcomes=tuple(step_outcomes),
                        infra_error=None,
                    )
                continue

            # Phase 3C: Execute valid tool calls sequentially via short-lived session.step() txns
            consecutive_parse_failures = 0
            messages.append(
                LLMMessage(role="assistant", content=resp.text, tool_calls=resp.tool_calls)
            )
            aborted_infra: InfraErrorInfo | None = None
            session_stopped = False

            for idx, tc in enumerate(resp.tool_calls):
                if session_stopped or session.done:
                    messages.append(
                        LLMMessage(
                            role="tool",
                            tool_call_id=tc.call_id,
                            tool_name=tc.name,
                            content='{"status":"skipped","message":"Session already terminated"}',
                        )
                    )
                    continue

                args = tc.arguments
                if args is None:
                    raise RuntimeError("Unexpected unparsed tool arguments in execution phase")
                outcome = await session.step(
                    ActionProposal.tool_call(
                        tc.name,
                        args,
                        content_text=resp.text if idx == 0 else "",
                        token_ids=resp.token_ids if idx == 0 else None,
                        logprobs=resp.logprobs if idx == 0 else None,
                    )
                )
                step_outcomes.append(outcome)
                if outcome.observation is not None:
                    current_obs = outcome.observation
                tool_text = (
                    outcome.emitted_turns[-1].content_text
                    if outcome.emitted_turns
                    else '{"status":"error","message":"Empty environment response"}'
                )
                if (
                    self._wrap_up_hint_threshold is not None
                    and not outcome.done
                    and idx == len(resp.tool_calls) - 1
                    and "[STEP BUDGET NOTICE]" not in tool_text
                ):
                    rem_turns = self._max_turns - turn_num
                    sess_rem = getattr(session, "remaining_steps", None)
                    eff_rem = min(rem_turns, sess_rem) if isinstance(sess_rem, int) else rem_turns
                    if 0 < eff_rem <= self._wrap_up_hint_threshold:
                        tool_text = (
                            f"{tool_text}\n"
                            f"[STEP BUDGET NOTICE] {eff_rem} turn(s) remaining. "
                            "Finish any final verification now and provide your concise, "
                            "grounded final response."
                        )
                messages.append(
                    LLMMessage(
                        role="tool",
                        tool_call_id=tc.call_id,
                        tool_name=tc.name,
                        content=tool_text,
                    )
                )
                if outcome.infra_error is not None:
                    aborted_infra = outcome.infra_error
                    session_stopped = True
                elif outcome.done:
                    session_stopped = True

            if aborted_infra is not None:
                return AdapterEpisodeResult(
                    final_response=None,
                    terminated_reason="session_infra_error",
                    calls=tuple(calls),
                    parse_errors=tuple(parse_errors),
                    step_outcomes=tuple(step_outcomes),
                    infra_error=aborted_infra,
                )
            if session_stopped:
                return AdapterEpisodeResult(
                    final_response=session.snapshot_state().final_response,
                    terminated_reason="session_max_steps",
                    calls=tuple(calls),
                    parse_errors=tuple(parse_errors),
                    step_outcomes=tuple(step_outcomes),
                    infra_error=None,
                )

        return AdapterEpisodeResult(
            final_response=session.snapshot_state().final_response,
            terminated_reason="adapter_max_turns",
            calls=tuple(calls),
            parse_errors=tuple(parse_errors),
            step_outcomes=tuple(step_outcomes),
            infra_error=None,
        )


__all__ = [
    "AdapterCallTelemetry",
    "AdapterEnvSession",
    "AdapterEpisodeResult",
    "AsyncContextBuilder",
    "ContextBuilder",
    "LLMDecisionAdapter",
    "ParseErrorRecord",
    "render_observation_prompt",
]
