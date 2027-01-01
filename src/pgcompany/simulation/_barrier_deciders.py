"""Pluggable Decision Barrier deciders & activation prompt helpers (TC-14).

Key invariants:
1. ``LLMBarrierDecider`` NEVER mutates persistent actor dialog history or turn counters during
   Phase 2; tentative turns are committed ONLY in ``on_barrier_committed()`` (carrying real
   Phase-3 ``ToolExecutionReceipt`` feedback including ``read_record`` bodies and
   ``VERSION_CONFLICT`` / ``RESERVATION_CONFLICT`` errors) and cleanly discarded in
   ``on_barrier_reverted()`` on ``OQ-02 halt`` (zero phantom history, including restoring
   ``HierarchicalContextBuilder`` delta caches!).
2. Supports up to ``max_read_rounds`` (default 2) pure read-only inspection turns inside
   Phase 2 via ``ctx.read_tool_runner`` (each read opens a ``< 2 ms`` ``READ ONLY`` PG txn at
   frozen ``(observed_seq, barrier_time)`` and closes BEFORE the next LLM call — preserving
   ``Zero-DB-During-LLM`` and exact KV Prefix Cache reuse!).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol
from uuid import UUID

from pgcompany.agents.compaction import LLMBackedCompactor
from pgcompany.agents.context_builder import HierarchicalContextBuilder
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.llm import (
    LLMMessage,
    LLMProvider,
    LLMRequest,
    LLMToolCall,
    ReasoningEffort,
)
from pgcompany.contracts.simulation import (
    BarrierCommitRecord,
    BarrierDecisionContext,
    BarrierProposal,
    ReservationRecord,
    RoleRoutingRule,
    SimEvent,
)
from pgcompany.contracts.tools import ActorIdentity, ToolExecutionReceipt
from pgcompany.contracts.trajectory import ActionProposal, WaitReason
from pgcompany.prompts import render_prompt
from pgcompany.simulation.local_clock import ActorLocalClock

_MAX_RECEIPT_CONTENT_CHARS: int = 4_000

_CREATION_TOOLS_FOR_COOLDOWN: frozenset[str] = frozenset(
    {
        "publish_document",
        "send_message",
        "schedule_meeting",
        "comment_on_document",
        "record_venue_action",
        "create_issue",
        "open_pull_request",
        "create_release",
        "schedule_oncall_shift",
        "issue_rfq",
        "submit_vendor_quote",
        "allocate_inventory_lot",
        "reserve_warehouse_dock",
    }
)
_COOLDOWN_IGNORED_READ_TOOLS: frozenset[str] = frozenset(
    {
        "read_record",
        "read_record_page",
        "search_records",
        "list_records",
        "list_obligations",
        "lookup_directory",
        "noop",
        "wait",
    }
)

_WAIT_MARKER_RE = re.compile(
    r"^\s*WAIT:(waiting_dependency|need_clarification|window_exhausted|no_actionable_work)\b",
    flags=re.IGNORECASE,
)

_WAIT_OPTIONS_BULLETS = (
    "- `WAIT:waiting_dependency — <reason>` (blocked on an external or colleague deliverable)\n"
    "     - `WAIT:need_clarification — <reason>` (missing required decision input)\n"
    "     - `WAIT:window_exhausted — <reason>` (insufficient remaining shift time today)\n"
    "     - `WAIT:no_actionable_work — <reason>` (no open work requires action now)"
)


class BarrierDecider(Protocol):
    """Pluggable actor proposal generator invoked in Phase 2 (zero DB connections open)."""

    async def propose(self, ctx: BarrierDecisionContext) -> BarrierProposal: ...


def format_reservation_guidance(
    reservations: Sequence[ReservationRecord],
    *,
    barrier_time: datetime,
) -> str:
    """Format active ``[start, end)`` reservations into concise decision-prompt guidance."""
    if not reservations:
        return (
            "You currently have no active overlapping `[start, end)` bookings in the next 24h. "
            "Remember that bookings use half-open intervals `[start, end)`: adjacent slots "
            "(e.g. `[14:00, 14:30)` followed by `[14:30, 15:00)`) are valid, while any overlap "
            "will be rejected."
        )
    windows = ", ".join(
        f"{r.activity_kind}[{r.start_at.isoformat()}, {r.end_at.isoformat()})"
        for r in reservations[:6]
    )
    suffix = f" (+{len(reservations) - 6} more)" if len(reservations) > 6 else ""
    return (
        f"Your active half-open `[start, end)` reservations near {barrier_time.isoformat()}: "
        f"{windows}{suffix}. Schedule any new long action in a non-overlapping free window "
        "(adjacent boundaries are permitted)."
    )


def render_barrier_activation_prompt(
    event: SimEvent,
    *,
    reservations: Sequence[ReservationRecord],
    override_dir: str | Path | None = None,
) -> tuple[str, str]:
    """Render externalized ``agents/barrier_activation_turn.md`` and return ``(text, sha256)``."""
    trigger_summary = str(event.payload.get("summary") or "").strip()
    if not trigger_summary:
        if event.payload:
            trigger_summary = json.dumps(event.payload, ensure_ascii=False, sort_keys=True)
        else:
            trigger_summary = f"Scheduled activation ({event.event_kind})."
    rendered = render_prompt(
        "agents/barrier_activation_turn",
        {
            "sim_time_iso": event.scheduled_time.isoformat(),
            "activation_reason": event.event_kind,
            "trigger_summary": trigger_summary,
            "reservation_guidance": format_reservation_guidance(
                reservations, barrier_time=event.scheduled_time
            ),
            "wait_options": _WAIT_OPTIONS_BULLETS,
        },
        override_dir=override_dir,
    )
    return rendered.text, rendered.prompt_sha256


def parse_structured_wait_marker(text: str) -> WaitReason | None:
    """Detect principled structured ``WAIT:<reason>`` inaction markers in model output."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        m = _WAIT_MARKER_RE.match(stripped)
        if m is not None:
            raw = m.group(1).lower()
            if raw == "waiting_dependency":
                return "waiting_dependency"
            if raw == "need_clarification":
                return "need_clarification"
            if raw == "window_exhausted":
                return "window_exhausted"
            return "no_actionable_work"
        break
    return None


def build_adjacent_action_cooldown_hint(
    recent_tools: Sequence[str],
    ctx: BarrierDecisionContext,
) -> str | None:
    """Return a gentle dynamic-tail cooldown hint if actor repeated a creation tool 2x in a row
    while unhandled obligations, pending approvals, open PRs, or incoming messages remain.

    Never forces ``tool_choice`` and never injects artificial output quotas.
    """
    if len(recent_tools) < 2:
        return None
    last_tool = recent_tools[-1]
    if last_tool not in _CREATION_TOOLS_FOR_COOLDOWN or recent_tools[-2] != last_tool:
        return None

    pending_items: list[str] = [
        f"obligation {ob.obligation_id} ({ob.state}, source={ob.source_entity_id})"
        for ob in ctx.active_obligations
        if ob.owner_id == ctx.actor_id and ob.state in ("open", "waiting")
    ]
    for rec in ctx.observation.records:
        st = str(rec.metadata.get("status") or "").lower()
        if rec.entity_type == "pull_request" and st == "open" and rec.actor_id != ctx.actor_id:
            pending_items.append(f"open PR {rec.entity_id} ({rec.title})")
        elif (
            rec.entity_type == "approval_request"
            and st == "pending"
            and rec.actor_id != ctx.actor_id
        ):
            pending_items.append(f"pending approval {rec.entity_id} ({rec.title})")
        elif (
            rec.entity_type in ("message", "system_notice")
            and rec.actor_id != ctx.actor_id
            and ctx.actor_id in (rec.metadata.get("recipients") or ())
        ):
            pending_items.append(f"incoming message {rec.entity_id} ({rec.title})")

    if not pending_items:
        return None
    shown = "; ".join(pending_items[:5])
    extra = f" (+{len(pending_items) - 5} more)" if len(pending_items) > 5 else ""
    return (
        f"[COOLDOWN NOTE] You called `{last_tool}` in your previous two consecutive turns while "
        f"existing actionable items await attention: {shown}{extra}. Consider reviewing or "
        f"advancing these existing items instead of mechanically creating duplicate records."
    )


def _format_receipt_for_history(receipt: ToolExecutionReceipt) -> str:
    payload = {
        "status": receipt.status,
        "tool": receipt.canonical_tool_name,
        "commit_seq": receipt.commit_seq,
        "error_code": receipt.error_code,
        "message": receipt.message,
        "result": receipt.result,
    }
    raw = json.dumps(payload, ensure_ascii=False, default=str)
    if len(raw) <= _MAX_RECEIPT_CONTENT_CHARS:
        return raw
    return raw[: _MAX_RECEIPT_CONTENT_CHARS - 24] + '..."truncated":true}'


StubHandler = Callable[
    [BarrierDecisionContext],
    ActionProposal
    | Sequence[ActionProposal]
    | Awaitable[ActionProposal | Sequence[ActionProposal]],
]


class StubBarrierDecider:
    """Zero-LLM deterministic stand-in decider (permanent M1+ regression baseline)."""

    def __init__(self, handler: StubHandler) -> None:
        self._handler = handler

    async def propose(self, ctx: BarrierDecisionContext) -> BarrierProposal:
        raw = self._handler(ctx)
        resolved = await raw if inspect.isawaitable(raw) else raw
        if isinstance(resolved, ActionProposal):
            proposals: tuple[ActionProposal, ...] = (resolved,)
        else:
            proposals = tuple(resolved)
        return BarrierProposal(
            event=ctx.event,
            proposals=proposals,
            prompt_sha256=ctx.prompt_sha256,
            model_calls=0,
        )


@dataclass
class _PendingActorTurn:
    actor_key: tuple[UUID, str]
    base_messages: list[LLMMessage]
    final_assistant_text: str
    phase3_tool_calls: tuple[LLMToolCall, ...]
    prev_rendered_versions: dict[str, int]
    prev_rendered_memory_ids: set[UUID]


class LLMBarrierDecider:
    """Production LLM decider using ``LLMProvider`` + ``HierarchicalContextBuilder`` + MD prompts.

    Holds ZERO database connections during inference, executes pure read-only pre-inspection
    rounds (``max_read_rounds``) on the frozen ``(observed_seq, barrier_time)`` slice, and
    commits actor dialog history ONLY after Phase 3 succeeds (preventing phantom history on
    ``OQ-02 halt`` rollback while feeding back full committed/rejected tool receipts!).
    """

    def __init__(
        self,
        provider: LLMProvider,
        *,
        role: str | None = "actor_default",
        profile_id: str | None = None,
        caller_family: str = "sim_barrier",
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        pinned: bool | None = None,
        prompt_override_dir: str | Path | None = None,
        async_compactor: LLMBackedCompactor | None = None,
        max_dialog_chars: int = 16_000,
        max_read_rounds: int = 4,
        max_write_proposals_per_barrier: int = 2,
        role_routing: Sequence[RoleRoutingRule] = (),
    ) -> None:
        if max_read_rounds < 0:
            raise ValueError("LLMBarrierDecider.max_read_rounds must be >= 0")
        if type(max_write_proposals_per_barrier) is not int or max_write_proposals_per_barrier < 1:
            raise ValueError("LLMBarrierDecider.max_write_proposals_per_barrier must be >= 1")
        self._provider = provider
        self._role = role
        self._profile_id = profile_id
        self._role_routing: tuple[RoleRoutingRule, ...] = tuple(role_routing)
        self._caller_family = caller_family
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._pinned = pinned
        self._prompt_override_dir = prompt_override_dir
        self._async_compactor = async_compactor
        self._max_dialog_chars = max_dialog_chars
        self._max_read_rounds = max_read_rounds
        self._max_write_proposals = max_write_proposals_per_barrier
        self._builders: dict[tuple[UUID, str], HierarchicalContextBuilder] = {}
        self._histories: dict[tuple[UUID, str], list[LLMMessage]] = {}
        self._turn_counts: dict[tuple[UUID, str], int] = {}
        self._recent_committed_tools: dict[tuple[UUID, str], list[str]] = {}
        self._pending_turns: dict[str, _PendingActorTurn] = {}

    def resolve_role_for_actor(self, actor: ActorIdentity | None) -> str | None:
        """Select the LLM logical role for ``actor`` using ``role_routing`` rules."""
        if self._profile_id is not None:
            return None
        if actor is not None:
            for rule in self._role_routing:
                if rule.matches(actor):
                    return rule.llm_role
        return self._role

    def _get_builder(self, ctx: BarrierDecisionContext) -> HierarchicalContextBuilder:
        key = (ctx.company_id, ctx.actor_id)
        existing = self._builders.get(key)
        if existing is not None:
            return existing
        if ctx.actor is None:
            raise ValueError(
                f"LLMBarrierDecider requires BarrierDecisionContext.actor for {ctx.actor_id!r}"
            )
        role_brief = str(ctx.actor.profile.get("role_brief") or "")
        builder = HierarchicalContextBuilder(
            actor=ctx.actor,
            visible_tools=ctx.visible_tools,
            role_responsibilities=role_brief,
            prompt_override_dir=self._prompt_override_dir,
            async_compactor=self._async_compactor,
            max_dialog_chars=self._max_dialog_chars,
        )
        self._builders[key] = builder
        self._histories[key] = []
        self._turn_counts[key] = 0
        return builder

    def on_barrier_reverted(self, events: Sequence[SimEvent]) -> None:
        """Discard tentative history & restore builder delta state when a barrier halts."""
        for ev in events:
            pending = self._pending_turns.pop(ev.dedup_token, None)
            if pending is None:
                continue
            builder = self._builders.get(pending.actor_key)
            if builder is not None:
                builder._rendered_record_versions = dict(pending.prev_rendered_versions)
                builder._rendered_memory_ids = set(pending.prev_rendered_memory_ids)

    def on_barrier_committed(
        self,
        *,
        event: SimEvent,
        records: Sequence[BarrierCommitRecord],
        receipts: Sequence[ToolExecutionReceipt],
    ) -> None:
        """Commit finalized turn + real Phase-3 tool receipts into actor dialog memory."""
        _ = records
        pending = self._pending_turns.pop(event.dedup_token, None)
        if pending is None:
            return

        new_history = list(pending.base_messages)
        if pending.phase3_tool_calls and len(receipts) == len(pending.phase3_tool_calls):
            new_history.append(
                LLMMessage(
                    role="assistant",
                    content=pending.final_assistant_text,
                    tool_calls=pending.phase3_tool_calls,
                )
            )
            for tc, rcpt in zip(pending.phase3_tool_calls, receipts, strict=True):
                new_history.append(
                    LLMMessage(
                        role="tool",
                        tool_call_id=tc.call_id,
                        tool_name=tc.name,
                        content=_format_receipt_for_history(rcpt),
                    )
                )
        else:
            summary_line = pending.final_assistant_text.strip() or "(no action)"
            new_history.append(LLMMessage(role="assistant", content=summary_line))
            if receipts:
                receipt_summary = "\n".join(_format_receipt_for_history(r) for r in receipts)
                new_history.append(
                    LLMMessage(role="user", content=f"[BARRIER RECEIPTS]\n{receipt_summary}")
                )

        self._histories[pending.actor_key] = new_history
        self._turn_counts[pending.actor_key] = self._turn_counts.get(pending.actor_key, 0) + 1
        committed_write_names = [
            r.canonical_tool_name
            for r in receipts
            if r.status in ("committed", "scheduled")
            and r.canonical_tool_name not in _COOLDOWN_IGNORED_READ_TOOLS
        ]
        if committed_write_names:
            trail = self._recent_committed_tools.setdefault(pending.actor_key, [])
            trail.append(committed_write_names[0])
            if len(trail) > 4:
                del trail[:-4]

    async def propose(self, ctx: BarrierDecisionContext) -> BarrierProposal:
        builder = self._get_builder(ctx)
        key = (ctx.company_id, ctx.actor_id)
        prev_versions = dict(builder._rendered_record_versions)
        prev_mem_ids = set(builder._rendered_memory_ids)
        next_turn_num = self._turn_counts.get(key, 0) + 1
        history = self._histories.get(key, [])

        work_window = None
        if ctx.actor is not None:
            raw_ws = ctx.actor.profile.get("work_schedule")
            if isinstance(raw_ws, dict):
                try:
                    clk = ActorLocalClock.from_work_schedule_json(
                        raw_ws, default_timezone=ctx.actor.timezone
                    )
                    work_window = clk.current_working_window(ctx.barrier_time)
                except ValueError:
                    work_window = None

        cooldown_hint = build_adjacent_action_cooldown_hint(
            self._recent_committed_tools.get(key, ()), ctx
        )

        phase2_reads: list[tuple[str, int, str]] = []
        try:
            assembled = await builder.aassemble(
                obs=ctx.observation,
                task_prompt=ctx.activation_prompt,
                dialog_history=history,
                obligations=ctx.active_obligations,
                work_window=work_window,
                append_dynamic_tail=True,
                delta_mode=next_turn_num > 1,
            )
            combined_prompt_sha = canonical_sha256(
                {
                    "static_prefix_prompt_sha256": builder.static_prefix.prompt_sha256,
                    "activation_prompt_sha256": ctx.prompt_sha256,
                }
            )

            turn_messages: list[LLMMessage] = list(assembled.messages)
            if cooldown_hint and turn_messages and turn_messages[-1].role == "user":
                turn_messages[-1] = LLMMessage(
                    role="user",
                    content=f"{turn_messages[-1].content}\n\n{cooldown_hint}",
                )
            total_model_calls = 0
            resp = None
            valid_calls: tuple[LLMToolCall, ...] = ()

            effective_role = self.resolve_role_for_actor(ctx.actor)
            for read_round in range(self._max_read_rounds + 1):
                req = LLMRequest(
                    messages=tuple(turn_messages),
                    system_prefix=builder.static_prefix.system_text,
                    tools=builder.static_prefix.tools,
                    role=effective_role,
                    profile_id=self._profile_id,
                    company_id=ctx.company_id,
                    caller_family=self._caller_family,
                    prefix_cache_key=builder.static_prefix.sha256,
                    max_output_tokens=self._max_output_tokens,
                    temperature=self._temperature,
                    reasoning_effort=self._reasoning_effort,
                    pinned=self._pinned,
                )
                resp = await self._provider.complete(req)
                total_model_calls += 1

                valid_calls = tuple(tc for tc in resp.tool_calls if tc.arguments is not None)
                all_read_only = (
                    bool(valid_calls)
                    and len(valid_calls) == len(resp.tool_calls)
                    and all(tc.name in ctx.read_only_tool_names for tc in valid_calls)
                )
                if (
                    all_read_only
                    and ctx.read_tool_runner is not None
                    and read_round < self._max_read_rounds
                ):
                    turn_messages.append(
                        LLMMessage(role="assistant", content=resp.text, tool_calls=valid_calls)
                    )
                    for tc in valid_calls:
                        args = tc.arguments if tc.arguments is not None else {}
                        rcpt = await asyncio.to_thread(ctx.read_tool_runner, tc.name, args)
                        if rcpt.status == "committed" and isinstance(
                            rcpt.result.get("entity_id"), str
                        ):
                            raw_ver = rcpt.result.get("version")
                            ver_int = int(raw_ver) if isinstance(raw_ver, int) else 1
                            phase2_reads.append(
                                (
                                    str(rcpt.result["entity_id"]),
                                    max(1, ver_int),
                                    str(rcpt.result.get("title") or rcpt.result["entity_id"]),
                                )
                            )
                        turn_messages.append(
                            LLMMessage(
                                role="tool",
                                tool_call_id=tc.call_id,
                                tool_name=tc.name,
                                content=_format_receipt_for_history(rcpt),
                            )
                        )
                    continue
                break

            if resp is None:  # pragma: no cover - loop always executes at least once
                raise RuntimeError("LLMBarrierDecider produced no response")

            # Enforce restrained max_write_proposals_per_barrier (default 2: e.g. write + notify)
            capped_calls: list[LLMToolCall] = []
            write_calls_kept = 0
            for tc in valid_calls:
                if tc.name in ctx.read_only_tool_names:
                    capped_calls.append(tc)
                elif write_calls_kept < self._max_write_proposals:
                    capped_calls.append(tc)
                    write_calls_kept += 1
            valid_calls = tuple(capped_calls)

            # Stash tentative turn ONLY; never mutate _histories until Phase 3 commits!
            self._pending_turns[ctx.event.dedup_token] = _PendingActorTurn(
                actor_key=key,
                base_messages=turn_messages,
                final_assistant_text=resp.text,
                phase3_tool_calls=valid_calls,
                prev_rendered_versions=prev_versions,
                prev_rendered_memory_ids=prev_mem_ids,
            )
        except BaseException:
            # Roll back delta-mode rendered-version/memory trackers immediately if proposal
            # fails mid-turn (e.g. HTTP 429) so barrier retries never blind this actor!
            self._pending_turns.pop(ctx.event.dedup_token, None)
            builder._rendered_record_versions = dict(prev_versions)
            builder._rendered_memory_ids = set(prev_mem_ids)
            raise

        if resp.tool_calls:
            if not valid_calls:
                return BarrierProposal(
                    event=ctx.event,
                    proposals=(
                        ActionProposal.wait(
                            "need_clarification",
                            content_text="Malformed tool arguments returned by model",
                            token_ids=resp.token_ids,
                            logprobs=resp.logprobs,
                        ),
                    ),
                    prompt_sha256=combined_prompt_sha,
                    model_calls=total_model_calls,
                    raw_text=resp.text,
                    notes="all_tool_calls_had_parse_error",
                )
            proposals = tuple(
                ActionProposal.tool_call(
                    tc.name,
                    tc.arguments,
                    content_text=resp.text if idx == 0 else "",
                    token_ids=resp.token_ids if idx == 0 else None,
                    logprobs=resp.logprobs if idx == 0 else None,
                )
                for idx, tc in enumerate(valid_calls)
                if tc.arguments is not None
            )
            return BarrierProposal(
                event=ctx.event,
                proposals=proposals,
                prompt_sha256=combined_prompt_sha,
                model_calls=total_model_calls,
                raw_text=resp.text,
                phase2_read_entities=tuple(phase2_reads),
            )

        wait_reason = parse_structured_wait_marker(resp.text)
        if wait_reason is not None:
            return BarrierProposal(
                event=ctx.event,
                proposals=(
                    ActionProposal.wait(
                        wait_reason,
                        content_text=resp.text,
                        token_ids=resp.token_ids,
                        logprobs=resp.logprobs,
                    ),
                ),
                prompt_sha256=combined_prompt_sha,
                model_calls=total_model_calls,
                raw_text=resp.text,
                phase2_read_entities=tuple(phase2_reads),
            )
        return BarrierProposal(
            event=ctx.event,
            proposals=(
                ActionProposal.final_response(
                    resp.text,
                    token_ids=resp.token_ids,
                    logprobs=resp.logprobs,
                ),
            ),
            prompt_sha256=combined_prompt_sha,
            model_calls=total_model_calls,
            raw_text=resp.text,
            phase2_read_entities=tuple(phase2_reads),
        )


__all__ = [
    "BarrierDecider",
    "LLMBarrierDecider",
    "StubBarrierDecider",
    "StubHandler",
    "build_adjacent_action_cooldown_hint",
    "format_reservation_guidance",
    "parse_structured_wait_marker",
    "render_barrier_activation_prompt",
]
