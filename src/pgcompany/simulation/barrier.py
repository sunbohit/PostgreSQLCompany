"""Three-phase Causal Decision Barrier & pluggable Deciders (TC-14 / Chapter 05 / OQ-02).

Strictly enforces the three core guarantees of virtual-time decision barriers:
1. **Zero-DB-During-LLM**:
   - Phase 1 (short PG transaction, ``< 5 ms``): claim all ``phase=1`` activations at ``T``
     as ``in_flight``, construct each actor's read-only ``ObservationEnvelope``, authoritative
     ``obligations``, active ``[T, T+24h)`` reservations, and rendered externalized Markdown
     activation prompt, then IMMEDIATELY commit and release the DB connection.
   - Phase 2 (zero DB connections open): collect all in-flight actor proposals concurrently
     via ``asyncio.gather``. Until every proposal converges, ``companies.sim_clock`` stays
     strictly pinned at ``T``.
   - Phase 3 (short PG transactions, ``< 5 ms`` each): commit converged proposals in STRICT
     pre-assigned ``reserved_seq ASC`` order (NEVER HTTP completion order!), passing each tool
     call through ``kernel.tool_compile.execute_tool()`` with deterministic ``command_id``.
2. **Long Actions Never Block the Barrier** (TC-14 Stop Condition):
   - A tool returning ``status == "scheduled"`` records its ``[start, end)`` reservations and
     future ``phase=0`` completion event and immediately finishes the barrier.
3. **Honest Infrastructure Timeout Handling (OQ-02)**:
   - ``halt`` (default): reverts claimed ``in_flight`` rows back to ``pending`` with zero
     partial commits, keeps ``sim_clock == T``, and raises ``BarrierTimeoutHaltError``.
   - ``skip_with_disclosure``: marks failed events ``missed`` (never faked as actor ``wait``),
     emits ``BarrierFailureDisclosure``, and trips ``MissingRateCircuitBreakerError`` when
     cumulative missing rate exceeds ``max_missing_rate``.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import psycopg

from pgcompany.agents.compaction import LLMBackedCompactor
from pgcompany.agents.context_builder import HierarchicalContextBuilder
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.llm import (
    LLMError,
    LLMMessage,
    LLMProvider,
    LLMRequest,
    ReasoningEffort,
)
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    BarrierCommitRecord,
    BarrierDecisionContext,
    BarrierFailureDisclosure,
    BarrierOutcome,
    BarrierProposal,
    BarrierTimeoutHaltError,
    BarrierTimeoutPolicy,
    MissingRateCircuitBreakerError,
    ReservationRecord,
    SimEvent,
)
from pgcompany.contracts.tools import ToolCallRequest, ToolShellProfile
from pgcompany.contracts.trajectory import ActionProposal, WaitReason
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.reservations import list_active_reservations
from pgcompany.kernel.tool_compile import execute_tool, load_session_bootstrap_cur
from pgcompany.prompts import render_prompt
from pgcompany.simulation.observe import observe, observe_actor_obligations
from pgcompany.store import sim_queue_repo

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]

_WAIT_MARKER_RE = re.compile(
    r"^\s*WAIT:(waiting_dependency|need_clarification|no_actionable_work)\b",
    flags=re.IGNORECASE,
)

_WAIT_OPTIONS_BULLETS = (
    "- `WAIT:waiting_dependency — <reason>` (blocked on an external or colleague deliverable)\n"
    "     - `WAIT:need_clarification — <reason>` (missing required decision input)\n"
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
            return "no_actionable_work"
        break
    return None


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


class LLMBarrierDecider:
    """Production LLM decider using ``LLMProvider`` + ``HierarchicalContextBuilder`` + MD prompts.

    Holds ZERO database connections: consumes the immutable ``BarrierDecisionContext`` built in
    Phase 1 and preserves a byte-identical Section-1 Static Prefix per actor for KV Prefix Cache.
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
    ) -> None:
        self._provider = provider
        self._role = role
        self._profile_id = profile_id
        self._caller_family = caller_family
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._reasoning_effort = reasoning_effort
        self._pinned = pinned
        self._prompt_override_dir = prompt_override_dir
        self._async_compactor = async_compactor
        self._max_dialog_chars = max_dialog_chars
        self._builders: dict[tuple[UUID, str], HierarchicalContextBuilder] = {}
        self._histories: dict[tuple[UUID, str], list[LLMMessage]] = {}
        self._turn_counts: dict[tuple[UUID, str], int] = {}

    def _get_builder(self, ctx: BarrierDecisionContext) -> HierarchicalContextBuilder:
        key = (ctx.company_id, ctx.actor_id)
        existing = self._builders.get(key)
        if existing is not None:
            return existing
        if ctx.actor is None:
            raise ValueError(
                f"LLMBarrierDecider requires BarrierDecisionContext.actor for {ctx.actor_id!r}"
            )
        builder = HierarchicalContextBuilder(
            actor=ctx.actor,
            visible_tools=ctx.visible_tools,
            prompt_override_dir=self._prompt_override_dir,
            async_compactor=self._async_compactor,
            max_dialog_chars=self._max_dialog_chars,
        )
        self._builders[key] = builder
        self._histories[key] = []
        self._turn_counts[key] = 0
        return builder

    async def propose(self, ctx: BarrierDecisionContext) -> BarrierProposal:
        builder = self._get_builder(ctx)
        key = (ctx.company_id, ctx.actor_id)
        turn_num = self._turn_counts[key] + 1
        self._turn_counts[key] = turn_num
        history = self._histories[key]

        assembled = await builder.aassemble(
            obs=ctx.observation,
            task_prompt=ctx.activation_prompt,
            dialog_history=history,
            obligations=ctx.active_obligations,
            append_dynamic_tail=True,
            delta_mode=turn_num > 1,
        )
        combined_prompt_sha = canonical_sha256(
            {
                "static_prefix_prompt_sha256": builder.static_prefix.prompt_sha256,
                "activation_prompt_sha256": ctx.prompt_sha256,
            }
        )
        req = LLMRequest(
            messages=assembled.messages,
            system_prefix=builder.static_prefix.system_text,
            tools=builder.static_prefix.tools,
            role=self._role if self._profile_id is None else None,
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

        # Keep concise, valid tool-free summary in actor's cross-barrier dialog memory
        summary_line = resp.text.strip() or (
            "Proposed tools: " + ", ".join(tc.name for tc in resp.tool_calls)
        )
        self._histories[key] = [
            *assembled.messages,
            LLMMessage(role="assistant", content=summary_line),
        ]

        if resp.tool_calls:
            valid_calls = [tc for tc in resp.tool_calls if tc.arguments is not None]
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
                    model_calls=1,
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
                model_calls=1,
                raw_text=resp.text,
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
                model_calls=1,
                raw_text=resp.text,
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
            model_calls=1,
            raw_text=resp.text,
        )


def _classify_proposal_exception(exc: BaseException) -> tuple[str, str, bool]:
    if isinstance(exc, LLMError):
        return type(exc).__name__, str(exc), exc.retryable
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "BarrierProposalTimeoutError", str(exc) or "Proposal timed out", True
    return type(exc).__name__, str(exc), False


class DecisionBarrier:
    """Executes one timestamp's ``phase=1`` Decision Barrier with strict causal ordering."""

    def __init__(
        self,
        *,
        conn_factory: ConnFactory,
        company_id: UUID,
        worker_epoch: int,
        registry: DomainPackRegistry,
        decider: BarrierDecider,
        timeout_policy: BarrierTimeoutPolicy = "halt",
        proposal_timeout_seconds: float | None = None,
        max_concurrency: int = 16,
        max_missing_rate: float = 0.25,
        min_samples_for_missing_breaker: int = 4,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
        shell_profile: ToolShellProfile | None = None,
        prompt_override_dir: str | Path | None = None,
        allowed_lifecycle_states: Sequence[str] = sim_queue_repo.DEFAULT_SCHEDULER_WRITABLE_STATES,
        _on_proposals_gathering: Callable[[datetime, tuple[SimEvent, ...]], Awaitable[None] | None]
        | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("DecisionBarrier.max_concurrency must be >= 1")
        if proposal_timeout_seconds is not None and proposal_timeout_seconds <= 0.0:
            raise ValueError("DecisionBarrier.proposal_timeout_seconds must be > 0")
        if not (0.0 <= max_missing_rate <= 1.0):
            raise ValueError("DecisionBarrier.max_missing_rate must be in [0.0, 1.0]")
        self._conn_factory = conn_factory
        self._company_id = company_id
        self._worker_epoch = worker_epoch
        self._registry = registry
        self._decider = decider
        self._timeout_policy = timeout_policy
        self._proposal_timeout_seconds = proposal_timeout_seconds
        self._max_concurrency = max_concurrency
        self._max_missing_rate = max_missing_rate
        self._min_samples = max(1, min_samples_for_missing_breaker)
        self._memory_revocation_mode = memory_revocation_mode
        self._shell_profile = shell_profile or ToolShellProfile()
        self._prompt_override_dir = prompt_override_dir
        self._allowed_states = tuple(allowed_lifecycle_states)
        self._on_proposals_gathering = _on_proposals_gathering

        # Cumulative OQ-02 missing-rate counters across barriers
        self.total_decisions_attempted: int = 0
        self.total_disclosures: int = 0

    @property
    def missing_rate(self) -> float:
        if self.total_decisions_attempted == 0:
            return 0.0
        return self.total_disclosures / self.total_decisions_attempted

    def _phase1_claim_and_build_contexts(
        self, barrier_time: datetime
    ) -> tuple[int, tuple[SimEvent, ...], tuple[BarrierDecisionContext, ...]]:
        """Phase 1 (short PG transaction): claim ``phase=1`` rows & build immutable read views."""
        with self._conn_factory() as conn:
            with conn.transaction(), conn.cursor() as cur:
                observed_seq, claimed = sim_queue_repo.claim_due_phase_batch(
                    cur,
                    company_id=self._company_id,
                    worker_epoch=self._worker_epoch,
                    scheduled_time=barrier_time,
                    phase=PHASE_DECISION,
                    allowed_states=self._allowed_states,
                )
            if not claimed:
                return observed_seq, (), ()

            contexts: list[BarrierDecisionContext] = []
            window_end = barrier_time + timedelta(hours=24)
            # Build read-only observation & obligation snapshots in one short READ ONLY txn
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                for ev in claimed:
                    if not ev.actor_id:
                        raise ValueError(
                            f"phase=1 decision event {ev.dedup_token!r} requires non-empty actor_id"
                        )
                    domain_pack_id, actor_ident = load_session_bootstrap_cur(
                        cur, company_id=self._company_id, principal_id=ev.actor_id
                    )
                    visible_tools = self._registry.list_visible_tools(
                        domain_pack_id, actor_ident, shell_profile=self._shell_profile
                    )
                    active_res = list_active_reservations(
                        cur,
                        company_id=self._company_id,
                        resource_ids=(ev.actor_id,),
                        window_start=barrier_time,
                        window_end=window_end,
                    )
                    prompt_text, prompt_sha = render_barrier_activation_prompt(
                        ev,
                        reservations=active_res,
                        override_dir=self._prompt_override_dir,
                    )
                    contexts.append(
                        BarrierDecisionContext(
                            company_id=self._company_id,
                            barrier_time=barrier_time,
                            snapshot_seq=observed_seq,
                            event=ev,
                            actor_id=ev.actor_id,
                            observation=observe(
                                conn,
                                company_id=self._company_id,
                                principal_id=ev.actor_id,
                                snapshot_seq=observed_seq,
                                as_of=barrier_time,
                            ),
                            active_obligations=observe_actor_obligations(
                                conn,
                                company_id=self._company_id,
                                principal_id=ev.actor_id,
                                snapshot_seq=observed_seq,
                                as_of=barrier_time,
                            ),
                            active_reservations=active_res,
                            activation_prompt=prompt_text,
                            prompt_sha256=prompt_sha,
                            actor=actor_ident,
                            visible_tools=visible_tools,
                        )
                    )
            return observed_seq, claimed, tuple(contexts)

    async def _phase2_collect_proposals(
        self,
        barrier_time: datetime,
        claimed: tuple[SimEvent, ...],
        contexts: tuple[BarrierDecisionContext, ...],
    ) -> tuple[list[BarrierProposal], list[BarrierFailureDisclosure]]:
        """Phase 2 (ZERO DB connections held): collect all in-flight proposals concurrently."""
        if self._on_proposals_gathering is not None:
            hook_res = self._on_proposals_gathering(barrier_time, claimed)
            if inspect.isawaitable(hook_res):
                await hook_res

        sem = asyncio.Semaphore(self._max_concurrency)

        async def _run_one(ctx: BarrierDecisionContext) -> BarrierProposal:
            async with sem:
                coro = self._decider.propose(ctx)
                if self._proposal_timeout_seconds is not None:
                    return await asyncio.wait_for(coro, timeout=self._proposal_timeout_seconds)
                return await coro

        raw_results = await asyncio.gather(
            *(_run_one(ctx) for ctx in contexts), return_exceptions=True
        )
        proposals: list[BarrierProposal] = []
        disclosures: list[BarrierFailureDisclosure] = []
        for ctx, outcome in zip(contexts, raw_results, strict=True):
            if isinstance(outcome, BaseException):
                if isinstance(outcome, (KeyboardInterrupt, SystemExit)):
                    raise outcome
                err_type, msg, retryable = _classify_proposal_exception(outcome)
                disclosures.append(
                    BarrierFailureDisclosure(
                        reserved_seq=ctx.event.reserved_seq,
                        dedup_token=ctx.event.dedup_token,
                        actor_id=ctx.actor_id,
                        error_type=err_type,
                        message=msg,
                        retryable=retryable,
                        at_sim_time=barrier_time,
                    )
                )
            else:
                proposals.append(outcome)
        return proposals, disclosures

    def _revert_halted_barrier(self, claimed: Sequence[SimEvent]) -> None:
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            sim_queue_repo.revert_in_flight_batch_to_pending(
                cur,
                company_id=self._company_id,
                worker_epoch=self._worker_epoch,
                dedup_tokens=[ev.dedup_token for ev in claimed],
                allowed_states=self._allowed_states,
            )

    def _phase3_commit_in_reserved_seq_order(
        self,
        *,
        barrier_time: datetime,
        observed_seq: int,
        proposals: Sequence[BarrierProposal],
        disclosures: Sequence[BarrierFailureDisclosure],
    ) -> tuple[tuple[BarrierCommitRecord, ...], int]:
        """Phase 3 (short PG transactions): apply proposals strictly by ``reserved_seq ASC``."""
        ordered_proposals = sorted(proposals, key=lambda p: p.event.reserved_seq)
        records: list[BarrierCommitRecord] = []
        latest_commit_seq = observed_seq

        with self._conn_factory() as conn:
            # Mark disclosed failures as 'missed' (never faked as actor 'done' / 'wait')
            if disclosures:
                with conn.transaction(), conn.cursor() as cur:
                    for disc in disclosures:
                        sim_queue_repo.mark_sim_event_status(
                            cur,
                            company_id=self._company_id,
                            worker_epoch=self._worker_epoch,
                            dedup_token=disc.dedup_token,
                            new_status="missed",
                            allowed_states=self._allowed_states,
                        )

            for bp in ordered_proposals:
                ev = bp.event
                actor_id = ev.actor_id or ""
                last_ev_seq: int | None = None

                if not bp.proposals:
                    records.append(
                        BarrierCommitRecord(
                            reserved_seq=ev.reserved_seq,
                            dedup_token=ev.dedup_token,
                            actor_id=actor_id,
                            proposal_kind="wait",
                            tool_name=None,
                            status="no_actionable_work",
                            prompt_sha256=bp.prompt_sha256,
                        )
                    )
                for idx, prop in enumerate(bp.proposals):
                    if prop.proposal_kind == "tool_call" and prop.tool_name is not None:
                        cmd_id = prop.command_id or f"barrier:{ev.dedup_token}:p{idx}"
                        receipt = execute_tool(
                            conn,
                            ToolCallRequest(
                                company_id=self._company_id,
                                command_id=cmd_id,
                                worker_epoch=self._worker_epoch,
                                actor_id=actor_id,
                                observed_seq=observed_seq,
                                as_of=barrier_time,
                                tool_name=prop.tool_name,
                                arguments=prop.arguments,
                                origin_kind="actor",
                            ),
                            registry=self._registry,
                            shell_profile=self._shell_profile,
                            memory_revocation_mode=self._memory_revocation_mode,
                        )
                        if receipt.commit_seq is not None:
                            last_ev_seq = receipt.commit_seq
                            latest_commit_seq = max(latest_commit_seq, receipt.commit_seq)
                        raw_comp = receipt.result.get("scheduled_completion_time")
                        comp_dt = (
                            datetime.fromisoformat(raw_comp) if isinstance(raw_comp, str) else None
                        )
                        records.append(
                            BarrierCommitRecord(
                                reserved_seq=ev.reserved_seq,
                                dedup_token=ev.dedup_token,
                                actor_id=actor_id,
                                proposal_kind="tool_call",
                                tool_name=receipt.canonical_tool_name,
                                status=receipt.status,
                                commit_seq=receipt.commit_seq,
                                error_code=receipt.error_code,
                                scheduled_completion_time=comp_dt,
                                replayed=receipt.replayed,
                                prompt_sha256=bp.prompt_sha256,
                            )
                        )
                    elif prop.proposal_kind == "wait":
                        records.append(
                            BarrierCommitRecord(
                                reserved_seq=ev.reserved_seq,
                                dedup_token=ev.dedup_token,
                                actor_id=actor_id,
                                proposal_kind="wait",
                                tool_name=None,
                                status=prop.wait_reason or "no_actionable_work",
                                prompt_sha256=bp.prompt_sha256,
                            )
                        )
                    else:
                        records.append(
                            BarrierCommitRecord(
                                reserved_seq=ev.reserved_seq,
                                dedup_token=ev.dedup_token,
                                actor_id=actor_id,
                                proposal_kind="final_response",
                                tool_name=None,
                                status="acknowledged",
                                prompt_sha256=bp.prompt_sha256,
                            )
                        )

                with conn.transaction(), conn.cursor() as cur:
                    sim_queue_repo.mark_sim_event_status(
                        cur,
                        company_id=self._company_id,
                        worker_epoch=self._worker_epoch,
                        dedup_token=ev.dedup_token,
                        new_status="done",
                        completed_commit_seq=last_ev_seq,
                        allowed_states=self._allowed_states,
                    )

        return tuple(records), latest_commit_seq

    async def execute_at(self, barrier_time: datetime) -> BarrierOutcome | None:
        """Run one complete 3-phase Decision Barrier at ``barrier_time``."""
        observed_seq, claimed, contexts = self._phase1_claim_and_build_contexts(barrier_time)
        if not claimed:
            return None

        # DB connection is completely CLOSED here before any decider / LLM call begins!
        proposals, disclosures = await self._phase2_collect_proposals(
            barrier_time, claimed, contexts
        )

        if disclosures and self._timeout_policy == "halt":
            self._revert_halted_barrier(claimed)
            raise BarrierTimeoutHaltError(
                company_id=self._company_id,
                barrier_time=barrier_time,
                failures=tuple(disclosures),
            )

        self.total_decisions_attempted += len(claimed)
        self.total_disclosures += len(disclosures)

        committed_records, latest_seq = self._phase3_commit_in_reserved_seq_order(
            barrier_time=barrier_time,
            observed_seq=observed_seq,
            proposals=proposals,
            disclosures=disclosures,
        )

        if (
            self._timeout_policy == "skip_with_disclosure"
            and disclosures
            and self.total_decisions_attempted >= self._min_samples
            and self.missing_rate > self._max_missing_rate
        ):
            raise MissingRateCircuitBreakerError(
                company_id=self._company_id,
                barrier_time=barrier_time,
                missing_count=self.total_disclosures,
                attempted_count=self.total_decisions_attempted,
                max_missing_rate=self._max_missing_rate,
            )

        return BarrierOutcome(
            company_id=self._company_id,
            barrier_time=barrier_time,
            observed_seq=observed_seq,
            committed_records=committed_records,
            disclosures=tuple(disclosures),
            resulting_commit_seq=latest_seq,
            claimed_event_count=len(claimed),
        )


__all__ = [
    "BarrierDecider",
    "ConnFactory",
    "DecisionBarrier",
    "LLMBarrierDecider",
    "StubBarrierDecider",
    "format_reservation_guidance",
    "parse_structured_wait_marker",
    "render_barrier_activation_prompt",
]
