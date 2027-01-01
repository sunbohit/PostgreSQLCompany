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
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.llm import LLMError, LLMRateLimitError
from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    BarrierCommitRecord,
    BarrierDecisionContext,
    BarrierFailureDisclosure,
    BarrierOutcome,
    BarrierProposal,
    BarrierRateLimitPolicy,
    BarrierTimeoutHaltError,
    BarrierTimeoutPolicy,
    MissingRateCircuitBreakerError,
    SimEvent,
)
from pgcompany.contracts.tools import ToolCallRequest, ToolExecutionReceipt, ToolShellProfile
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.reservations import list_active_reservations
from pgcompany.kernel.tool_compile import execute_tool, load_session_bootstrap_cur
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.retrieval.session_tools import (
    SESSION_RETRIEVAL_CANONICAL_TOOLS,
    execute_session_retrieval_tool,
    list_session_retrieval_tools,
)
from pgcompany.simulation._barrier_deciders import (
    BarrierDecider,
    LLMBarrierDecider,
    StubBarrierDecider,
    format_reservation_guidance,
    parse_structured_wait_marker,
    render_barrier_activation_prompt,
)
from pgcompany.simulation._work_burst import (
    BarrierPostActionBundle,
    PostBarrierEvolutionController,
)
from pgcompany.simulation.observe import observe, observe_actor_obligations
from pgcompany.store import bootstrap_repo, sim_queue_repo

ConnFactory = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]


def _classify_proposal_exception(
    exc: BaseException,
) -> tuple[str, str, bool, bool, float | None]:
    if isinstance(exc, LLMRateLimitError):
        return type(exc).__name__, str(exc), True, True, exc.retry_after_seconds
    if isinstance(exc, LLMError):
        return type(exc).__name__, str(exc), exc.retryable, False, exc.retry_after_seconds
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "BarrierProposalTimeoutError", str(exc) or "Proposal timed out", True, False, None
    return type(exc).__name__, str(exc), False, False, None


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
        rate_limit_policy: BarrierRateLimitPolicy = "retry_then_halt",
        proposal_timeout_seconds: float | None = None,
        min_proposal_timeout_seconds: float | None = None,
        max_concurrency: int = 16,
        max_missing_rate: float = 0.25,
        min_samples_for_missing_breaker: int = 4,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
        shell_profile: ToolShellProfile | None = None,
        prompt_override_dir: str | Path | None = None,
        enable_barrier_retrieval_tools: bool = True,
        retriever: PgHybridRetriever | None = None,
        post_barrier_controller: PostBarrierEvolutionController | None = None,
        allowed_lifecycle_states: Sequence[str] = sim_queue_repo.DEFAULT_SCHEDULER_WRITABLE_STATES,
        _on_proposals_gathering: Callable[[datetime, tuple[SimEvent, ...]], Awaitable[None] | None]
        | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("DecisionBarrier.max_concurrency must be >= 1")
        if rate_limit_policy != "retry_then_halt":
            raise ValueError(
                f"Unsupported rate_limit_policy={rate_limit_policy!r}; expected 'retry_then_halt'"
            )
        if proposal_timeout_seconds is not None and proposal_timeout_seconds <= 0.0:
            raise ValueError("DecisionBarrier.proposal_timeout_seconds must be > 0")
        if (
            proposal_timeout_seconds is not None
            and min_proposal_timeout_seconds is not None
            and proposal_timeout_seconds < min_proposal_timeout_seconds
        ):
            raise ValueError(
                f"proposal_timeout_seconds ({proposal_timeout_seconds:.1f}s) is smaller than "
                f"LLM provider total_request_timeout_seconds ({min_proposal_timeout_seconds:.1f}s) "
                "and would prematurely kill in-flight 429 cooldown waits"
            )
        if not (0.0 <= max_missing_rate <= 1.0):
            raise ValueError("DecisionBarrier.max_missing_rate must be in [0.0, 1.0]")
        self._conn_factory = conn_factory
        self._company_id = company_id
        self._worker_epoch = worker_epoch
        self._registry = registry
        self._decider = decider
        self._timeout_policy = timeout_policy
        self._rate_limit_policy: BarrierRateLimitPolicy = rate_limit_policy
        self._proposal_timeout_seconds = proposal_timeout_seconds
        self._max_concurrency = max_concurrency
        self._max_missing_rate = max_missing_rate
        self._min_samples = max(1, min_samples_for_missing_breaker)
        self._memory_revocation_mode = memory_revocation_mode
        self._shell_profile = shell_profile or ToolShellProfile()
        self._prompt_override_dir = prompt_override_dir
        self._enable_barrier_retrieval_tools = enable_barrier_retrieval_tools
        self._retriever: PgHybridRetriever | None = retriever
        self._post_barrier_controller = post_barrier_controller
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

    def _get_retriever(self) -> PgHybridRetriever:
        if self._retriever is None:
            self._retriever = PgHybridRetriever(allow_cache_write=False)
        return self._retriever

    def _make_read_tool_runner(
        self,
        *,
        actor_id: str,
        observed_seq: int,
        barrier_time: datetime,
        read_only_names: frozenset[str],
    ) -> Callable[[str, dict[str, Any]], ToolExecutionReceipt]:
        """Short-lived READ ONLY tool runner pinned strictly to ``(observed_seq, barrier_time)``."""

        def _run_read(tool_name: str, arguments: dict[str, Any]) -> ToolExecutionReceipt:
            if tool_name not in read_only_names:
                raise ValueError(
                    f"Tool {tool_name!r} is not read-only and cannot execute in Phase 2"
                )
            req = ToolCallRequest(
                company_id=self._company_id,
                command_id=f"barrier_read:{uuid.uuid4().hex}",
                worker_epoch=self._worker_epoch,
                actor_id=actor_id,
                observed_seq=observed_seq,
                as_of=barrier_time,
                tool_name=tool_name,
                arguments=arguments,
                origin_kind="actor",
            )
            with self._conn_factory() as rconn:
                if self._enable_barrier_retrieval_tools:
                    ret_rcpt = execute_session_retrieval_tool(
                        rconn,
                        req,
                        retriever=self._get_retriever(),
                        shell_profile=self._shell_profile,
                    )
                    if ret_rcpt is not None:
                        return ret_rcpt
                return execute_tool(
                    rconn,
                    req,
                    registry=self._registry,
                    shell_profile=self._shell_profile,
                    memory_revocation_mode=self._memory_revocation_mode,
                    record_audit_on_reject=False,
                )

        return _run_read

    def _phase1_claim_and_build_contexts(
        self, barrier_time: datetime
    ) -> tuple[int, tuple[SimEvent, ...], tuple[BarrierDecisionContext, ...]]:
        """Phase 1 (SINGLE atomic PG transaction): claim ``phase=1`` rows & build read views.

        Running both claim and read-view construction inside ONE transaction guarantees that
        any error (e.g. unknown/inactive actor) rolls back the ``in_flight`` transition
        atomically with zero orphaned ``in_flight`` rows.
        """
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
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
            for ev in claimed:
                if not ev.actor_id:
                    raise ValueError(
                        f"phase=1 decision event {ev.dedup_token!r} requires non-empty actor_id"
                    )
                domain_pack_id, actor_ident = load_session_bootstrap_cur(
                    cur, company_id=self._company_id, principal_id=ev.actor_id
                )
                pack = self._registry.get(domain_pack_id)
                visible_tools = self._registry.list_visible_tools(
                    domain_pack_id, actor_ident, shell_profile=self._shell_profile
                )
                read_canonical = {
                    t.canonical_name for t in pack.canonical_tools() if t.kind == "read"
                }
                if self._enable_barrier_retrieval_tools:
                    visible_tools = (
                        *visible_tools,
                        *list_session_retrieval_tools(self._shell_profile),
                    )
                    read_canonical |= {t.canonical_name for t in SESSION_RETRIEVAL_CANONICAL_TOOLS}
                read_only_names = frozenset(
                    t.exposed_name for t in visible_tools if t.canonical_name in read_canonical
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
                        read_only_tool_names=read_only_names,
                        read_tool_runner=self._make_read_tool_runner(
                            actor_id=ev.actor_id,
                            observed_seq=observed_seq,
                            barrier_time=barrier_time,
                            read_only_names=read_only_names,
                        ),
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
                err_type, msg, retryable, is_rate_limit, retry_after = _classify_proposal_exception(
                    outcome
                )
                disclosures.append(
                    BarrierFailureDisclosure(
                        reserved_seq=ctx.event.reserved_seq,
                        dedup_token=ctx.event.dedup_token,
                        actor_id=ctx.actor_id,
                        error_type=err_type,
                        message=msg,
                        retryable=retryable,
                        at_sim_time=barrier_time,
                        is_rate_limit=is_rate_limit,
                        retry_after_seconds=retry_after,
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
        bundles: list[BarrierPostActionBundle] = []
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
                # Different concurrent actors MUST share the barrier's initial observed_seq so
                # conflicting edits trigger VERSION_CONFLICT; within ONE actor's sequential
                # tool chain, advance actor_observed_seq across that actor's own prior commits.
                actor_observed_seq = observed_seq
                ev_records: list[BarrierCommitRecord] = []
                ev_receipts: list[ToolExecutionReceipt] = []

                if not bp.proposals:
                    rec_wait = BarrierCommitRecord(
                        reserved_seq=ev.reserved_seq,
                        dedup_token=ev.dedup_token,
                        actor_id=actor_id,
                        proposal_kind="wait",
                        tool_name=None,
                        status="no_actionable_work",
                        prompt_sha256=bp.prompt_sha256,
                    )
                    records.append(rec_wait)
                    ev_records.append(rec_wait)
                for idx, prop in enumerate(bp.proposals):
                    if prop.proposal_kind == "tool_call" and prop.tool_name is not None:
                        cmd_id = prop.command_id or f"barrier:{ev.dedup_token}:p{idx}"
                        tc_req = ToolCallRequest(
                            company_id=self._company_id,
                            command_id=cmd_id,
                            worker_epoch=self._worker_epoch,
                            actor_id=actor_id,
                            observed_seq=actor_observed_seq,
                            as_of=barrier_time,
                            tool_name=prop.tool_name,
                            arguments=prop.arguments,
                            origin_kind="actor",
                        )
                        ret_rcpt = (
                            execute_session_retrieval_tool(
                                conn,
                                tc_req,
                                retriever=self._get_retriever(),
                                shell_profile=self._shell_profile,
                            )
                            if self._enable_barrier_retrieval_tools
                            else None
                        )
                        receipt = (
                            ret_rcpt
                            if ret_rcpt is not None
                            else execute_tool(
                                conn,
                                tc_req,
                                registry=self._registry,
                                shell_profile=self._shell_profile,
                                memory_revocation_mode=self._memory_revocation_mode,
                            )
                        )
                        ev_receipts.append(receipt)
                        if receipt.commit_seq is not None:
                            last_ev_seq = receipt.commit_seq
                            actor_observed_seq = max(actor_observed_seq, receipt.commit_seq)
                            latest_commit_seq = max(latest_commit_seq, receipt.commit_seq)
                        raw_comp = receipt.result.get("scheduled_completion_time")
                        comp_dt = (
                            datetime.fromisoformat(raw_comp) if isinstance(raw_comp, str) else None
                        )
                        rec_tool = BarrierCommitRecord(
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
                        records.append(rec_tool)
                        ev_records.append(rec_tool)
                    elif prop.proposal_kind == "wait":
                        rec_w = BarrierCommitRecord(
                            reserved_seq=ev.reserved_seq,
                            dedup_token=ev.dedup_token,
                            actor_id=actor_id,
                            proposal_kind="wait",
                            tool_name=None,
                            status=prop.wait_reason or "no_actionable_work",
                            prompt_sha256=bp.prompt_sha256,
                        )
                        records.append(rec_w)
                        ev_records.append(rec_w)
                    else:
                        rec_f = BarrierCommitRecord(
                            reserved_seq=ev.reserved_seq,
                            dedup_token=ev.dedup_token,
                            actor_id=actor_id,
                            proposal_kind="final_response",
                            tool_name=None,
                            status="acknowledged",
                            prompt_sha256=bp.prompt_sha256,
                        )
                        records.append(rec_f)
                        ev_records.append(rec_f)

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
                    if ev.event_kind == "routine_check" and any(
                        r.status in ("committed", "scheduled") for r in ev_records
                    ):
                        rt_ob_id = str(ev.payload.get("obligation_id") or "")
                        if rt_ob_id:
                            bootstrap_repo.increment_routine_cycles_completed(
                                cur,
                                company_id=self._company_id,
                                obligation_id=rt_ob_id,
                                completed_at=barrier_time,
                                commit_seq=last_ev_seq,
                            )

                on_committed = getattr(self._decider, "on_barrier_committed", None)
                if callable(on_committed):
                    on_committed(event=ev, records=tuple(ev_records), receipts=tuple(ev_receipts))
                bundles.append(
                    BarrierPostActionBundle(
                        event=ev,
                        proposal=bp,
                        records=tuple(ev_records),
                        receipts=tuple(ev_receipts),
                    )
                )

        if self._post_barrier_controller is not None and bundles:
            self._post_barrier_controller.on_barrier_completed(
                barrier_time=barrier_time,
                observed_seq=observed_seq,
                latest_commit_seq=latest_commit_seq,
                bundles=tuple(bundles),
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

        # TC-27: HTTP 429 rate limits and non-retryable fatal errors (LLMAuthError,
        # LLMBudgetExceededError, etc.) ALWAYS revert & halt (NEVER written as business
        # status='missed' even when timeout_policy='skip_with_disclosure'!).
        must_halt = any(d.is_rate_limit or (not d.retryable) for d in disclosures)
        if disclosures and (must_halt or self._timeout_policy == "halt"):
            self._revert_halted_barrier(claimed)
            on_reverted = getattr(self._decider, "on_barrier_reverted", None)
            if callable(on_reverted):
                on_reverted(claimed)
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
