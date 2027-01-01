"""Pure Discrete-Event Virtual Time Scheduler backed by PG ``sim_event_queue`` (TC-14).

Core invariants (Chapter 05 / Plan 03 §A):
1. Pure virtual time: advances ``companies.sim_clock`` strictly along ``sim_event_queue``
   timestamps with ``0 ms`` empty-window jumps (NEVER calls ``time.sleep`` or ``asyncio.sleep``
   to simulate work duration!).
2. Total causal ordering: ``(scheduled_time ASC, phase ASC, reserved_seq ASC)`` where:
   - ``phase = 0`` (``PHASE_DELIVERY``): due state commits, long-action completions, deliveries;
   - ``phase = 1`` (``PHASE_DECISION``): concurrent actor Decision Barrier;
   - ``phase = 2`` (``PHASE_EXTERNAL``): external arrivals & periodic routine triggers.
3. Crash-restart idempotency: ``recover_in_flight()`` requeues only crashed ``in_flight``
   events; completed ``done`` events NEVER replay, and active ``resource_reservations`` remain
   intact across restarts.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pgcompany.contracts.observation import MemoryRevocationMode
from pgcompany.contracts.shocks import (
    BusinessShockSchedule,
    ExternalCallbackConfig,
    MemoryDistillationConfig,
    WorkBurstConfig,
)
from pgcompany.contracts.simulation import (
    PHASE_DECISION,
    PHASE_DELIVERY,
    PHASE_EXTERNAL,
    BarrierOrderingError,
    BarrierOutcome,
    BarrierRateLimitPolicy,
    BarrierTimeoutHaltError,
    BarrierTimeoutPolicy,
    SchedulerRunResult,
    SchedulerStopReason,
    SimEvent,
    SimEventStatus,
    SimulationSchedulerError,
    StepTimestampResult,
)
from pgcompany.contracts.tools import ToolShellProfile
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.simulation._network_backoff import (
    network_backoff_sleep,
    network_jitter_uniform,
)
from pgcompany.simulation._work_burst import PostBarrierEvolutionController
from pgcompany.simulation.barrier import BarrierDecider, ConnFactory, DecisionBarrier
from pgcompany.simulation.shocks import (
    build_business_shock_phase0_handlers,
    schedule_business_shocks,
)
from pgcompany.store import sim_queue_repo

PhaseEventHandler = Callable[
    [ConnFactory, SimEvent, int],
    int | None | Awaitable[int | None],
]
BarrierSleepFn = Callable[[float], Awaitable[None]]

_MAX_SAME_TIMESTAMP_PASSES: int = 32


class DiscreteEventScheduler:
    """Single-company discrete-event virtual clock & causal barrier driver."""

    def __init__(
        self,
        *,
        conn_factory: ConnFactory,
        company_id: UUID,
        worker_epoch: int,
        registry: DomainPackRegistry,
        decider: BarrierDecider,
        phase0_handlers: Mapping[str, PhaseEventHandler] | None = None,
        phase2_handlers: Mapping[str, PhaseEventHandler] | None = None,
        barrier_timeout_policy: BarrierTimeoutPolicy = "halt",
        rate_limit_policy: BarrierRateLimitPolicy = "retry_then_halt",
        proposal_timeout_seconds: float | None = None,
        min_proposal_timeout_seconds: float | None = None,
        max_concurrency: int = 16,
        max_missing_rate: float = 0.25,
        min_samples_for_missing_breaker: int = 4,
        max_barrier_retries: int = 0,
        barrier_retry_base_delay_seconds: float = 1.0,
        barrier_retry_max_delay_seconds: float = 30.0,
        barrier_sleeper: BarrierSleepFn = network_backoff_sleep,
        memory_revocation_mode: MemoryRevocationMode = "strict_revoke",
        shell_profile: ToolShellProfile | None = None,
        prompt_override_dir: str | Path | None = None,
        enable_barrier_retrieval_tools: bool = True,
        work_burst_config: WorkBurstConfig | None = None,
        external_callback_config: ExternalCallbackConfig | None = None,
        memory_distillation_config: MemoryDistillationConfig | None = None,
        shock_schedule: BusinessShockSchedule | None = None,
        root_seed: str = "pgcompany",
        allowed_lifecycle_states: Sequence[str] = sim_queue_repo.DEFAULT_SCHEDULER_WRITABLE_STATES,
        _on_proposals_gathering: Callable[[datetime, tuple[SimEvent, ...]], Awaitable[None] | None]
        | None = None,
    ) -> None:
        if type(max_barrier_retries) is not int or max_barrier_retries < 0:
            raise ValueError(
                f"max_barrier_retries must be an integer >= 0, got {max_barrier_retries!r}"
            )
        if barrier_retry_base_delay_seconds < 0.0:
            raise ValueError("barrier_retry_base_delay_seconds must be >= 0.0")
        if barrier_retry_max_delay_seconds < barrier_retry_base_delay_seconds:
            raise ValueError(
                "barrier_retry_max_delay_seconds must be >= barrier_retry_base_delay_seconds"
            )
        self._conn_factory = conn_factory
        self._company_id = company_id
        self._worker_epoch = worker_epoch
        merged_phase0: dict[str, PhaseEventHandler] = {}
        if shock_schedule is not None and shock_schedule.total_count > 0:
            merged_phase0.update(
                build_business_shock_phase0_handlers(
                    memory_revocation_mode=memory_revocation_mode,
                    allowed_lifecycle_states=allowed_lifecycle_states,
                )
            )
        if phase0_handlers:
            merged_phase0.update(phase0_handlers)
        self._phase0_handlers: dict[str, PhaseEventHandler] = merged_phase0
        self._phase2_handlers: dict[str, PhaseEventHandler] = dict(phase2_handlers or {})
        self._allowed_states = tuple(allowed_lifecycle_states)
        self._max_barrier_retries = max_barrier_retries
        self._barrier_retry_base_delay = float(barrier_retry_base_delay_seconds)
        self._barrier_retry_max_delay = float(barrier_retry_max_delay_seconds)
        self._barrier_sleeper = barrier_sleeper
        self._barrier_retries: int = 0
        self._post_barrier_controller: PostBarrierEvolutionController | None = (
            PostBarrierEvolutionController(
                conn_factory=conn_factory,
                company_id=company_id,
                worker_epoch=worker_epoch,
                root_seed=root_seed,
                work_burst_config=work_burst_config,
                external_callback_config=external_callback_config,
                memory_distillation_config=memory_distillation_config,
                memory_revocation_mode=memory_revocation_mode,
                allowed_lifecycle_states=self._allowed_states,
            )
            if (
                work_burst_config is not None
                or external_callback_config is not None
                or memory_distillation_config is not None
            )
            else None
        )
        if shock_schedule is not None and shock_schedule.total_count > 0:
            with self._conn_factory() as sconn:
                schedule_business_shocks(
                    sconn,
                    company_id=self._company_id,
                    worker_epoch=self._worker_epoch,
                    schedule=shock_schedule,
                    allowed_lifecycle_states=self._allowed_states,
                )
        self._barrier = DecisionBarrier(
            conn_factory=conn_factory,
            company_id=company_id,
            worker_epoch=worker_epoch,
            registry=registry,
            decider=decider,
            timeout_policy=barrier_timeout_policy,
            rate_limit_policy=rate_limit_policy,
            proposal_timeout_seconds=proposal_timeout_seconds,
            min_proposal_timeout_seconds=min_proposal_timeout_seconds,
            max_concurrency=max_concurrency,
            max_missing_rate=max_missing_rate,
            min_samples_for_missing_breaker=min_samples_for_missing_breaker,
            memory_revocation_mode=memory_revocation_mode,
            shell_profile=shell_profile,
            prompt_override_dir=prompt_override_dir,
            enable_barrier_retrieval_tools=enable_barrier_retrieval_tools,
            post_barrier_controller=self._post_barrier_controller,
            allowed_lifecycle_states=self._allowed_states,
            _on_proposals_gathering=_on_proposals_gathering,
        )

    @property
    def barrier_retries(self) -> int:
        return self._barrier_retries

    async def _execute_barrier_with_retries(self, barrier_time: datetime) -> BarrierOutcome | None:
        """Run one Decision Barrier with bounded backoff retries on all-retryable halts (TC-27)."""
        for attempt in range(self._max_barrier_retries + 1):
            try:
                return await self._barrier.execute_at(barrier_time)
            except BarrierTimeoutHaltError as exc:
                all_retryable = bool(exc.failures) and all(f.retryable for f in exc.failures)
                if not all_retryable or attempt >= self._max_barrier_retries:
                    raise
                max_ra = max((f.retry_after_seconds or 0.0) for f in exc.failures)
                exp_wait = min(
                    self._barrier_retry_max_delay,
                    self._barrier_retry_base_delay * (2**attempt),
                )
                base_wait = max(max_ra, exp_wait)
                jitter = network_jitter_uniform(0.0, min(0.5, base_wait * 0.25 + 0.05))
                wait_s = min(self._barrier_retry_max_delay, base_wait + jitter)
                self._barrier_retries += 1
                if wait_s > 0.0:
                    await self._barrier_sleeper(wait_s)
        return None  # pragma: no cover - loop always returns or raises

    @property
    def company_id(self) -> UUID:
        return self._company_id

    @property
    def worker_epoch(self) -> int:
        return self._worker_epoch

    @property
    def barrier(self) -> DecisionBarrier:
        return self._barrier

    def enqueue_event(
        self,
        *,
        scheduled_time: datetime,
        phase: int,
        event_kind: str,
        dedup_token: str,
        payload: Mapping[str, Any] | None = None,
        actor_id: str | None = None,
        reserved_seq: int | None = None,
    ) -> SimEvent:
        """Persistently enqueue one event into ``sim_event_queue`` (idempotent on dedup_token)."""
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            return sim_queue_repo.enqueue_sim_event(
                cur,
                company_id=self._company_id,
                worker_epoch=self._worker_epoch,
                scheduled_time=scheduled_time,
                phase=phase,
                event_kind=event_kind,
                dedup_token=dedup_token,
                payload=payload,
                actor_id=actor_id,
                reserved_seq=reserved_seq,
                allowed_states=self._allowed_states,
            )

    def recover_in_flight(self) -> int:
        """Requeue crashed ``in_flight`` events to ``pending`` without replaying ``done`` rows."""
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            return sim_queue_repo.recover_in_flight_events(
                cur,
                company_id=self._company_id,
                worker_epoch=self._worker_epoch,
                allowed_states=self._allowed_states,
            )

    def current_clock_and_horizon(self) -> tuple[datetime, datetime]:
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            _seq, sim_clock, horizon_end = sim_queue_repo.fetch_company_clock_and_horizon(
                cur, company_id=self._company_id
            )
            return sim_clock, horizon_end

    def peek_next_time(self, *, up_to: datetime | None = None) -> datetime | None:
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            return sim_queue_repo.peek_next_due_timestamp(
                cur, company_id=self._company_id, up_to=up_to
            )

    def list_events(
        self, *, statuses: Sequence[SimEventStatus] | None = None
    ) -> tuple[SimEvent, ...]:
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            return sim_queue_repo.list_sim_events(
                cur,
                company_id=self._company_id,
                statuses=statuses,
            )

    async def _run_non_barrier_phase(
        self,
        *,
        scheduled_time: datetime,
        phase: int,
        handlers: Mapping[str, PhaseEventHandler],
    ) -> tuple[SimEvent, ...]:
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            _seq, claimed = sim_queue_repo.claim_due_phase_batch(
                cur,
                company_id=self._company_id,
                worker_epoch=self._worker_epoch,
                scheduled_time=scheduled_time,
                phase=phase,
                allowed_states=self._allowed_states,
            )
        if not claimed:
            return ()

        processed: list[SimEvent] = []
        for ev in claimed:
            handler = handlers.get(ev.event_kind) or handlers.get("*")
            completed_seq: int | None = None
            if handler is not None:
                res = handler(self._conn_factory, ev, self._worker_epoch)
                completed_seq = await res if inspect.isawaitable(res) else res
            with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
                sim_queue_repo.mark_sim_event_status(
                    cur,
                    company_id=self._company_id,
                    worker_epoch=self._worker_epoch,
                    dedup_token=ev.dedup_token,
                    new_status="done",
                    completed_commit_seq=completed_seq,
                    allowed_states=self._allowed_states,
                )
            processed.append(ev)
        return tuple(processed)

    async def step_next_timestamp(
        self, *, up_to: datetime | None = None
    ) -> StepTimestampResult | None:
        """Jump ``0 ms`` to the earliest unresolved timestamp and drain phases ``0 -> 1 -> 2``."""
        cur_clock, horizon_end = self.current_clock_and_horizon()
        effective_bound = horizon_end if up_to is None else min(up_to, horizon_end)
        next_time = self.peek_next_time(up_to=effective_bound)
        if next_time is None:
            return None

        # Advance virtual clock ONLY if zero earlier unresolved events exist (DB hard guard)
        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            prev_clock, new_clock = sim_queue_repo.advance_sim_clock_if_clear(
                cur,
                company_id=self._company_id,
                worker_epoch=self._worker_epoch,
                target_time=next_time,
                allowed_states=self._allowed_states,
            )

        delivered_all: list[SimEvent] = []
        decisions_all: list[BarrierOutcome] = []
        external_all: list[SimEvent] = []

        # Dynamically drain the earliest unresolved MIN(phase) at next_time so a phase=1
        # action enqueuing a same-timestamp phase=0 delivery always drains phase=0 BEFORE phase=2.
        for _pass in range(_MAX_SAME_TIMESTAMP_PASSES):
            with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")
                earliest = sim_queue_repo.peek_earliest_unresolved_phase_at(
                    cur, company_id=self._company_id, scheduled_time=next_time
                )
            if earliest is None:
                break

            earliest_phase, earliest_status, earliest_seq = earliest
            if earliest_status == "in_flight":
                raise BarrierOrderingError(
                    f"Unrecovered 'in_flight' event exists at ({next_time.isoformat()}, "
                    f"phase={earliest_phase}, seq={earliest_seq}); call recover_in_flight() "
                    "before stepping"
                )

            if earliest_phase == PHASE_DELIVERY:
                p0 = await self._run_non_barrier_phase(
                    scheduled_time=next_time,
                    phase=PHASE_DELIVERY,
                    handlers=self._phase0_handlers,
                )
                delivered_all.extend(p0)
            elif earliest_phase == PHASE_DECISION:
                p1 = await self._execute_barrier_with_retries(next_time)
                if p1 is not None:
                    decisions_all.append(p1)
            elif earliest_phase == PHASE_EXTERNAL:
                p2 = await self._run_non_barrier_phase(
                    scheduled_time=next_time,
                    phase=PHASE_EXTERNAL,
                    handlers=self._phase2_handlers,
                )
                external_all.extend(p2)
            else:  # pragma: no cover - guarded by VALID_PHASES
                raise SimulationSchedulerError(f"Unsupported phase={earliest_phase!r}")
        else:
            raise SimulationSchedulerError(
                f"Exceeded {_MAX_SAME_TIMESTAMP_PASSES} passes at {next_time.isoformat()} "
                "(possible zero-duration infinite event loop)"
            )

        with self._conn_factory() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            remaining = sim_queue_repo.count_pending_events(
                cur, company_id=self._company_id, up_to=effective_bound
            )

        return StepTimestampResult(
            company_id=self._company_id,
            prev_sim_clock=prev_clock,
            new_sim_clock=new_clock,
            delivered_events=tuple(delivered_all),
            decision_outcomes=tuple(decisions_all),
            external_events=tuple(external_all),
            remaining_pending=remaining,
        )

    async def run_until(
        self,
        *,
        until: datetime | None = None,
        max_timestamps: int = 10_000,
        recover_on_start: bool = True,
    ) -> SchedulerRunResult:
        """Advance virtual time until queue exhaustion, ``until`` / ``horizon_end``, or step cap."""
        if max_timestamps < 1:
            raise ValueError("max_timestamps must be >= 1")
        if recover_on_start:
            self.recover_in_flight()

        start_clock, horizon_end = self.current_clock_and_horizon()
        effective_bound = horizon_end if until is None else min(until, horizon_end)
        steps: list[StepTimestampResult] = []
        total_events = 0
        stop_reason: SchedulerStopReason = "queue_empty"

        for _ in range(max_timestamps):
            step = await self.step_next_timestamp(up_to=effective_bound)
            if step is None:
                # Distinguish empty queue vs pending events strictly beyond until / horizon_end
                any_future = self.peek_next_time(up_to=None)
                if any_future is None:
                    stop_reason = "queue_empty"
                elif until is not None and until < horizon_end:
                    stop_reason = "until_reached"
                else:
                    stop_reason = "horizon_reached"
                break
            steps.append(step)
            total_events += (
                len(step.delivered_events)
                + sum(o.claimed_event_count for o in step.decision_outcomes)
                + len(step.external_events)
            )
        else:
            stop_reason = "max_timestamps_reached"

        end_clock, _ = self.current_clock_and_horizon()
        pbc = self._post_barrier_controller
        return SchedulerRunResult(
            company_id=self._company_id,
            start_clock=start_clock,
            end_clock=end_clock,
            timestamps_processed=len(steps),
            total_events_processed=total_events,
            total_decisions_attempted=self._barrier.total_decisions_attempted,
            total_disclosures=self._barrier.total_disclosures,
            missing_rate=self._barrier.missing_rate,
            stop_reason=stop_reason,
            steps=tuple(steps),
            barrier_retries=self._barrier_retries,
            work_bursts_enqueued=pbc.work_bursts_enqueued if pbc is not None else 0,
            window_exhausted_stops=len(pbc.window_exhausted_records) if pbc is not None else 0,
            external_callbacks_enqueued=(pbc.external_callbacks_enqueued if pbc is not None else 0),
            memories_distilled=pbc.memories_distilled if pbc is not None else 0,
        )


__all__ = [
    "DiscreteEventScheduler",
    "PhaseEventHandler",
]
