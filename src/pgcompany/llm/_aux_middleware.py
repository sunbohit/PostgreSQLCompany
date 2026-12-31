"""Sync completion & async/sync auxiliary retry runners extracted from ``middleware.py`` (TC-27).

Keeps ``llm/middleware.py`` cleanly under the ``R8`` 800-line ceiling while preserving exact
shared AIMD, 429 cooldown wait, jittered retry, budget, and telemetry parity across all four
entrypoints (``execute_profile``, ``execute_profile_sync``, ``run_auxiliary_async``,
``run_auxiliary_sync``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING
from uuid import UUID

from pgcompany.contracts.llm import (
    LLMError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)
from pgcompany.llm._telemetry import (
    CompanyBudgetLedger,
    emit_success_telemetry,
)

if TYPE_CHECKING:
    from pgcompany.llm.middleware import RetryCooldownMiddleware


def execute_profile_sync_impl(
    mw: RetryCooldownMiddleware,
    profile_id: str,
    request: LLMRequest,
    *,
    deadline: float | None = None,
    prefer_fallback_on_429: bool = False,
    wait_for_cooldown: bool | None = None,
    max_cooldown_wait_s: float | None = None,
) -> LLMResponse:
    """Synchronous completion runner sharing 429 cooldown wait, AIMD state & retries."""
    if mw._sync_inner is None:
        raise NotImplementedError(
            "RetryCooldownMiddleware.execute_profile_sync requires a configured SyncProfileExecutor"
        )
    prof, prov = mw._provider_for(profile_id)
    deployment = prof.effective_deployment
    eff_deadline = (
        deadline if deadline is not None else mw._clock() + prov.total_request_timeout_seconds
    )
    eff_wait = (not prefer_fallback_on_429) if wait_for_cooldown is None else wait_for_cooldown
    eff_max_cd = mw._resolve_max_cooldown_wait(
        prov,
        request_override=request.max_cooldown_wait_s,
        call_override=max_cooldown_wait_s,
    )
    max_rl_retries = max(prov.max_retries, 4) if prov.max_retries > 0 else 0
    other_attempt = 0
    rl_attempt = 0
    waited_cd_s = 0.0

    while True:
        try:
            waited_cd_s = mw.aimd.wait_for_cooldown_sync(
                provider_id=prof.provider,
                profile_id=profile_id,
                deployment=deployment,
                deadline=eff_deadline,
                wait_for_cooldown=eff_wait,
                max_cooldown_wait_s=eff_max_cd,
                already_waited_s=waited_cd_s,
                cooldowns=mw.cooldowns,
                clock=mw._clock,
                sync_sleeper=mw._sync_sleeper,
            )
        except LLMError as gate_err:
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=request.company_id,
                caller_family=request.caller_family,
                error=gate_err,
            )
            raise

        if mw._clock() >= eff_deadline:
            t_err = LLMTimeoutError(
                f"[{prof.provider}/{profile_id}] Total request timeout exhausted",
                provider_id=prof.provider,
                profile_id=profile_id,
            )
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=request.company_id,
                caller_family=request.caller_family,
                error=t_err,
            )
            raise t_err

        try:
            resp = mw._sync_inner.execute_profile_sync(profile_id, request)
        except LLMRateLimitError as exc:
            mw.aimd.record_sync_outcome(
                prof.provider, deployment, succeeded=False, rate_limited=True
            )
            should_retry = mw._record_429_and_check_retry(
                exc,
                rl_attempt=rl_attempt,
                max_rl_retries=max_rl_retries,
                deadline=eff_deadline,
                max_cd_wait_s=eff_max_cd,
                waited_s=waited_cd_s,
                prof=prof,
                wait_for_cooldown=eff_wait,
                prefer_fallback_on_429=prefer_fallback_on_429,
            )
            if not should_retry:
                raise
            rl_attempt += 1
        except LLMError as exc:
            wait_s = mw._compute_non_429_retry_wait(
                exc,
                attempt=other_attempt,
                max_retries=prov.max_retries,
                deadline=eff_deadline,
            )
            if wait_s is None:
                raise
            other_attempt += 1
            mw._sync_sleeper(wait_s)
        else:
            mw.aimd.record_sync_outcome(
                prof.provider, deployment, succeeded=True, rate_limited=False
            )
            return resp


async def run_auxiliary_async_impl[T](
    mw: RetryCooldownMiddleware,
    *,
    profile_id: str,
    company_id: UUID | None,
    caller_family: str,
    budget_ledger: CompanyBudgetLedger,
    call_fn: Callable[[], Awaitable[tuple[T, LLMUsage, str, float, str | None]]],
    wait_for_cooldown: bool = True,
    max_cooldown_wait_s: float | None = None,
) -> T:
    """Async Embedding/Rerank runner sharing budget, AIMD, cooldown wait & telemetry."""
    prof, prov = mw._provider_for(profile_id)
    deployment = prof.effective_deployment
    budget_ledger.check_pre_call(company_id, provider_id=prof.provider, profile_id=profile_id)
    deadline = mw._clock() + prov.total_request_timeout_seconds
    eff_max_cd = mw._resolve_max_cooldown_wait(prov, call_override=max_cooldown_wait_s)
    max_rl_retries = max(prov.max_retries, 4) if prov.max_retries > 0 else 0
    other_attempt = 0
    rl_attempt = 0
    waited_cd_s = 0.0

    while True:
        try:
            lease = await mw.aimd.acquire(
                provider_id=prof.provider,
                profile_id=profile_id,
                deployment=deployment,
                deadline=deadline,
                wait_for_cooldown=wait_for_cooldown,
                max_cooldown_wait_s=eff_max_cd,
                already_waited_s=waited_cd_s,
                cooldowns=mw.cooldowns,
                clock=mw._clock,
                sleeper=mw._sleeper,
            )
        except LLMError as gate_err:
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=gate_err,
            )
            raise

        waited_cd_s = lease.cooldown_waited_seconds
        remaining = deadline - mw._clock()
        if remaining <= 0.0:
            await mw.aimd.release(lease, succeeded=False, rate_limited=False)
            t_err = LLMTimeoutError(
                f"[{prof.provider}/{profile_id}] Total timeout exhausted",
                provider_id=prof.provider,
                profile_id=profile_id,
            )
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=t_err,
            )
            raise t_err

        start_a = mw._clock()
        succeeded = False
        rate_limited = False
        try:
            value, usage, served, lat_ms, req_id = await asyncio.wait_for(
                call_fn(), timeout=remaining
            )
            succeeded = True
        except TimeoutError as exc:
            elapsed_ms = max(0.0, (mw._clock() - start_a) * 1000.0)
            t_err = LLMTimeoutError(
                f"[{prof.provider}/{profile_id}] Wall-clock timeout exceeded",
                provider_id=prof.provider,
                profile_id=profile_id,
            )
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=t_err,
                latency_ms=elapsed_ms,
            )
            wait_s = mw._compute_non_429_retry_wait(
                t_err,
                attempt=other_attempt,
                max_retries=prov.max_retries,
                deadline=deadline,
            )
            if wait_s is None:
                raise t_err from exc
            other_attempt += 1
        except LLMRateLimitError as exc:
            rate_limited = True
            elapsed_ms = max(0.0, (mw._clock() - start_a) * 1000.0)
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=exc,
                latency_ms=elapsed_ms,
            )
            should_retry = mw._record_429_and_check_retry(
                exc,
                rl_attempt=rl_attempt,
                max_rl_retries=max_rl_retries,
                deadline=deadline,
                max_cd_wait_s=eff_max_cd,
                waited_s=waited_cd_s,
                prof=prof,
                wait_for_cooldown=wait_for_cooldown,
                prefer_fallback_on_429=False,
            )
            if not should_retry:
                raise
            rl_attempt += 1
            wait_s = 0.0
        except LLMError as exc:
            elapsed_ms = max(0.0, (mw._clock() - start_a) * 1000.0)
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=exc,
                latency_ms=elapsed_ms,
            )
            wait_s = mw._compute_non_429_retry_wait(
                exc,
                attempt=other_attempt,
                max_retries=prov.max_retries,
                deadline=deadline,
            )
            if wait_s is None:
                raise
            other_attempt += 1
        else:
            emit_success_telemetry(
                collector=mw._collector,
                audit_hook=mw._audit_hook,
                company_id=company_id,
                caller_family=caller_family,
                provider_id=prof.provider,
                profile_id=profile_id,
                dialect=prov.dialect,
                requested_model=deployment,
                served_model=served,
                latency_ms=lat_ms,
                usage=usage,
                stop_reason="ok",
                request_id=req_id,
            )
            budget_ledger.record_usage(
                company_id, usage, provider_id=prof.provider, profile_id=profile_id
            )
            return value
        finally:
            await mw.aimd.release(lease, succeeded=succeeded, rate_limited=rate_limited)

        if wait_s > 0.0:
            await mw._sleeper(wait_s)


def run_auxiliary_sync_impl[T](
    mw: RetryCooldownMiddleware,
    *,
    profile_id: str,
    company_id: UUID | None,
    caller_family: str,
    budget_ledger: CompanyBudgetLedger,
    call_fn: Callable[[], tuple[T, LLMUsage, str, float, str | None]],
    wait_for_cooldown: bool = True,
    max_cooldown_wait_s: float | None = None,
) -> T:
    """Sync Embedding/Rerank runner sharing budget, cooldown wait, AIMD & telemetry."""
    prof, prov = mw._provider_for(profile_id)
    deployment = prof.effective_deployment
    budget_ledger.check_pre_call(company_id, provider_id=prof.provider, profile_id=profile_id)
    deadline = mw._clock() + prov.total_request_timeout_seconds
    eff_max_cd = mw._resolve_max_cooldown_wait(prov, call_override=max_cooldown_wait_s)
    max_rl_retries = max(prov.max_retries, 4) if prov.max_retries > 0 else 0
    other_attempt = 0
    rl_attempt = 0
    waited_cd_s = 0.0

    while True:
        try:
            waited_cd_s = mw.aimd.wait_for_cooldown_sync(
                provider_id=prof.provider,
                profile_id=profile_id,
                deployment=deployment,
                deadline=deadline,
                wait_for_cooldown=wait_for_cooldown,
                max_cooldown_wait_s=eff_max_cd,
                already_waited_s=waited_cd_s,
                cooldowns=mw.cooldowns,
                clock=mw._clock,
                sync_sleeper=mw._sync_sleeper,
            )
        except LLMError as gate_err:
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=gate_err,
            )
            raise

        if mw._clock() >= deadline:
            t_err = LLMTimeoutError(
                f"[{prof.provider}/{profile_id}] Total timeout exhausted",
                provider_id=prof.provider,
                profile_id=profile_id,
            )
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=t_err,
            )
            raise t_err

        start_a = mw._clock()
        try:
            value, usage, served, lat_ms, req_id = call_fn()
        except LLMRateLimitError as exc:
            mw.aimd.record_sync_outcome(
                prof.provider, deployment, succeeded=False, rate_limited=True
            )
            elapsed_ms = max(0.0, (mw._clock() - start_a) * 1000.0)
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=exc,
                latency_ms=elapsed_ms,
            )
            should_retry = mw._record_429_and_check_retry(
                exc,
                rl_attempt=rl_attempt,
                max_rl_retries=max_rl_retries,
                deadline=deadline,
                max_cd_wait_s=eff_max_cd,
                waited_s=waited_cd_s,
                prof=prof,
                wait_for_cooldown=wait_for_cooldown,
                prefer_fallback_on_429=False,
            )
            if not should_retry:
                raise
            rl_attempt += 1
        except LLMError as exc:
            elapsed_ms = max(0.0, (mw._clock() - start_a) * 1000.0)
            mw._emit_local_error(
                prof=prof,
                prov=prov,
                profile_id=profile_id,
                company_id=company_id,
                caller_family=caller_family,
                error=exc,
                latency_ms=elapsed_ms,
            )
            wait_s = mw._compute_non_429_retry_wait(
                exc,
                attempt=other_attempt,
                max_retries=prov.max_retries,
                deadline=deadline,
            )
            if wait_s is None:
                raise
            other_attempt += 1
            mw._sync_sleeper(wait_s)
        else:
            mw.aimd.record_sync_outcome(
                prof.provider, deployment, succeeded=True, rate_limited=False
            )
            emit_success_telemetry(
                collector=mw._collector,
                audit_hook=mw._audit_hook,
                company_id=company_id,
                caller_family=caller_family,
                provider_id=prof.provider,
                profile_id=profile_id,
                dialect=prov.dialect,
                requested_model=deployment,
                served_model=served,
                latency_ms=lat_ms,
                usage=usage,
                stop_reason="ok",
                request_id=req_id,
            )
            budget_ledger.record_usage(
                company_id, usage, provider_id=prof.provider, profile_id=profile_id
            )
            return value
