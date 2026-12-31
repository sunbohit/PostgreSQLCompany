"""Offline unit tests for TC-27: 429 resilience, AIMD single-probe, cached budget & routing."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from pgcompany._cli_create import _build_parser, _parse_role_routing_args, _validate_cli_args
from pgcompany.contracts.config import BudgetConfig, LLMConfig
from pgcompany.contracts.llm import (
    LLMAuthError,
    LLMBudgetExceededError,
    LLMMessage,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMTransientServerError,
    LLMUsage,
)
from pgcompany.contracts.simulation import RoleRoutingRule
from pgcompany.contracts.tools import ActorIdentity
from pgcompany.llm import (
    AIMDConcurrencyController,
    CompanyBudgetLedger,
    LLMRegistry,
)
from pgcompany.llm._aimd import default_cooldown_stagger
from pgcompany.llm._telemetry import default_jitter, system_jitter_uniform
from pgcompany.simulation._barrier_deciders import LLMBarrierDecider
from pgcompany.simulation.facade import validate_live_llm_guard
from pgcompany.simulation.rng import NamedRNGRegistry


def _tc27_llm_dict(
    *,
    max_retries: int = 2,
    total_timeout: float = 30.0,
    max_cooldown_wait: float = 120.0,
) -> dict[str, Any]:
    return {
        "providers": {
            "primary_p": {
                "dialect": "openai_chat",
                "base_url": "https://primary.example.com/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": total_timeout,
                "max_cooldown_wait_seconds": max_cooldown_wait,
                "max_retries": max_retries,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "TC27_TEST_KEY",
                    "header": "Authorization",
                    "prefix": "Bearer ",
                },
            },
            "backup_p": {
                "dialect": "openai_chat",
                "base_url": "https://backup.example.com/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": total_timeout,
                "max_cooldown_wait_seconds": max_cooldown_wait,
                "max_retries": 0,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "TC27_TEST_KEY",
                    "header": "Authorization",
                    "prefix": "Bearer ",
                },
            },
            "embed_p": {
                "dialect": "openai_embeddings",
                "base_url": "https://embed.example.com/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": total_timeout,
                "max_cooldown_wait_seconds": max_cooldown_wait,
                "max_retries": max_retries,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "TC27_TEST_KEY",
                    "header": "Authorization",
                    "prefix": "Bearer ",
                },
            },
            "rerank_p": {
                "dialect": "http_rerank",
                "base_url": "https://rerank.example.com/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": total_timeout,
                "max_cooldown_wait_seconds": max_cooldown_wait,
                "max_retries": max_retries,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "TC27_TEST_KEY",
                    "header": "Authorization",
                    "prefix": "Bearer ",
                },
            },
        },
        "profiles": {
            "actor_main": {
                "provider": "primary_p",
                "model": "gpt-main",
                "max_output_tokens": 256,
                "pricing_per_1m_usd": {"input": 2.0, "cached_input": 0.2, "output": 8.0},
            },
            "actor_fast_prof": {
                "provider": "backup_p",
                "model": "gpt-fast",
                "max_output_tokens": 256,
                "pricing_per_1m_usd": {"input": 0.5, "cached_input": 0.05, "output": 2.0},
            },
            "actor_with_fb": {
                "provider": "primary_p",
                "model": "gpt-main",
                "max_output_tokens": 256,
                "pricing_per_1m_usd": {"input": 2.0, "cached_input": 0.2, "output": 8.0},
                "fallbacks": ["actor_fast_prof"],
            },
            "embed_384": {
                "provider": "embed_p",
                "model": "bge-small",
                "dimensions": 384,
                "pricing_per_1m_usd": {"input": 0.1, "output": 0.0},
            },
            "rerank_m": {
                "provider": "rerank_p",
                "model": "bge-reranker",
                "pricing_per_1m_usd": {"input": 0.1, "output": 0.0},
            },
        },
        "roles": {
            "actor_default": "actor_main",
            "actor_fast": "actor_fast_prof",
            "actor_fb": "actor_with_fb",
            "embedder": "embed_384",
            "reranker": "rerank_m",
        },
    }


def _ok_chat_json(
    text: str, *, in_tok: int = 100, cached_tok: int = 0, out_tok: int = 20
) -> dict[str, Any]:
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:8]}",
        "model": "gpt-main-served",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "prompt_tokens_details": {"cached_tokens": cached_tok},
        },
    }


def test_tc27_a1_thundering_herd_12_actors_aimd_single_probe_zero_429_cost_and_rng_invariance() -> (
    None
):
    """Acceptance #1: 12 concurrent actors hit 3 initial 429s -> AIMD shrink + strictly 1
    post-cooldown probe + additive recovery + 12/12 success + $0 429 spend + identical NamedRNG."""
    llm_cfg = LLMConfig.model_validate(_tc27_llm_dict(max_retries=2, total_timeout=30.0))
    budget = BudgetConfig(mode="live_llm", max_usd_per_company=5.0, max_tokens_per_company=500_000)
    co_id = uuid.uuid4()

    # Baseline business RNG sequence WITHOUT any 429 storm
    rng_baseline = NamedRNGRegistry(root_seed="tc27-enterprise-seed", company_id=co_id)
    baseline_draws = [rng_baseline.stream("arrivals", f"occ:{i}").random() for i in range(12)]

    wire_calls = 0
    in_flight_wire = 0
    max_probe_concurrency = 0
    saw_first_post_429_success = False

    async def _async_handler(req: httpx.Request) -> httpx.Response:
        nonlocal wire_calls, in_flight_wire, max_probe_concurrency, saw_first_post_429_success
        wire_calls += 1
        call_num = wire_calls
        in_flight_wire += 1
        try:
            if call_num <= 3:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "0.08"},
                    json={"error": {"message": f"rate limited #{call_num}"}},
                )
            if not saw_first_post_429_success:
                # Hold the recovery probe briefly so any bug that woke >1 waiter is caught!
                max_probe_concurrency = max(max_probe_concurrency, in_flight_wire)
                await asyncio.sleep(0.03)
                max_probe_concurrency = max(max_probe_concurrency, in_flight_wire)
                saw_first_post_429_success = True
            else:
                await asyncio.sleep(0.005)
            body = json.loads(req.content.decode("utf-8"))
            tag = body["messages"][0]["content"]
            return httpx.Response(200, json=_ok_chat_json(f"ok:{tag}", in_tok=200, out_tok=50))
        finally:
            in_flight_wire -= 1

    rng_with_429 = NamedRNGRegistry(root_seed="tc27-enterprise-seed", company_id=co_id)

    async def _run() -> tuple[list[LLMResponse], list[float], Any, tuple[float, int, int]]:
        async with LLMRegistry(
            llm_cfg,
            budget_cfg=budget,
            environ={"TC27_TEST_KEY": "k-tc27"},
            transport=httpx.MockTransport(_async_handler),
            aimd_max_concurrency=12,
            aimd_recovery_successes=2,
        ) as reg:

            async def _one(i: int) -> LLMResponse:
                return await reg.provider.complete(
                    LLMRequest(
                        role="actor_default",
                        company_id=co_id,
                        messages=(LLMMessage(role="user", content=f"actor-{i}"),),
                    )
                )

            responses = list(await asyncio.gather(*(_one(i) for i in range(12))))
            draws = [rng_with_429.stream("arrivals", f"occ:{i}").random() for i in range(12)]
            snap = reg.aimd_controller.snapshot("primary_p", "gpt-main")
            spend = reg.budget_ledger.get_spend(co_id)
            return responses, draws, snap, spend

    responses, draws_429, aimd_snap, (spent_usd, spent_tokens, billed_calls) = asyncio.run(_run())

    # 12/12 actors succeeded with zero premature LLMRateLimitError
    assert len(responses) == 12
    assert {r.text for r in responses} == {f"ok:actor-{i}" for i in range(12)}
    # Strict single-probe guarantee after cooldown (NEVER thundering-herd notify_all!)
    assert max_probe_concurrency == 1
    assert aimd_snap.total_429_reductions >= 1
    assert aimd_snap.total_probes_sent >= 1
    assert aimd_snap.total_additive_increases >= 1
    assert aimd_snap.in_flight == 0 and not aimd_snap.probe_in_flight
    # 429 failures billed exact $0.00 / 0 tokens (only the 12 successful 200 calls billed!)
    assert billed_calls == 12
    assert spent_tokens == 12 * 250
    expected_usd = round(12 * ((200 * 2.0 + 50 * 8.0) / 1_000_000), 8)
    assert spent_usd == pytest.approx(expected_usd)
    # NamedRNGRegistry business draws are 100% byte-identical despite 429 jitter
    assert draws_429 == baseline_draws


def test_tc27_cooldown_wait_vs_fallback_sync_aux_and_path_a_cap() -> None:
    """Covers wait_for_cooldown decoupling, Path A max_cooldown_wait_s=15s cap,
    execute_profile_sync, run_auxiliary_async, and run_auxiliary_sync."""
    llm_cfg = LLMConfig.model_validate(_tc27_llm_dict(max_retries=2, total_timeout=60.0))
    now = [100.0]
    async_sleeps: list[float] = []
    sync_sleeps: list[float] = []

    async def _asleep(s: float) -> None:
        async_sleeps.append(s)
        now[0] += s

    def _ssleep(s: float) -> None:
        sync_sleeps.append(s)
        now[0] += s

    class _SyncStubExec:
        def __init__(self) -> None:
            self.calls = 0

        def execute_profile_sync(self, profile_id: str, request: LLMRequest) -> LLMResponse:
            self.calls += 1
            if "SYNC_503" in request.messages[0].content and self.calls == 1:
                raise LLMTransientServerError("sync 503", status_code=503, profile_id=profile_id)
            if "SYNC_429" in request.messages[0].content and self.calls == 1:
                raise LLMRateLimitError("sync 429", retry_after_seconds=3.0, profile_id=profile_id)
            return LLMResponse(
                text="sync-ok",
                tool_calls=(),
                stop_reason="stop",
                requested_model="gpt-main",
                served_model="gpt-main",
                provider_id="primary_p",
                profile_id=profile_id,
                dialect="openai_chat",
                latency_ms=10.0,
                usage=LLMUsage(input_tokens=10, output_tokens=5),
            )

    emb_calls = [0]
    rr_calls = [0]
    chat_calls = [0]

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/embeddings"):
            emb_calls[0] += 1
            if emb_calls[0] == 1:
                return httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "429"})
            return httpx.Response(
                200,
                json={
                    "model": "bge-small",
                    "data": [{"index": 0, "embedding": [1.0] * 384}],
                    "usage": {"prompt_tokens": 20, "total_tokens": 20},
                },
            )
        if req.url.path.endswith("/rerank"):
            rr_calls[0] += 1
            if rr_calls[0] == 1:
                return httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "429"})
            return httpx.Response(
                200,
                json={
                    "model": "bge-reranker",
                    "results": [{"index": 0, "relevance_score": 0.9}],
                    "usage": {"total_tokens": 10},
                },
            )
        chat_calls[0] += 1
        if req.url.host == "primary.example.com" and chat_calls[0] == 1:
            return httpx.Response(429, headers={"Retry-After": "20"}, json={"error": "429"})
        return httpx.Response(200, json=_ok_chat_json(f"from:{req.url.host}"))

    transport = httpx.MockTransport(_handler)
    sync_exec = _SyncStubExec()

    async def _run() -> None:
        async with LLMRegistry(
            llm_cfg,
            environ={"TC27_TEST_KEY": "k-tc27"},
            transport=transport,
            sync_transport=transport,
            sync_profile_executor=sync_exec,
            clock=lambda: now[0],
            sleeper=_asleep,
            sync_sleeper=_ssleep,
            jitter_fn=lambda d: d,
            stagger_fn=lambda _cd, _mx: 0.0,
        ) as reg:
            # 1. Healthy fallback (actor_fb -> actor_fast_prof): fast-switches with 0 sleep!
            r_fb = await reg.provider.complete(
                LLMRequest(
                    role="actor_fb",
                    messages=(LLMMessage(role="user", content="hello"),),
                )
            )
            assert r_fb.text == "from:backup.example.com"
            assert async_sleeps == []
            assert reg.retry_middleware.cooldown_remaining("actor_main") == pytest.approx(20.0)

            # 2. Path A tight max_cooldown_wait_s=15.0 rejects 20s cooldown (retryable=True)
            with pytest.raises(LLMRateLimitError, match="cooling down") as exc_cap:
                await reg.provider.complete(
                    LLMRequest(
                        role="actor_default",
                        max_cooldown_wait_s=15.0,
                        messages=(LLMMessage(role="user", content="path-a-grpo"),),
                    )
                )
            assert exc_cap.value.retryable is True
            assert async_sleeps == []

            # 3. Path B pinned/no-fallback with default 120s cap waits out 20s cooldown!
            r_b = await reg.provider.complete(
                LLMRequest(
                    role="actor_default",
                    pinned=True,
                    messages=(LLMMessage(role="user", content="path-b-wait"),),
                )
            )
            assert r_b.text == "from:primary.example.com"
            assert async_sleeps == [pytest.approx(20.0)]

            # 4. Async auxiliary (embeddings) waits out 2s 429 cooldown and succeeds!
            emb = reg.get_embedding_provider("embedder")
            vecs = await emb.aembed_batch(["hello"])
            assert len(vecs) == 1 and emb_calls[0] == 2
            assert async_sleeps[-1] == pytest.approx(2.0)

            # 5. Sync auxiliary (rerank) waits out 2s 429 cooldown and succeeds!
            rr = reg.get_rerank_provider("reranker")
            scores = rr.rerank("q", ["doc"], top_k=1)
            assert len(scores) == 1 and rr_calls[0] == 2
            assert sync_sleeps == [pytest.approx(2.0)]

            # 6. execute_profile_sync waits out 3s 429 cooldown and succeeds!
            r_sync = reg.retry_middleware.execute_profile_sync(
                "actor_main",
                LLMRequest(
                    profile_id="actor_main",
                    messages=(LLMMessage(role="user", content="SYNC_429"),),
                ),
            )
            assert r_sync.text == "sync-ok" and sync_exec.calls == 2
            assert sync_sleeps[-1] == pytest.approx(3.0)

            # Sync 503 retry path
            sync_exec.calls = 0
            r_sync2 = reg.retry_middleware.execute_profile_sync(
                "actor_main",
                LLMRequest(
                    profile_id="actor_main",
                    messages=(LLMMessage(role="user", content="SYNC_503"),),
                ),
            )
            assert r_sync2.text == "sync-ok" and sync_exec.calls == 2

    asyncio.run(_run())


def test_tc27_a4_cached_token_budget_weight_vs_strict_raw_and_auth_fail_fast() -> None:
    """Acceptance #4: 90% KV Cache doesn't trip token cap at $0.38; strict_raw_tokens preserves
    raw mode; LLMAuthError & LLMBudgetExceededError fail fast with 0 retries."""
    co_cached = uuid.uuid4()
    co_strict = uuid.uuid4()

    # 90% cached input (100k in, 90k cached, 2k out) x 10 calls = 1.02M raw tokens, ~$0.38 USD!
    usage_90pct = LLMUsage(
        input_tokens=100_000,
        cached_tokens=90_000,
        output_tokens=2_000,
        estimated_cost_usd=0.038,
    )
    assert usage_90pct.total_tokens == 102_000
    assert usage_90pct.effective_billed_tokens(cached_token_weight=0.1) == 21_000
    assert usage_90pct.effective_billed_tokens(strict_raw_tokens=True) == 102_000

    ledger_disc = CompanyBudgetLedger.from_budget_config(
        BudgetConfig(
            mode="live_llm",
            max_usd_per_company=5.0,
            max_tokens_per_company=500_000,
            cached_token_weight=0.1,
            strict_raw_tokens=False,
        )
    )
    for _ in range(10):
        ledger_disc.check_pre_call(co_cached)
        ledger_disc.record_usage(co_cached, usage_90pct)
    usd, eff_toks, calls = ledger_disc.get_spend(co_cached)
    assert calls == 10 and usd == pytest.approx(0.38)
    assert eff_toks == 210_000 < 500_000
    assert ledger_disc.get_raw_tokens(co_cached) == 1_020_000

    # strict_raw_tokens=True trips on the 5th call (510k > 500k)
    ledger_raw = CompanyBudgetLedger.from_budget_config(
        BudgetConfig(
            mode="live_llm",
            max_usd_per_company=5.0,
            max_tokens_per_company=500_000,
            strict_raw_tokens=True,
        )
    )
    with pytest.raises(LLMBudgetExceededError):
        for _ in range(10):
            ledger_raw.check_pre_call(co_strict)
            ledger_raw.record_usage(co_strict, usage_90pct)

    # Auth error (HTTP 401) fails fast with ZERO retries (1 wire call only)
    llm_cfg = LLMConfig.model_validate(_tc27_llm_dict(max_retries=3))
    auth_calls = [0]

    def _auth_fail(_req: httpx.Request) -> httpx.Response:
        auth_calls[0] += 1
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    async def _check_auth() -> None:
        async with LLMRegistry(
            llm_cfg,
            environ={"TC27_TEST_KEY": "bad-key"},
            transport=httpx.MockTransport(_auth_fail),
        ) as reg:
            with pytest.raises(LLMAuthError):
                await reg.provider.complete(
                    LLMRequest(
                        role="actor_default",
                        messages=(LLMMessage(role="user", content="hi"),),
                    )
                )

    asyncio.run(_check_auth())
    assert auth_calls[0] == 1


def test_tc27_aimd_edges_role_routing_and_cli_flags_unit() -> None:
    """Covers AIMD validation/edges, SystemRandom jitter helpers, RoleRoutingRule matching,
    validate_live_llm_guard role_routing checks, and CLI flag parsing/validation."""
    # Jitter & stagger helpers
    from pgcompany.simulation._network_backoff import (
        network_backoff_sleep,
        network_jitter_uniform,
    )

    assert default_jitter(0.0) == 0.0
    assert 0.5 <= default_jitter(1.0) <= 1.0
    assert system_jitter_uniform(2.0, 1.0) == 2.0
    assert network_jitter_uniform(2.0, 1.0) == 2.0
    assert 0.0 <= network_jitter_uniform(0.0, 0.5) <= 0.5
    asyncio.run(network_backoff_sleep(0.0))
    asyncio.run(network_backoff_sleep(0.001))
    assert 0.0 <= default_cooldown_stagger(1.0, 0.5) <= 0.05
    assert default_cooldown_stagger(0.0, 0.5) == 0.0

    # AIMD constructor validation
    with pytest.raises(ValueError, match="max_limit"):
        AIMDConcurrencyController(max_limit=0)
    with pytest.raises(ValueError, match="min_limit"):
        AIMDConcurrencyController(max_limit=4, min_limit=5)
    with pytest.raises(ValueError, match="initial_limit"):
        AIMDConcurrencyController(max_limit=4, initial_limit=5)
    with pytest.raises(ValueError, match="recovery_successes"):
        AIMDConcurrencyController(recovery_successes=0)

    # RoleRoutingRule validation & matching across actor_id / capability / department / role_title
    with pytest.raises(ValueError, match="llm_role"):
        RoleRoutingRule(llm_role="", actor_ids=("actor:emp_00",))
    with pytest.raises(ValueError, match="at least one selector"):
        RoleRoutingRule(llm_role="actor_fast")

    cid = uuid.uuid4()
    vp = ActorIdentity(
        company_id=cid,
        actor_id="actor:emp_00",
        actor_kind="internal",
        display_name="Alice",
        role_title="VP of Finance",
        timezone="UTC",
        profile={"department": "Finance", "capabilities": ["budget_approver"]},
    )
    eng = ActorIdentity(
        company_id=cid,
        actor_id="actor:emp_01",
        actor_kind="internal",
        display_name="Bob",
        role_title="Staff Engineer",
        timezone="UTC",
        profile={"department": "Engineering", "capabilities": []},
    )
    rules = (
        RoleRoutingRule(llm_role="actor_default", capabilities=("budget_approver",)),
        RoleRoutingRule(llm_role="actor_fast", departments=("engineering",)),
        RoleRoutingRule(llm_role="actor_default", role_titles=("director",)),
        RoleRoutingRule(llm_role="actor_fast", actor_ids=("actor:ext_00",)),
    )
    assert rules[0].matches(vp) and not rules[0].matches(eng)
    assert rules[1].matches(eng) and not rules[1].matches(vp)

    # LLMBarrierDecider resolves role per actor cleanly (default max_read_rounds == 4)
    class _DummyProvider:
        async def complete(self, request: LLMRequest) -> LLMResponse:
            raise NotImplementedError

        async def aclose(self) -> None:
            return None

    dec = LLMBarrierDecider(_DummyProvider(), role="actor_default", role_routing=rules)
    assert dec._max_read_rounds == 4
    assert dec.resolve_role_for_actor(vp) == "actor_default"
    assert dec.resolve_role_for_actor(eng) == "actor_fast"

    # validate_live_llm_guard rejects unknown role in role_routing & bad cached_token_weight
    llm_cfg = LLMConfig.model_validate(_tc27_llm_dict())
    with pytest.raises(ValueError, match="role_routing"):
        validate_live_llm_guard(
            llm_config=llm_cfg,
            confirm_live=True,
            max_usd=1.0,
            max_tokens=10_000,
            llm_role="actor_default",
            role_routing=(RoleRoutingRule(llm_role="missing_role", actor_ids=("actor:emp_00",)),),
        )
    with pytest.raises(ValueError, match="cached_token_weight"):
        validate_live_llm_guard(
            llm_config=llm_cfg,
            confirm_live=True,
            max_usd=1.0,
            max_tokens=10_000,
            cached_token_weight=1.5,
        )

    # CLI --role-routing parser & fail-closed cross-mode checks
    parsed_rr = _parse_role_routing_args(
        [
            "actor:actor:emp_00=actor_default",
            "capability:budget_approver=actor_default",
            "department:Engineering=actor_fast",
            "role_title:VP=actor_default",
        ]
    )
    assert len(parsed_rr) == 4
    for bad_rr in ("no_equals", "no_colon=actor_fast", "unknown:x=actor_fast", "actor:=actor_fast"):
        with pytest.raises(ValueError):
            _parse_role_routing_args([bad_rr])

    parser = _build_parser()
    with pytest.raises(ValueError, match="--resume requires --company-id"):
        _validate_cli_args(parser.parse_args(["--mode", "simulate", "--resume"]))
    with pytest.raises(ValueError, match="--company-id requires --resume"):
        _validate_cli_args(
            parser.parse_args(["--mode", "simulate", "--company-id", str(uuid.uuid4())])
        )
    with pytest.raises(ValueError, match="--mode simulate"):
        _validate_cli_args(parser.parse_args(["--mode", "bootstrap", "--max-concurrency", "4"]))
    with pytest.raises(ValueError, match="--llm-config"):
        _validate_cli_args(
            parser.parse_args(["--mode", "simulate", "--cached-token-weight", "0.2"])
        )

    # AIMD timeout when waiting for slot under exhausted deadline
    async def _aimd_timeout_check() -> None:
        ctrl = AIMDConcurrencyController(max_limit=1)
        from pgcompany.llm._telemetry import CooldownTracker

        cd = CooldownTracker()
        t = [10.0]
        lease = await ctrl.acquire(
            provider_id="p",
            profile_id="prof",
            deployment="d",
            deadline=20.0,
            wait_for_cooldown=True,
            max_cooldown_wait_s=10.0,
            already_waited_s=0.0,
            cooldowns=cd,
            clock=lambda: t[0],
        )
        try:
            with pytest.raises(LLMTimeoutError):
                await ctrl.acquire(
                    provider_id="p",
                    profile_id="prof",
                    deployment="d",
                    deadline=10.02,
                    wait_for_cooldown=True,
                    max_cooldown_wait_s=10.0,
                    already_waited_s=0.0,
                    cooldowns=cd,
                    clock=lambda: t[0],
                )
        finally:
            await ctrl.release(lease, succeeded=True, rate_limited=False)

    asyncio.run(_aimd_timeout_check())
    assert datetime.now(UTC).tzinfo is not None


def test_tc27_aux_middleware_sync_async_failure_and_barrier_facade_guards_unit(
    tmp_path: Any,
) -> None:
    """Covers sync/async auxiliary failure/retry/timeout/gate paths, barrier & facade guards."""
    from pathlib import Path

    from pgcompany.contracts.llm import LLMRequest
    from pgcompany.domains import build_default_registry
    from pgcompany.simulation.barrier import DecisionBarrier, _classify_proposal_exception
    from pgcompany.simulation.facade import (
        arun_company_simulation,
        load_bootstrap_spec_file,
    )

    llm_cfg = LLMConfig.model_validate(_tc27_llm_dict(max_retries=1, total_timeout=10.0))
    now = [100.0]

    async def _asleep(s: float) -> None:
        now[0] += s

    def _ssleep(s: float) -> None:
        now[0] += s

    def _ok_transport(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_ok_chat_json("ok"))

    # 1. Missing sync executor raises NotImplementedError
    async def _check_aux_failures() -> None:
        async with LLMRegistry(
            llm_cfg,
            environ={"TC27_TEST_KEY": "k"},
            transport=httpx.MockTransport(_ok_transport),
            clock=lambda: now[0],
            sleeper=_asleep,
            sync_sleeper=_ssleep,
            jitter_fn=lambda d: d,
            stagger_fn=lambda _cd, _mx: 0.0,
        ) as reg:
            req = LLMRequest(
                profile_id="actor_main",
                messages=(LLMMessage(role="user", content="x"),),
            )
            # Default LLMRegistry now auto-wires _SyncWireProfileExecutor out of the box (Probe 3)!
            sync_wire_resp = reg.retry_middleware.execute_profile_sync("actor_main", req)
            assert sync_wire_resp.text == "ok"

            # Custom async-only profile_executor without sync_profile_executor raises cleanly
            class _AsyncOnlyExec:
                async def execute_profile(
                    self, profile_id: str, request: LLMRequest
                ) -> LLMResponse:
                    raise NotImplementedError

            async with LLMRegistry(
                llm_cfg,
                environ={"TC27_TEST_KEY": "k"},
                profile_executor=_AsyncOnlyExec(),
                clock=lambda: now[0],
            ) as async_only_reg:
                with pytest.raises(NotImplementedError):
                    async_only_reg.retry_middleware.execute_profile_sync("actor_main", req)

            # Pre-arm cooldown on embed_384 and hit gate error on async & sync aux
            reg.retry_middleware.cooldowns.record("embed_p", "bge-small", 30.0)

            async def _never_called_async() -> tuple[int, LLMUsage, str, float, str | None]:
                return 1, LLMUsage(), "bge-small", 1.0, None

            with pytest.raises(LLMRateLimitError):
                await reg.retry_middleware.run_auxiliary_async(
                    profile_id="embed_384",
                    company_id=None,
                    caller_family="embedding",
                    budget_ledger=reg.budget_ledger,
                    call_fn=_never_called_async,
                    max_cooldown_wait_s=0.0,
                )
            with pytest.raises(LLMRateLimitError):
                reg.retry_middleware.run_auxiliary_sync(
                    profile_id="embed_384",
                    company_id=None,
                    caller_family="embedding",
                    budget_ledger=reg.budget_ledger,
                    call_fn=lambda: (1, LLMUsage(), "bge-small", 1.0, None),
                    max_cooldown_wait_s=0.0,
                )

            # Clear cooldown and test async aux TimeoutError + 503 retry + 401 fail fast
            now[0] += 40.0
            to_calls = [0]

            async def _timeout_then_ok() -> tuple[str, LLMUsage, str, float, str | None]:
                to_calls[0] += 1
                if to_calls[0] == 1:
                    raise TimeoutError("aux hang")
                return "ok-to", LLMUsage(input_tokens=5), "bge-small", 2.0, "req1"

            assert (
                await reg.retry_middleware.run_auxiliary_async(
                    profile_id="embed_384",
                    company_id=None,
                    caller_family="embedding",
                    budget_ledger=reg.budget_ledger,
                    call_fn=_timeout_then_ok,
                )
                == "ok-to"
            )

            # Always timeout exhausts retries
            async def _always_timeout() -> tuple[str, LLMUsage, str, float, str | None]:
                raise TimeoutError("hard hang")

            with pytest.raises(LLMTimeoutError):
                await reg.retry_middleware.run_auxiliary_async(
                    profile_id="embed_384",
                    company_id=None,
                    caller_family="embedding",
                    budget_ledger=reg.budget_ledger,
                    call_fn=_always_timeout,
                )

            # Async aux 503 retry -> ok, and 401 fail fast
            err_calls = [0]

            async def _503_then_ok() -> tuple[str, LLMUsage, str, float, str | None]:
                err_calls[0] += 1
                if err_calls[0] == 1:
                    raise LLMTransientServerError("503", status_code=503)
                return "ok-503", LLMUsage(), "bge-small", 1.0, None

            assert (
                await reg.retry_middleware.run_auxiliary_async(
                    profile_id="embed_384",
                    company_id=None,
                    caller_family="embedding",
                    budget_ledger=reg.budget_ledger,
                    call_fn=_503_then_ok,
                )
                == "ok-503"
            )

            async def _401_async() -> tuple[str, LLMUsage, str, float, str | None]:
                raise LLMAuthError("401", status_code=401)

            with pytest.raises(LLMAuthError):
                await reg.retry_middleware.run_auxiliary_async(
                    profile_id="embed_384",
                    company_id=None,
                    caller_family="embedding",
                    budget_ledger=reg.budget_ledger,
                    call_fn=_401_async,
                )

            # Sync aux 503 retry -> ok, 401 fail fast, 429 exhaustion (no retry with max_retries=0)
            s_calls = [0]

            def _sync_503_then_ok() -> tuple[str, LLMUsage, str, float, str | None]:
                s_calls[0] += 1
                if s_calls[0] == 1:
                    raise LLMTransientServerError("503", status_code=503)
                return "ok-s503", LLMUsage(), "bge-reranker", 1.0, None

            assert (
                reg.retry_middleware.run_auxiliary_sync(
                    profile_id="rerank_m",
                    company_id=None,
                    caller_family="rerank",
                    budget_ledger=reg.budget_ledger,
                    call_fn=_sync_503_then_ok,
                )
                == "ok-s503"
            )

            def _sync_401() -> tuple[str, LLMUsage, str, float, str | None]:
                raise LLMAuthError("401", status_code=401)

            with pytest.raises(LLMAuthError):
                reg.retry_middleware.run_auxiliary_sync(
                    profile_id="rerank_m",
                    company_id=None,
                    caller_family="rerank",
                    budget_ledger=reg.budget_ledger,
                    call_fn=_sync_401,
                )

            # Sync aux 429 with huge Retry-After exceeding deadline -> fail fast
            def _sync_big_429() -> tuple[str, LLMUsage, str, float, str | None]:
                raise LLMRateLimitError("big 429", retry_after_seconds=999.0)

            with pytest.raises(LLMRateLimitError):
                reg.retry_middleware.run_auxiliary_sync(
                    profile_id="rerank_m",
                    company_id=None,
                    caller_family="rerank",
                    budget_ledger=reg.budget_ledger,
                    call_fn=_sync_big_429,
                )

        # Sync profile executor gate error, deadline timeout & 401 fail fast
        class _FailSyncExec:
            def execute_profile_sync(self, profile_id: str, request: LLMRequest) -> LLMResponse:
                if "429BIG" in request.messages[0].content:
                    raise LLMRateLimitError("big", retry_after_seconds=999.0, profile_id=profile_id)
                raise LLMAuthError("401", status_code=401, profile_id=profile_id)

        async with LLMRegistry(
            llm_cfg,
            environ={"TC27_TEST_KEY": "k"},
            transport=httpx.MockTransport(_ok_transport),
            sync_profile_executor=_FailSyncExec(),
            clock=lambda: now[0],
            sleeper=_asleep,
            sync_sleeper=_ssleep,
            jitter_fn=lambda d: d,
            stagger_fn=lambda _cd, _mx: 0.0,
        ) as reg2:
            req401 = LLMRequest(
                profile_id="actor_main",
                messages=(LLMMessage(role="user", content="401"),),
            )
            with pytest.raises(LLMAuthError):
                reg2.retry_middleware.execute_profile_sync("actor_main", req401)
            with pytest.raises(LLMTimeoutError):
                reg2.retry_middleware.execute_profile_sync(
                    "actor_main", req401, deadline=now[0] - 1.0
                )
            req429 = LLMRequest(
                profile_id="actor_main",
                messages=(LLMMessage(role="user", content="429BIG"),),
            )
            with pytest.raises(LLMRateLimitError):
                reg2.retry_middleware.execute_profile_sync("actor_main", req429)
            # Now cooling down -> gate error with max_cooldown_wait_s=0
            with pytest.raises(LLMRateLimitError):
                reg2.retry_middleware.execute_profile_sync(
                    "actor_main", req401, max_cooldown_wait_s=0.0
                )

    asyncio.run(_check_aux_failures())

    # 2. Barrier constructor validation & exception classification edges
    assert _classify_proposal_exception(RuntimeError("boom")) == (
        "RuntimeError",
        "boom",
        False,
        False,
        None,
    )
    assert _classify_proposal_exception(TimeoutError())[0] == "BarrierProposalTimeoutError"

    class _NoopDecider:
        async def propose(self, ctx: Any) -> Any:
            raise NotImplementedError

    dreg = build_default_registry()
    dummy_cid = uuid.uuid4()

    def _dummy_cf() -> Any:
        raise NotImplementedError

    with pytest.raises(ValueError, match="max_concurrency"):
        DecisionBarrier(
            conn_factory=_dummy_cf,
            company_id=dummy_cid,
            worker_epoch=1,
            registry=dreg,
            decider=_NoopDecider(),
            max_concurrency=0,
        )
    with pytest.raises(ValueError, match="proposal_timeout_seconds"):
        DecisionBarrier(
            conn_factory=_dummy_cf,
            company_id=dummy_cid,
            worker_epoch=1,
            registry=dreg,
            decider=_NoopDecider(),
            proposal_timeout_seconds=0.0,
        )
    with pytest.raises(ValueError, match="smaller than"):
        DecisionBarrier(
            conn_factory=_dummy_cf,
            company_id=dummy_cid,
            worker_epoch=1,
            registry=dreg,
            decider=_NoopDecider(),
            proposal_timeout_seconds=2.0,
            min_proposal_timeout_seconds=10.0,
        )
    with pytest.raises(ValueError, match="max_missing_rate"):
        DecisionBarrier(
            conn_factory=_dummy_cf,
            company_id=dummy_cid,
            worker_epoch=1,
            registry=dreg,
            decider=_NoopDecider(),
            max_missing_rate=1.5,
        )
    b_ok = DecisionBarrier(
        conn_factory=_dummy_cf,
        company_id=dummy_cid,
        worker_epoch=1,
        registry=dreg,
        decider=_NoopDecider(),
    )
    assert b_ok.missing_rate == 0.0
    read_runner = b_ok._make_read_tool_runner(
        actor_id="actor:emp_00",
        observed_seq=1,
        barrier_time=datetime.now(UTC),
        read_only_names=frozenset({"read_record"}),
    )
    with pytest.raises(ValueError, match="not read-only"):
        read_runner("publish_document", {})

    # 3. Facade validation edges (load_bootstrap_spec_file + arun_company_simulation guards)
    with pytest.raises(FileNotFoundError):
        load_bootstrap_spec_file(Path(tmp_path) / "missing.yaml")
    bad_yaml = Path(tmp_path) / "bad.yaml"
    bad_yaml.write_text("::::\n  - [unclosed", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to parse"):
        load_bootstrap_spec_file(bad_yaml)
    list_yaml = Path(tmp_path) / "list.yaml"
    list_yaml.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_bootstrap_spec_file(list_yaml)

    async def _check_facade_guards() -> None:
        with pytest.raises(ValueError, match="max_concurrency"):
            await arun_company_simulation(_dummy_cf, company_id=dummy_cid, max_concurrency=0)
        with pytest.raises(ValueError, match="max_barrier_retries"):
            await arun_company_simulation(_dummy_cf, company_id=dummy_cid, max_barrier_retries=-1)
        with pytest.raises(ValueError, match="max_read_rounds"):
            await arun_company_simulation(_dummy_cf, company_id=dummy_cid, max_read_rounds=-1)
        with pytest.raises(ValueError, match="worker_epoch"):
            await arun_company_simulation(_dummy_cf, company_id=dummy_cid, worker_epoch=0)
        with pytest.raises(ValueError, match="snapshot_label"):
            await arun_company_simulation(_dummy_cf, company_id=dummy_cid, snapshot_label="   ")
        with pytest.raises(ValueError, match="freeze_snapshot"):
            await arun_company_simulation(
                _dummy_cf, company_id=dummy_cid, snapshot_label="manual-tag", freeze_snapshot=False
            )

    asyncio.run(_check_facade_guards())


def test_tc27_hardening_p0_1_lost_wakeup_relay_on_cd_budget_and_cancellation() -> None:
    """P0 #1 (Probes 1 & 1c): W1 woken for single-probe recovery then exiting via cd_budget
    LLMRateLimitError OR CancelledError during sleep MUST relay wakeup to W2 (zero deadlock!)."""
    import time

    from pgcompany.llm._telemetry import CooldownTracker

    async def _probe_1_cd_budget_relay() -> None:
        ctrl = AIMDConcurrencyController(max_limit=2, stagger_fn=lambda _cd, _mx: 0.0)
        cd = CooldownTracker()

        # Arm single-probe mode by taking a lease and releasing it with rate_limited=True
        p0 = await ctrl.acquire(
            provider_id="p",
            profile_id="prof",
            deployment="d",
            deadline=time.monotonic() + 5.0,
            wait_for_cooldown=True,
            max_cooldown_wait_s=5.0,
            already_waited_s=0.0,
            cooldowns=cd,
        )
        await ctrl.release(p0, succeeded=False, rate_limited=True)

        # Probe P acquires the single recovery probe slot
        probe = await ctrl.acquire(
            provider_id="p",
            profile_id="prof",
            deployment="d",
            deadline=time.monotonic() + 5.0,
            wait_for_cooldown=True,
            max_cooldown_wait_s=5.0,
            already_waited_s=0.0,
            cooldowns=cd,
        )
        assert probe.is_probe is True

        # W1 (tight Path A budget 0.01s) and W2 (healthy budget 10.0s) both block on cond.wait()
        w1 = asyncio.create_task(
            ctrl.acquire(
                provider_id="p",
                profile_id="prof",
                deployment="d",
                deadline=time.monotonic() + 2.0,
                wait_for_cooldown=True,
                max_cooldown_wait_s=0.01,
                already_waited_s=0.0,
                cooldowns=cd,
            )
        )
        await asyncio.sleep(0.01)
        w2 = asyncio.create_task(
            ctrl.acquire(
                provider_id="p",
                profile_id="prof",
                deployment="d",
                deadline=time.monotonic() + 2.0,
                wait_for_cooldown=True,
                max_cooldown_wait_s=10.0,
                already_waited_s=0.0,
                cooldowns=cd,
            )
        )
        await asyncio.sleep(0.01)

        # Probe P hits ANOTHER 429 with 0.05s cooldown and releases -> wakes W1 first
        t0 = time.monotonic()
        cd.record("p", "d", 0.05)
        await ctrl.release(probe, succeeded=False, rate_limited=True)

        with pytest.raises(LLMRateLimitError):
            await w1

        # W2 MUST NOT deadlock until 2.0s deadline; W1's relay wakes W2 within ~0.05s!
        w2_lease = await asyncio.wait_for(w2, timeout=0.4)
        elapsed = time.monotonic() - t0
        assert w2_lease.is_probe is True
        assert elapsed < 0.35
        await ctrl.release(w2_lease, succeeded=True, rate_limited=False)

    async def _probe_1c_cancel_during_sleep_relay() -> None:
        ctrl = AIMDConcurrencyController(max_limit=2, stagger_fn=lambda _cd, _mx: 0.0)
        cd = CooldownTracker()

        p0 = await ctrl.acquire(
            provider_id="p",
            profile_id="prof",
            deployment="d",
            deadline=time.monotonic() + 5.0,
            wait_for_cooldown=True,
            max_cooldown_wait_s=5.0,
            already_waited_s=0.0,
            cooldowns=cd,
        )
        await ctrl.release(p0, succeeded=False, rate_limited=True)
        probe = await ctrl.acquire(
            provider_id="p",
            profile_id="prof",
            deployment="d",
            deadline=time.monotonic() + 5.0,
            wait_for_cooldown=True,
            max_cooldown_wait_s=5.0,
            already_waited_s=0.0,
            cooldowns=cd,
        )

        w1_sleeping = asyncio.Event()

        async def _w1_sleeper(secs: float) -> None:
            w1_sleeping.set()
            await asyncio.sleep(secs)

        w1 = asyncio.create_task(
            ctrl.acquire(
                provider_id="p",
                profile_id="prof",
                deployment="d",
                deadline=time.monotonic() + 2.0,
                wait_for_cooldown=True,
                max_cooldown_wait_s=10.0,
                already_waited_s=0.0,
                cooldowns=cd,
                sleeper=_w1_sleeper,
            )
        )
        await asyncio.sleep(0.01)
        w2 = asyncio.create_task(
            ctrl.acquire(
                provider_id="p",
                profile_id="prof",
                deployment="d",
                deadline=time.monotonic() + 2.0,
                wait_for_cooldown=True,
                max_cooldown_wait_s=10.0,
                already_waited_s=0.0,
                cooldowns=cd,
            )
        )
        await asyncio.sleep(0.01)

        t0 = time.monotonic()
        cd.record("p", "d", 0.08)
        await ctrl.release(probe, succeeded=False, rate_limited=True)

        # Wait until W1 enters cooldown sleep, then cancel W1!
        await asyncio.wait_for(w1_sleeping.wait(), timeout=0.2)
        w1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w1

        # W2 MUST be woken via W1's cancellation relay and succeed promptly!
        w2_lease = await asyncio.wait_for(w2, timeout=0.4)
        elapsed = time.monotonic() - t0
        assert w2_lease.is_probe is True
        assert elapsed < 0.35
        await ctrl.release(w2_lease, succeeded=True, rate_limited=False)

    asyncio.run(_probe_1_cd_budget_relay())
    asyncio.run(_probe_1c_cancel_during_sleep_relay())


def test_tc27_hardening_p1_1_retry_after_zero_p2_max_retries_sync_wire_and_cli_resume() -> None:
    """P1 #1 (Probe 2): Retry-After: 0 falls back to min jittered backoff instead of 0 retries.
    P2 (Probe 2b): prov.max_retries=1 fires exact 2 wire attempts (not 5!).
    P2 (Probe 3): Default LLMRegistry execute_profile_sync works across chat/responses/anthropic.
    P2 (Probe 6): CLI --resume rejects all company-creation flags fail-closed."""
    # 1. Probe 2: HTTP 429 with Retry-After: 0 & retry-after-ms: 0 retries and succeeds!
    cfg_zero = LLMConfig.model_validate(_tc27_llm_dict(max_retries=2, total_timeout=30.0))
    now = [100.0]
    sleeps: list[float] = []

    async def _asleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    calls = [0]

    def _ra0_handler(_req: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "ra0"})
        if calls[0] == 2:
            return httpx.Response(429, headers={"retry-after-ms": "0"}, json={"error": "rams0"})
        return httpx.Response(200, json=_ok_chat_json("recovered-from-ra0"))

    async def _run_ra0() -> None:
        async with LLMRegistry(
            cfg_zero,
            environ={"TC27_TEST_KEY": "k"},
            transport=httpx.MockTransport(_ra0_handler),
            clock=lambda: now[0],
            sleeper=_asleep,
            jitter_fn=lambda _d: 0.0,  # even with 0 jitter, min 0.05s floor prevents 0-retry abort!
            stagger_fn=lambda _cd, _mx: 0.0,
        ) as reg:
            resp = await reg.provider.complete(
                LLMRequest(
                    role="actor_default",
                    messages=(LLMMessage(role="user", content="ping"),),
                )
            )
            assert resp.text == "recovered-from-ra0"
            assert calls[0] == 3
            assert sleeps == [pytest.approx(0.05), pytest.approx(0.05)]

    asyncio.run(_run_ra0())

    # 2. Probe 2b: prov.max_retries=1 under persistent 429 makes EXACTLY 2 attempts (not 5!)
    cfg_r1 = LLMConfig.model_validate(_tc27_llm_dict(max_retries=1, total_timeout=30.0))
    r1_calls = [0]

    def _always_429(_req: httpx.Request) -> httpx.Response:
        r1_calls[0] += 1
        return httpx.Response(429, headers={"Retry-After": "0.1"}, json={"error": "429"})

    async def _run_r1() -> None:
        async with LLMRegistry(
            cfg_r1,
            environ={"TC27_TEST_KEY": "k"},
            transport=httpx.MockTransport(_always_429),
            clock=lambda: now[0],
            sleeper=_asleep,
            stagger_fn=lambda _cd, _mx: 0.0,
        ) as reg:
            with pytest.raises(LLMRateLimitError):
                await reg.provider.complete(
                    LLMRequest(
                        role="actor_default",
                        messages=(LLMMessage(role="user", content="ping"),),
                    )
                )

    asyncio.run(_run_r1())
    assert r1_calls[0] == 2

    # 3. Probe 3: Default execute_profile_sync works across chat/responses/anthropic!
    multi_cfg = LLMConfig.model_validate(
        {
            "providers": {
                "p_chat": {
                    "dialect": "openai_chat",
                    "base_url": "https://chat.example.com/v1",
                    "max_retries": 1,
                    "auth": {"kind": "none"},
                },
                "p_resp": {
                    "dialect": "openai_responses",
                    "base_url": "https://resp.example.com/v1",
                    "max_retries": 1,
                    "auth": {"kind": "none"},
                },
                "p_anth": {
                    "dialect": "anthropic_messages",
                    "base_url": "https://anth.example.com",
                    "max_retries": 1,
                    "auth": {"kind": "none"},
                },
            },
            "profiles": {
                "chat_p": {"provider": "p_chat", "model": "m-chat"},
                "resp_p": {"provider": "p_resp", "model": "m-resp"},
                "anth_p": {"provider": "p_anth", "model": "m-anth"},
            },
            "roles": {"r1": "chat_p", "r2": "resp_p", "r3": "anth_p"},
        }
    )

    def _multi_sync_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/responses"):
            return httpx.Response(
                200,
                json={
                    "id": "resp_1",
                    "model": "m-resp",
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "sync-resp-ok"}],
                        }
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
        if req.url.path.endswith("/v1/messages"):
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "model": "m-anth",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "sync-anth-ok"}],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                },
            )
        return httpx.Response(200, json=_ok_chat_json("sync-chat-ok"))

    async def _run_sync_dialects() -> None:
        async with LLMRegistry(
            multi_cfg,
            sync_transport=httpx.MockTransport(_multi_sync_handler),
        ) as reg:
            for pid, expected in (
                ("chat_p", "sync-chat-ok"),
                ("resp_p", "sync-resp-ok"),
                ("anth_p", "sync-anth-ok"),
            ):
                r = reg.retry_middleware.execute_profile_sync(
                    pid,
                    LLMRequest(
                        profile_id=pid,
                        messages=(LLMMessage(role="user", content="hello"),),
                    ),
                )
                assert r.text == expected

    asyncio.run(_run_sync_dialects())

    # 4. Probe 6: CLI --resume rejects ALL company creation flags fail-closed!
    parser = _build_parser()
    cid_str = str(uuid.uuid4())
    for extra_args in (
        ["--actors", "8"],
        ["--external-actors", "1"],
        ["--days", "5"],
        ["--spec", "spec.yaml"],
        ["--domain-pack", "software_eng"],
        ["--seed", "s1"],
        ["--visibility-posture", "open"],
        ["--split-tag", "train"],
    ):
        with pytest.raises(ValueError, match="cannot be combined with --resume"):
            _validate_cli_args(
                parser.parse_args(
                    ["--mode", "simulate", "--resume", "--company-id", cid_str, *extra_args]
                )
            )
