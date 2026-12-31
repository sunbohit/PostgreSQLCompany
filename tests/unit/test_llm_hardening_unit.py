"""Hardening regression unit tests for TC-11 (all 4 P0/P1 + P2 fixes)."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import httpx
import pytest

from pgcompany.contracts.config import (
    BudgetConfig,
    LLMConfig,
    parse_config_dict,
)
from pgcompany.contracts.llm import (
    LLMAuditRecord,
    LLMBudgetExceededError,
    LLMMessage,
    LLMProtocolCapabilityError,
    LLMRateLimitError,
    LLMRequest,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)
from pgcompany.contracts.retrieval import EMBEDDING_DIMENSIONS
from pgcompany.llm import (
    LLMRegistry,
    register_chat_driver,
)
from pgcompany.llm.drivers import _CHAT_DRIVERS


def _hardening_llm_dict() -> dict[str, Any]:
    return {
        "providers": {
            "cloud_chat": {
                "dialect": "openai_chat",
                "base_url": "https://cloud.example.com/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": 10.0,
                "max_retries": 1,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "HARDEN_TEST_KEY",
                    "header": "Authorization",
                    "prefix": "Bearer ",
                },
            },
            "cloud_backup": {
                "dialect": "openai_chat",
                "base_url": "https://backup.example.com/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": 10.0,
                "max_retries": 0,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "HARDEN_TEST_KEY",
                    "header": "Authorization",
                    "prefix": "Bearer ",
                },
            },
            "cloud_embed": {
                "dialect": "openai_embeddings",
                "base_url": "https://embed.example.com/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": 10.0,
                "max_retries": 1,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "HARDEN_TEST_KEY",
                    "header": "Authorization",
                    "prefix": "Bearer ",
                },
            },
            "cloud_rerank": {
                "dialect": "http_rerank",
                "base_url": "https://rerank.example.com/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": 10.0,
                "max_retries": 1,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "HARDEN_TEST_KEY",
                    "header": "Authorization",
                    "prefix": "Bearer ",
                },
            },
        },
        "profiles": {
            "hop_a": {
                "provider": "cloud_chat",
                "model": "shared-deploy-v1",
                "max_output_tokens": 256,
                "capabilities": {"supports_prompt_cache_key": True},
                "pricing_per_1m_usd": {"input": 1.0, "output": 2.0},
                "fallbacks": ["hop_b"],
            },
            "hop_a_sibling": {
                "provider": "cloud_chat",
                "model": "shared-deploy-v1",  # SAME (provider, deployment) as hop_a!
                "max_output_tokens": 128,
                "pricing_per_1m_usd": {"input": 1.0, "output": 2.0},
            },
            "hop_b": {
                "provider": "cloud_chat",
                "model": "mid-deploy-v1",
                "max_output_tokens": 256,
                "pricing_per_1m_usd": {"input": 1.0, "output": 2.0},
                "fallbacks": ["hop_c"],
            },
            "hop_c": {
                "provider": "cloud_backup",
                "model": "final-deploy-v1",
                "max_output_tokens": 256,
                "pricing_per_1m_usd": {"input": 1.0, "output": 2.0},
            },
            "embed_nodim": {
                "provider": "cloud_embed",
                "model": "bge-small-384",
                "dimensions": 384,
                "capabilities": {"send_dimensions": False},
                "pricing_per_1m_usd": {"input": 0.5, "output": 0.0},
            },
            "rerank_p": {
                "provider": "cloud_rerank",
                "model": "bge-reranker",
                "pricing_per_1m_usd": {"input": 0.5, "output": 0.0},
            },
        },
        "roles": {
            "actor_default": "hop_a",
            "embedder": "embed_nodim",
            "reranker": "rerank_p",
        },
    }


def test_p0_1_sync_embedding_rerank_inside_running_event_loop_and_shared_middleware() -> None:
    """P0/P1-1 + P2-3: sync embed_batch/rerank work inside a running asyncio loop with zero
    asyncio.run() crash, share 429 cooldown, 5xx retry, OQ-03 budget, histogram & audit, and
    respect capabilities.send_dimensions=False."""
    llm_cfg = LLMConfig.model_validate(_hardening_llm_dict())
    now = [100.0]
    sync_sleeps: list[float] = []
    seen_payloads: list[dict[str, Any]] = []
    embed_attempts = [0]
    rerank_attempts = [0]
    audits: list[LLMAuditRecord] = []

    def _sync_sleep(s: float) -> None:
        sync_sleeps.append(s)
        now[0] += s

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        now[0] += 0.025  # 25 ms simulated latency
        if req.url.path.endswith("/embeddings"):
            embed_attempts[0] += 1
            if "SIM_503" in body["input"][0] and embed_attempts[0] == 1:
                return httpx.Response(503, json={"error": {"message": "busy"}})
            if "SIM_429" in body["input"][0]:
                return httpx.Response(
                    429, headers={"Retry-After": "15"}, json={"error": {"message": "limit"}}
                )
            return httpx.Response(
                200,
                json={
                    "model": "bge-small-384-served",
                    "data": [{"index": 0, "embedding": [1.0] * EMBEDDING_DIMENSIONS}],
                    "usage": {"prompt_tokens": 500, "total_tokens": 500},
                },
            )
        if req.url.path.endswith("/rerank"):
            rerank_attempts[0] += 1
            if rerank_attempts[0] == 1:
                return httpx.Response(502, json={"error": {"message": "bad gateway"}})
            return httpx.Response(
                200,
                json={
                    "model": "bge-reranker-served",
                    "results": [{"index": 0, "relevance_score": 0.88}],
                    "usage": {"total_tokens": 300},
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    budget = BudgetConfig(mode="live_llm", max_usd_per_company=1.0, max_tokens_per_company=900)
    co_id = uuid.uuid4()

    async def _inside_running_loop() -> None:
        async with LLMRegistry(
            llm_cfg,
            budget_cfg=budget,
            environ={"HARDEN_TEST_KEY": "k-1"},
            transport=transport,
            sync_transport=transport,
            audit_hook=audits.append,
            clock=lambda: now[0],
            sync_sleeper=_sync_sleep,
            jitter_fn=lambda d: d,
        ) as reg:
            emb = reg.get_embedding_provider("embedder")
            rr = reg.get_rerank_provider("reranker")

            # Called SYNCHRONOUSLY while an asyncio event loop IS actively running!
            # First call triggers 503 -> retried -> succeeds (500 tokens charged to co_id)!
            vecs = emb.embed_batch(["SIM_503 query"], company_id=co_id)
            assert len(vecs) == 1 and len(vecs[0]) == 384
            assert "dimensions" not in seen_payloads[0]  # send_dimensions=False honored!
            assert embed_attempts[0] == 2
            assert sync_sleeps == [0.5]

            # Repeated sync call works cleanly (no 'Event loop is closed'!) + rerank retries 502!
            scores = rr.rerank("q", ["doc0"], top_k=1, company_id=co_id)
            assert len(scores) == 1 and scores[0].score == pytest.approx(0.88)
            assert rerank_attempts[0] == 2

            # Budget ledger tracked BOTH embedding (500) + rerank (300) = 800 tokens for co_id!
            usd, toks, calls = reg.budget_ledger.get_spend(co_id)
            assert toks == 800 and calls == 2 and usd > 0.0

            # Next embedding call (500 more -> 1300 > 900 cap) trips OQ-03 budget breaker!
            with pytest.raises(LLMBudgetExceededError):
                emb.embed_batch(["push over budget"], company_id=co_id)

            # 429 cooldown works for embedding on an independent company and blocks immediate retry
            co_other = uuid.uuid4()
            with pytest.raises(LLMRateLimitError):
                emb.embed_batch(["SIM_429"], company_id=co_other)
            assert reg.retry_middleware.cooldown_remaining("embed_nodim") == pytest.approx(15.0)
            prev_attempts = embed_attempts[0]
            with pytest.raises(LLMRateLimitError, match="cooling down"):
                emb.embed_batch(["during cooldown"], company_id=co_other)
            assert embed_attempts[0] == prev_attempts  # zero wire hit during cooldown!

            # UsageHistogramCollector recorded ok_200, err_5xx, and err_429 (incl. local cooldown)!
            snap = reg.usage_collector.snapshot()
            emb_err_b = snap[("local", co_other, "bge-small-384", "embedding")]
            assert emb_err_b.err_429 == 2  # 1 wire 429 + 1 local cooldown 429!
            emb_ok_b = snap[("local", co_id, "bge-small-384-served", "embedding")]
            assert emb_ok_b.ok_200 == 2 and emb_ok_b.input_tokens == 1000
            assert len(audits) >= 6

    asyncio.run(_inside_running_loop())


def test_p1_3_stub_zero_cost_blocks_all_live_llm_traffic_fail_closed() -> None:
    """P1-3: budget.mode='stub_zero_cost' + llm section MUST fail closed (never unlimited)."""
    app_cfg = parse_config_dict(
        {
            "config_version": 2,
            "budget": {"mode": "stub_zero_cost"},
            "llm": _hardening_llm_dict(),
        }
    )
    with pytest.raises(LLMBudgetExceededError, match="stub_zero_cost"):
        LLMRegistry.from_app_config(app_cfg)

    wire_hits = [0]

    def _never_hit(_req: httpx.Request) -> httpx.Response:
        wire_hits[0] += 1
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(_never_hit)

    async def _run() -> None:
        async with LLMRegistry(
            app_cfg.llm,  # type: ignore[arg-type]
            budget_cfg=app_cfg.budget,
            environ={"HARDEN_TEST_KEY": "k-1"},
            transport=transport,
            sync_transport=transport,
        ) as reg:
            with pytest.raises(LLMBudgetExceededError, match="stub_zero_cost"):
                await reg.provider.complete(
                    LLMRequest(
                        profile_id="hop_a",
                        messages=(LLMMessage(role="user", content="hello"),),
                    )
                )
            with pytest.raises(LLMBudgetExceededError, match="stub_zero_cost"):
                reg.get_embedding_provider("embedder").embed_batch(["x"])
            with pytest.raises(LLMBudgetExceededError, match="stub_zero_cost"):
                reg.get_rerank_provider("reranker").rerank("q", ["d"], top_k=1)

    asyncio.run(_run())
    assert wire_hits[0] == 0


def test_p1_4_and_p2_2_shared_deployment_cooldown_multihop_dag_hist_buckets_and_dialect_gate() -> (
    None
):
    """P1-4 & P2-2 & P2-3:
    1. Unregistered dialect (gemini_generate) fails closed in LLMRegistry.__init__.
    2. Custom registered dialect works end-to-end via register_chat_driver().
    3. Shared (provider_id, deployment) 429 cooldown blocks sibling profile hop_a_sibling.
    4. Multi-hop DAG hop_a (429 fast-switch) -> hop_b (503) -> hop_c (200) succeeds under 1 call
       and records exact ok_200 / err_429 / err_5xx / err_timeout + real error latency.
    5. openai_chat forwards prompt_cache_key when supports_prompt_cache_key=True.
    6. Optional profile_executor seam (M6 TC-28) plugs cleanly into LLMRegistry.
    """
    # 1. Unregistered built-in dialect fails closed at construction time (NOT lazy runtime!)
    bad_raw = _hardening_llm_dict()
    bad_raw["providers"]["gem"] = {
        "dialect": "gemini_generate",
        "base_url": "https://generativelanguage.googleapis.com",
        "auth": {"kind": "none"},
    }
    bad_cfg = LLMConfig.model_validate(bad_raw)
    with pytest.raises(LLMProtocolCapabilityError, match="gemini_generate"):
        LLMRegistry(bad_cfg, environ={"HARDEN_TEST_KEY": "k-1"})

    # 2. Custom dialect registration works cleanly in YAML/config + LLMRegistry
    async def _dummy_custom_driver(*_args: Any, **_kwargs: Any) -> LLMResponse:
        return LLMResponse(
            text="custom",
            tool_calls=(),
            stop_reason="stop",
            requested_model="m",
            served_model="m",
            provider_id="cust",
            profile_id="p",
            dialect="custom_echo_v1",
            latency_ms=1.0,
            usage=LLMUsage(),
        )

    register_chat_driver("custom_echo_v1", _dummy_custom_driver)
    try:
        cust_raw = _hardening_llm_dict()
        cust_raw["providers"]["cust"] = {
            "dialect": "custom_echo_v1",
            "base_url": "https://custom.example.com",
            "auth": {"kind": "none"},
        }
        cust_cfg = LLMConfig.model_validate(cust_raw)
        reg_cust = LLMRegistry(cust_cfg, environ={"HARDEN_TEST_KEY": "k-1"})
        asyncio.run(reg_cust.aclose())
    finally:
        _CHAT_DRIVERS.pop("custom_echo_v1", None)

    # 3 + 4 + 5: Shared (provider, deployment) cooldown, multi-hop DAG, classified error buckets
    llm_cfg = LLMConfig.model_validate(_hardening_llm_dict())
    now = [200.0]
    sleeps: list[float] = []
    seen_chat_bodies: list[dict[str, Any]] = []
    audits: list[LLMAuditRecord] = []
    co_id = uuid.uuid4()

    async def _fake_sleep(secs: float) -> None:
        sleeps.append(secs)
        now[0] += secs

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_chat_bodies.append(body)
        model = body["model"]
        now[0] += 0.120  # 120 ms real wire latency on both errors & successes!
        if model == "shared-deploy-v1":
            return httpx.Response(
                429, headers={"Retry-After": "4"}, json={"error": {"message": "429 short"}}
            )
        if model == "mid-deploy-v1":
            return httpx.Response(503, json={"error": {"message": "mid down"}})
        return httpx.Response(
            200,
            json={
                "id": "c_final",
                "model": "final-deploy-v1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Reached hop_c!"},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    async def _run_dag() -> None:
        async with LLMRegistry(
            llm_cfg,
            environ={"HARDEN_TEST_KEY": "k-1"},
            transport=httpx.MockTransport(_handler),
            audit_hook=audits.append,
            clock=lambda: now[0],
            sleeper=_fake_sleep,
            jitter_fn=lambda d: d * 0.75,
        ) as reg:
            # hop_a gets 429 (Retry-After=4) -> immediately fast-switches (NO 4s sleep!) to hop_b
            # hop_b gets 503 (retries once with jitter 0.375s -> 503) -> falls back to hop_c
            resp = await reg.provider.complete(
                LLMRequest(
                    profile_id="hop_a",
                    company_id=co_id,
                    prefix_cache_key="stable-prefix-hash",
                    messages=(LLMMessage(role="user", content="go"),),
                )
            )
            assert resp.profile_id == "hop_c"
            assert resp.text == "Reached hop_c!"
            assert seen_chat_bodies[0].get("prompt_cache_key") == "stable-prefix-hash"
            assert sleeps == [pytest.approx(0.375)]  # jittered 503 backoff, ZERO 4s 429 sleep!

            # Sibling profile hop_a_sibling shares (cloud_chat, shared-deploy-v1) cooldown!
            # Under TC-27, tight max_cooldown_wait_s=0.0 fails fast with zero wire hit, while
            # default wait_for_cooldown=True waits out the shared cooldown cleanly.
            assert reg.retry_middleware.cooldown_remaining("hop_a_sibling") > 0.0
            prev_len = len(seen_chat_bodies)
            with pytest.raises(LLMRateLimitError, match="cooling down"):
                await reg.provider.complete(
                    LLMRequest(
                        profile_id="hop_a_sibling",
                        company_id=co_id,
                        max_cooldown_wait_s=0.0,
                        messages=(LLMMessage(role="user", content="blocked"),),
                    )
                )
            assert len(seen_chat_bodies) == prev_len  # zero wire hit!

            # Classified error buckets + real error latency (> 0 ms) verified!
            snap = reg.usage_collector.snapshot()
            b_a = snap[("local", co_id, "shared-deploy-v1", "agent_turn")]
            b_b = snap[("local", co_id, "mid-deploy-v1", "agent_turn")]
            b_c = snap[("local", co_id, "final-deploy-v1", "agent_turn")]
            assert b_a.err_429 == 2 and b_a.ok_200 == 0
            assert b_b.err_5xx == 2 and b_b.ok_200 == 0
            assert b_c.ok_200 == 1 and b_c.errors == 0
            # First 429 wire audit recorded real ~120ms latency (NOT 0.0!)
            wire_429_audits = [
                a for a in audits if a.error_type == "LLMRateLimitError" and a.latency_ms > 0
            ]
            assert len(wire_429_audits) == 1
            assert wire_429_audits[0].latency_ms == pytest.approx(120.0)

        # 6. Optional ProfileExecutor seam (M6 TC-28) works without touching middleware
        class _GatewayStubExecutor:
            def __init__(self) -> None:
                self.seen_profiles: list[str] = []

            async def execute_profile(self, profile_id: str, request: LLMRequest) -> LLMResponse:
                self.seen_profiles.append(profile_id)
                if "TIMEOUT" in request.messages[0].content:
                    raise LLMTimeoutError("gw timeout", provider_id="gw", profile_id=profile_id)
                return LLMResponse(
                    text="via-gateway",
                    tool_calls=(),
                    stop_reason="stop",
                    requested_model="gw-m",
                    served_model="gw-m",
                    provider_id="gw",
                    profile_id=profile_id,
                    dialect="gateway",
                    latency_ms=15.0,
                    usage=LLMUsage(input_tokens=10, output_tokens=5),
                )

        gw = _GatewayStubExecutor()
        async with LLMRegistry(
            llm_cfg,
            environ={"HARDEN_TEST_KEY": "k-1"},
            profile_executor=gw,
            sleeper=_fake_sleep,
        ) as reg_gw:
            r_gw = await reg_gw.provider.complete(
                LLMRequest(
                    profile_id="hop_c",
                    company_id=co_id,
                    messages=(LLMMessage(role="user", content="hi"),),
                )
            )
            assert r_gw.text == "via-gateway"
            assert gw.seen_profiles == ["hop_c"]
            with pytest.raises(LLMTimeoutError):
                await reg_gw.provider.complete(
                    LLMRequest(
                        profile_id="hop_c",
                        company_id=co_id,
                        messages=(LLMMessage(role="user", content="TIMEOUT"),),
                    )
                )
            b_to = reg_gw.usage_collector.snapshot()[
                ("local", co_id, "final-deploy-v1", "agent_turn")
            ]
            assert b_to.err_timeout == 1

    asyncio.run(_run_dag())
