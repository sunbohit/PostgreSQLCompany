"""100% offline wire-fixture unit tests for TC-11 multi-provider LLM layer & middleware."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest

from pgcompany.contracts.config import (
    BudgetConfig,
    ConfigValidationError,
    LLMConfig,
    parse_config_dict,
)
from pgcompany.contracts.llm import (
    LLMAuditRecord,
    LLMAuthError,
    LLMBudgetExceededError,
    LLMMessage,
    LLMProtocolCapabilityError,
    LLMRateLimitError,
    LLMRequest,
    LLMTimeoutError,
    LLMToolCall,
)
from pgcompany.contracts.retrieval import EMBEDDING_DIMENSIONS, EmbeddingDimensionError
from pgcompany.contracts.tools import ToolShellSpec
from pgcompany.llm import (
    LLMRegistry,
    SecretStr,
    build_auth_provider,
    load_dotenv_file,
    parse_role_overrides,
    redact_headers,
    run_profile_probe,
)
from pgcompany.llm.probe import main as probe_main

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures" / "llm"

_READ_TOOL = ToolShellSpec(
    canonical_name="read_record",
    exposed_name="read_record",
    description="Read an authorized business record.",
    parameters_schema={
        "type": "object",
        "properties": {"entity_id": {"type": "string", "minLength": 1}},
        "required": ["entity_id"],
        "additionalProperties": False,
    },
)


def _load_fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))
    return data


def _base_llm_dict() -> dict[str, Any]:
    return {
        "providers": {
            "azure_resp": {
                "dialect": "openai_responses",
                "base_url": "https://demo-res.openai.azure.com",
                "url_style": "custom",
                "path_template": "/openai/responses",
                "extra_query_params": {"api-version": "2025-04-01-preview"},
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": 10.0,
                "max_retries": 1,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "DEMO_AZURE_KEY",
                    "header": "api-key",
                    "prefix": "",
                },
            },
            "azure_chat": {
                "dialect": "openai_chat",
                "base_url": "https://demo-res.openai.azure.com",
                "url_style": "azure_deployment",
                "extra_query_params": {"api-version": "2024-12-01-preview"},
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": 10.0,
                "max_retries": 1,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "DEMO_AZURE_KEY",
                    "header": "api-key",
                    "prefix": "",
                },
            },
            "anthropic_api": {
                "dialect": "anthropic_messages",
                "base_url": "https://api.anthropic.com",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": 10.0,
                "max_retries": 0,
                "auth": {
                    "kind": "env_api_key",
                    "env_var": "DEMO_ANTHROPIC_KEY",
                    "header": "x-api-key",
                    "prefix": "",
                },
            },
            "local_vllm": {
                "dialect": "openai_chat",
                "base_url": "http://127.0.0.1:8000/v1",
                "timeout_seconds": 5.0,
                "total_request_timeout_seconds": 10.0,
                "max_retries": 1,
                "auth": {"kind": "none"},
            },
            "local_embed": {
                "dialect": "openai_embeddings",
                "base_url": "http://localhost:8081/v1",
                "auth": {"kind": "none"},
            },
            "local_rerank": {
                "dialect": "http_rerank",
                "base_url": "http://127.0.0.1:8082/v1",
                "auth": {"kind": "none"},
            },
        },
        "profiles": {
            "primary_resp": {
                "provider": "azure_resp",
                "model": "example-reasoning-model",
                "max_output_tokens": 512,
                "capabilities": {
                    "supports_tools": True,
                    "supports_temperature": False,
                    "reasoning_effort": "medium",
                    "max_tokens_field": "max_output_tokens",
                },
                "pricing_per_1m_usd": {
                    "input": 2.0,
                    "cached_input": 0.5,
                    "output": 8.0,
                },
                "fallbacks": ["fallback_chat"],
            },
            "fallback_chat": {
                "provider": "azure_chat",
                "model": "example-reasoning-model",
                "max_output_tokens": 512,
                "capabilities": {
                    "supports_tools": True,
                    "supports_temperature": False,
                    "reasoning_effort": "none",
                    "max_tokens_field": "max_completion_tokens",
                },
                "pricing_per_1m_usd": {
                    "input": 2.0,
                    "cached_input": 0.5,
                    "output": 8.0,
                },
            },
            "judge_claude": {
                "provider": "anthropic_api",
                "model": "claude-sonnet-4-5",
                "max_output_tokens": 512,
                "capabilities": {
                    "supports_tools": True,
                    "supports_temperature": True,
                    "cache_style": "anthropic_explicit",
                },
                "pricing_per_1m_usd": {
                    "input": 3.0,
                    "cached_input": 0.3,
                    "cache_write": 3.75,
                    "output": 15.0,
                },
                "pinned": True,
            },
            "local_fast": {
                "provider": "local_vllm",
                "model": "qwen2.5-32b-instruct",
                "max_output_tokens": 512,
            },
            "embed_384": {
                "provider": "local_embed",
                "model": "BAAI/bge-small-en-v1.5",
                "dimensions": 384,
            },
            "rerank_local": {
                "provider": "local_rerank",
                "model": "bge-reranker-v2-m3",
            },
        },
        "roles": {
            "actor_default": "primary_resp",
            "actor_fast": "local_fast",
            "judge": "judge_claude",
            "embedder": "embed_384",
            "reranker": "rerank_local",
        },
    }


@pytest.mark.parametrize(
    "bad_env_var",
    [
        "sk-proj-1234567890abcdef",
        "0123456789abcdef0123456789abcdef",
        "0123456789ABCDEF0123456789ABCDEF",
        "my_lowercase_var",
        "WITH SPACE",
        "A1",
    ],
)
def test_config_rejects_plaintext_keys_and_invalid_env_var_names(bad_env_var: str) -> None:
    raw = _base_llm_dict()
    raw["providers"]["azure_resp"]["auth"]["env_var"] = bad_env_var
    with pytest.raises(ConfigValidationError, match="env_var"):
        parse_config_dict({"config_version": 2, "llm": raw})


def test_config_enforces_https_headers_dag_pinned_pricing_and_384d() -> None:
    # 1. Plaintext http:// to remote host rejected
    raw = _base_llm_dict()
    raw["providers"]["azure_resp"]["base_url"] = "http://remote.example.com"
    with pytest.raises(ConfigValidationError, match="Plaintext http://"):
        parse_config_dict({"config_version": 2, "llm": raw})

    # 2. Sensitive header in extra_headers rejected
    raw = _base_llm_dict()
    raw["providers"]["azure_resp"]["extra_headers"] = {"api-key": "leaked"}
    with pytest.raises(ConfigValidationError, match="Sensitive auth header"):
        parse_config_dict({"config_version": 2, "llm": raw})

    # 3. pinned=True + non-empty fallbacks mutually exclusive
    raw = _base_llm_dict()
    raw["profiles"]["judge_claude"]["fallbacks"] = ["local_fast"]
    with pytest.raises(ConfigValidationError, match="mutually exclusive"):
        parse_config_dict({"config_version": 2, "llm": raw})

    # 4. Cyclic fallbacks rejected
    raw = _base_llm_dict()
    raw["profiles"]["fallback_chat"]["fallbacks"] = ["primary_resp"]
    with pytest.raises(ConfigValidationError, match="Cycle detected"):
        parse_config_dict({"config_version": 2, "llm": raw})

    # 5. Cloud profile missing explicit non-zero pricing rejected
    raw = _base_llm_dict()
    raw["profiles"]["fallback_chat"]["pricing_per_1m_usd"] = None
    with pytest.raises(ConfigValidationError, match="pricing_per_1m_usd"):
        parse_config_dict({"config_version": 2, "llm": raw})

    # 6. Embedding profile with non-384 dimensions rejected
    raw = _base_llm_dict()
    raw["profiles"]["embed_384"]["dimensions"] = 1536
    with pytest.raises(ConfigValidationError, match="HALFVEC\\(384\\)"):
        parse_config_dict({"config_version": 2, "llm": raw})


def test_secret_str_redaction_dotenv_loader_and_zero_body_debug_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_val = "unit-test-dummy-secret-value-xyz"
    wrapped = SecretStr(secret_val)
    assert str(wrapped) == "***"
    assert secret_val not in repr(wrapped)
    assert wrapped == SecretStr(secret_val)
    assert redact_headers({"api-key": secret_val, "Content-Type": "application/json"}) == {
        "api-key": "***",
        "Content-Type": "application/json",
    }

    # Explicit opt-in .env loader works cleanly
    env_file = tmp_path / ".env.local"
    env_file.write_text("# comment\nPGC_UNIT_TEST_KEY='loaded_ok'\n", encoding="utf-8")
    loaded = load_dotenv_file(env_file, override=True)
    assert loaded == ("PGC_UNIT_TEST_KEY",)

    # Missing azure-identity raises clean LLMAuthError without crashing core
    from pgcompany.contracts.config import LLMAuthConfig

    az_auth = build_auth_provider(LLMAuthConfig(kind="azure_entra_id"), provider_id="az_entra")
    with pytest.raises(LLMAuthError, match="azure-auth"):
        asyncio.run(az_auth.get_headers())

    # Zero secret & zero prompt/response body in DEBUG logs!
    prompt_marker = "CONFIDENTIAL_PROMPT_MARKER_9911"
    resp_marker = "CONFIDENTIAL_RESPONSE_MARKER_8822"
    llm_cfg = LLMConfig.model_validate(_base_llm_dict())

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "r1",
                "status": "completed",
                "model": "example-reasoning-model",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": resp_marker}],
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    caplog.set_level(logging.DEBUG, logger="pgcompany.llm")

    async def _run() -> None:
        async with LLMRegistry(
            llm_cfg,
            environ={"DEMO_AZURE_KEY": secret_val},
            transport=httpx.MockTransport(_handler),
        ) as reg:
            res = await reg.provider.complete(
                LLMRequest(
                    profile_id="primary_resp",
                    messages=(LLMMessage(role="user", content=prompt_marker),),
                )
            )
            assert res.text == resp_marker

    asyncio.run(_run())
    full_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "llm_call_ok" in full_logs
    assert secret_val not in full_logs
    assert prompt_marker not in full_logs
    assert resp_marker not in full_logs


def test_offline_wire_fixtures_responses_chat_anthropic_embeddings_and_rerank() -> None:
    llm_cfg = LLMConfig.model_validate(_base_llm_dict())
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    resp_fixture = _load_fixture("openai_responses_tool_call.json")
    chat_fixture = _load_fixture("openai_chat_tool_call.json")
    anth_fixture = _load_fixture("anthropic_messages_tool_use.json")

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured.append((str(req.url), dict(req.headers), body))
        path = req.url.path
        if path.endswith("/openai/responses"):
            return httpx.Response(200, json=resp_fixture, headers={"x-request-id": "req-resp-1"})
        if path.endswith("/chat/completions"):
            return httpx.Response(200, json=chat_fixture)
        if path.endswith("/v1/messages"):
            return httpx.Response(200, json=anth_fixture, headers={"request-id": "req-anth-1"})
        if path.endswith("/embeddings"):
            dim = 1536 if "bad_dim" in body["input"][0] else EMBEDDING_DIMENSIONS
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [1.0] * dim}]},
            )
        if path.endswith("/rerank"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 1, "relevance_score": 0.9},
                        {"index": 0, "relevance_score": 0.9},
                        {"index": 2, "relevance_score": 0.2},
                    ]
                },
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    async def _run() -> None:
        async with LLMRegistry(
            llm_cfg,
            environ={"DEMO_AZURE_KEY": "k-az", "DEMO_ANTHROPIC_KEY": "k-anth"},
            transport=httpx.MockTransport(_handler),
        ) as reg:
            # 1. openai_responses: Azure custom path + temperature omitted + malformed JSON audit
            r_resp = await reg.provider.complete(
                LLMRequest(
                    role="actor_default",
                    system_prefix="System rules",
                    tools=(_READ_TOOL,),
                    temperature=0.7,  # MUST be omitted because supports_temperature=False!
                    messages=(LLMMessage(role="user", content="Read plan"),),
                )
            )
            assert r_resp.served_model == "example-reasoning-model-2026-09"
            assert r_resp.usage.input_tokens == 1200
            assert r_resp.usage.cached_tokens == 800
            assert r_resp.usage.reasoning_tokens == 120
            # Cost: (400*2.0 + 800*0.5 + 180*8.0) / 1e6 = 0.00264
            assert r_resp.usage.estimated_cost_usd == pytest.approx(0.00264)
            assert len(r_resp.tool_calls) == 2
            assert r_resp.tool_calls[0].arguments == {"entity_id": "doc:meridian_plan"}
            assert r_resp.tool_calls[1].arguments is None
            assert r_resp.tool_calls[1].parse_error is not None
            assert "broken" in r_resp.tool_calls[1].raw_arguments_json

            resp_url, resp_hdrs, resp_payload = captured[0]
            assert "api-version=2025-04-01-preview" in resp_url
            assert resp_hdrs.get("api-key") == "k-az"
            assert "temperature" not in resp_payload
            assert resp_payload["reasoning"] == {"effort": "medium"}

            # 2. openai_chat: Azure deployment path + max_completion_tokens + RLVR token_ids
            r_chat = await reg.provider.complete(
                LLMRequest(
                    profile_id="fallback_chat",
                    system_prefix="Sys",
                    tools=(_READ_TOOL,),
                    messages=(LLMMessage(role="user", content="Check plan"),),
                )
            )
            assert r_chat.served_model == "qwen2.5-32b-instruct-fp8"
            assert r_chat.token_ids == (1001, 1002)
            assert r_chat.logprobs == (-0.05, -0.01)
            chat_url, _, chat_payload = captured[1]
            assert "/openai/deployments/example-reasoning-model/chat/completions" in chat_url
            assert "max_completion_tokens" in chat_payload
            assert chat_payload["reasoning_effort"] == "none"

            # 3. anthropic_messages: explicit cache_control + coalesced tool_results + usage norm
            tc_a = LLMToolCall("t1", "read_record", {"entity_id": "doc:a"}, '{"entity_id":"doc:a"}')
            tc_b = LLMToolCall("t2", "read_record", {"entity_id": "doc:b"}, '{"entity_id":"doc:b"}')
            r_anth = await reg.provider.complete(
                LLMRequest(
                    role="judge",
                    system_prefix="Strict judge",
                    tools=(_READ_TOOL,),
                    messages=(
                        LLMMessage(role="user", content="Inspect both"),
                        LLMMessage(role="assistant", content="", tool_calls=(tc_a, tc_b)),
                        LLMMessage(role="tool", tool_call_id="t1", content="res A"),
                        LLMMessage(role="tool", tool_call_id="t2", content="res B"),
                    ),
                )
            )
            assert r_anth.served_model == "claude-sonnet-4-5-20260514"
            # Normalized total input = 100 + 400 + 500 = 1000
            assert r_anth.usage.input_tokens == 1000
            assert r_anth.usage.cache_write_tokens == 400
            assert r_anth.usage.cached_tokens == 500
            # Cost: (100*3.0 + 500*0.3 + 400*3.75 + 80*15.0) / 1e6 = 0.00315
            assert r_anth.usage.estimated_cost_usd == pytest.approx(0.00315)
            _, _, anth_payload = captured[2]
            assert anth_payload["system"][0]["cache_control"] == {"type": "ephemeral"}
            assert anth_payload["tools"][-1]["cache_control"] == {"type": "ephemeral"}
            # Two consecutive tool messages coalesced into ONE Anthropic user message!
            assert len(anth_payload["messages"][-1]["content"]) == 2

            # 4. openai_embeddings: 384-d L2-normalized + wrong dim rejected
            emb = reg.get_embedding_provider("embedder")
            vecs = await emb.aembed_batch(["hello"])
            assert len(vecs) == 1 and len(vecs[0]) == 384
            assert sum(x * x for x in vecs[0]) == pytest.approx(1.0, rel=1e-5)
            with pytest.raises(EmbeddingDimensionError):
                await emb.aembed_batch(["bad_dim"])

            # 5. http_rerank: deterministic (score DESC, index ASC) tie-break!
            rr = reg.get_rerank_provider("reranker")
            scores = await rr.arerank("q", ["d0", "d1", "d2"], top_k=2)
            assert [(s.index, s.score) for s in scores] == [(0, 0.9), (1, 0.9)]

    asyncio.run(_run())


def test_middleware_429_cooldown_pinned_fallback_400_failfast_budget_and_probe() -> None:
    llm_cfg = LLMConfig.model_validate(_base_llm_dict())
    now = [100.0]
    sleeps: list[float] = []
    calls_by_path: dict[str, int] = {}
    audit_records: list[LLMAuditRecord] = []

    async def _fake_sleep(secs: float) -> None:
        sleeps.append(secs)
        now[0] += secs

    def _handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        calls_by_path[path] = calls_by_path.get(path, 0) + 1
        body = json.loads(req.content.decode("utf-8"))
        user_txt = json.dumps(body)

        if "TRIGGER_400" in user_txt:
            return httpx.Response(
                400, json={"error": {"message": "Unsupported parameter: temperature"}}
            )
        if "TRIGGER_429" in user_txt and path.endswith("/openai/responses"):
            return httpx.Response(
                429,
                headers={"Retry-After": "30"},
                json={"error": {"message": "Rate limit exceeded"}},
            )
        if "TRIGGER_503" in user_txt and calls_by_path[path] == 1:
            return httpx.Response(503, json={"error": {"message": "Overloaded"}})
        if path.endswith("/openai/responses"):
            return httpx.Response(
                200,
                json={
                    "id": "r_ok",
                    "status": "completed",
                    "model": "example-reasoning-model",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "probe_c1",
                            "name": "read_record",
                            "arguments": '{"entity_id":"doc:probe_1"}',
                        }
                        if "read doc:probe_1" in user_txt and "function_call_output" not in user_txt
                        else {
                            "type": "message",
                            "content": [{"type": "output_text", "text": "OK"}],
                        }
                    ],
                    "usage": {"input_tokens": 500, "output_tokens": 100},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "c_fb",
                "model": "example-reasoning-model-fallback",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Fallback OK"},
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
            },
        )

    budget = BudgetConfig(mode="live_llm", max_usd_per_company=0.005, max_tokens_per_company=1_500)
    co_a = uuid.uuid4()
    co_b = uuid.uuid4()

    async def _run() -> None:
        async with LLMRegistry(
            llm_cfg,
            budget_cfg=budget,
            role_overrides=parse_role_overrides(["actor_fast=fallback_chat"]),
            environ={"DEMO_AZURE_KEY": "k-az", "DEMO_ANTHROPIC_KEY": "k-anth"},
            transport=httpx.MockTransport(_handler),
            audit_hook=audit_records.append,
            clock=lambda: now[0],
            sleeper=_fake_sleep,
        ) as reg:
            # 1. HTTP 400 -> LLMProtocolCapabilityError with ZERO retries (1 HTTP call only!)
            calls_by_path.clear()
            with pytest.raises(LLMProtocolCapabilityError, match="supports_temperature=false"):
                await reg.provider.complete(
                    LLMRequest(
                        profile_id="primary_resp",
                        messages=(LLMMessage(role="user", content="TRIGGER_400"),),
                    )
                )
            assert calls_by_path["/openai/responses"] == 1

            # 2. HTTP 429 (Retry-After=30 > 10s total_timeout) with pinned=True -> NO fallback!
            calls_by_path.clear()
            with pytest.raises(LLMRateLimitError) as exc_429:
                await reg.provider.complete(
                    LLMRequest(
                        profile_id="primary_resp",
                        pinned=True,
                        messages=(LLMMessage(role="user", content="TRIGGER_429"),),
                    )
                )
            assert exc_429.value.retry_after_seconds == 30.0
            assert reg.retry_middleware.cooldown_remaining("primary_resp") == pytest.approx(30.0)
            assert (
                calls_by_path.get("/openai/deployments/example-reasoning-model/chat/completions", 0)
                == 0
            )

            # 3. While primary_resp is cooling down, unpinned call skips hammering primary and
            #    falls back cleanly to fallback_chat recording real served_model!
            calls_by_path.clear()
            fb_resp = await reg.provider.complete(
                LLMRequest(
                    profile_id="primary_resp",
                    company_id=co_a,
                    messages=(LLMMessage(role="user", content="Normal request during cooldown"),),
                )
            )
            assert fb_resp.profile_id == "fallback_chat"
            assert fb_resp.served_model == "example-reasoning-model-fallback"
            assert calls_by_path.get("/openai/responses", 0) == 0

            # Advance clock past cooldown; test transient 503 retry succeeds on attempt 2!
            now[0] += 35.0
            calls_by_path.clear()
            ok_503 = await reg.provider.complete(
                LLMRequest(
                    profile_id="primary_resp",
                    company_id=co_a,
                    messages=(LLMMessage(role="user", content="TRIGGER_503"),),
                )
            )
            assert ok_503.text == "OK"
            assert calls_by_path["/openai/responses"] == 2
            assert sleeps  # backoff executed

            # 4. Per-company budget circuit breaker: co_a hits 1,500 token cap (600+600+600=1800)
            with pytest.raises(LLMBudgetExceededError) as exc_b:
                await reg.provider.complete(
                    LLMRequest(
                        profile_id="primary_resp",
                        company_id=co_a,
                        messages=(LLMMessage(role="user", content="Push co_a over token cap"),),
                    )
                )
            assert exc_b.value.company_id == co_a

            # Next call for co_a is blocked PRE-WIRE (0 HTTP calls)!
            calls_by_path.clear()
            with pytest.raises(LLMBudgetExceededError):
                await reg.provider.complete(
                    LLMRequest(
                        profile_id="primary_resp",
                        company_id=co_a,
                        messages=(LLMMessage(role="user", content="Must not hit wire"),),
                    )
                )
            assert calls_by_path == {}

            # Independent company co_b is unaffected by co_a's budget exhaustion!
            ok_b = await reg.provider.complete(
                LLMRequest(
                    profile_id="primary_resp",
                    company_id=co_b,
                    messages=(LLMMessage(role="user", content="co_b is healthy"),),
                )
            )
            assert ok_b.text == "OK"

            # 5. Usage histogram & audit hook populated
            hist_snap = reg.usage_collector.snapshot()
            assert any(v.calls >= 1 and sum(v.latency_hist) == v.calls for v in hist_snap.values())
            assert len(audit_records) >= 4

        # 6. Probe runner executes all 4 health checks cleanly offline
        async with LLMRegistry(
            llm_cfg,
            environ={"DEMO_AZURE_KEY": "k-az", "DEMO_ANTHROPIC_KEY": "k-anth"},
            transport=httpx.MockTransport(_handler),
        ) as probe_reg:
            probe_rep = await run_profile_probe(probe_reg, "primary_resp", max_output_tokens=64)
            assert probe_rep.passed is True
            assert len(probe_rep.checks) == 4

    asyncio.run(_run())

    # 7. CLI refuses without --confirm-live (exit code 2)
    assert probe_main(["primary_resp", "--config", "configs/llm.example.yaml"]) == 2


def test_total_request_timeout_enforces_wall_clock_ceiling() -> None:
    llm_cfg = LLMConfig.model_validate(
        {
            "providers": {
                "slow": {
                    "dialect": "openai_chat",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "timeout_seconds": 0.1,
                    "total_request_timeout_seconds": 0.15,
                    "max_retries": 0,
                    "auth": {"kind": "none"},
                }
            },
            "profiles": {"p": {"provider": "slow", "model": "slow-model"}},
            "roles": {"actor_default": "p"},
        }
    )

    async def _slow_handler(_req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.5)
        return httpx.Response(200, json={})

    async def _run() -> None:
        async with LLMRegistry(llm_cfg, transport=httpx.MockTransport(_slow_handler)) as reg:
            with pytest.raises(LLMTimeoutError):
                await reg.provider.complete(
                    LLMRequest(
                        profile_id="p",
                        messages=(LLMMessage(role="user", content="slow"),),
                    )
                )

    asyncio.run(_run())
