"""Targeted unit tests closing M2 coverage gaps in openai_chat, _http, and probe."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from pgcompany.contracts.config import (
    LLMConfig,
    LLMPricingConfig,
    LLMProfileConfig,
    LLMProviderConfig,
)
from pgcompany.contracts.llm import (
    LLMMessage,
    LLMProtocolCapabilityError,
    LLMRequest,
    LLMToolCall,
    LLMTransientServerError,
    LLMUsage,
)
from pgcompany.contracts.retrieval import EMBEDDING_DIMENSIONS
from pgcompany.contracts.tools import ToolShellSpec
from pgcompany.llm import LLMRegistry, run_profile_probe
from pgcompany.llm.drivers._http import (
    _extract_safe_error_message,
    compute_cost_usd,
    parse_retry_after,
    resolve_endpoint_url,
)
from pgcompany.llm.drivers.openai_chat import decode_chat_body, encode_chat_payload

_READ_TOOL = ToolShellSpec(
    canonical_name="read_record",
    exposed_name="read_record",
    description="Read a business record.",
    parameters_schema={
        "type": "object",
        "properties": {"entity_id": {"type": "string"}},
        "required": ["entity_id"],
        "additionalProperties": False,
    },
)


# ---------------------------------------------------------------------------
# 1. llm/drivers/openai_chat.py: multi-turn tool calls, prompt_cache_key, RLVR
# ---------------------------------------------------------------------------


def test_openai_chat_multi_turn_tool_encoding_strict_schema_and_prompt_cache_key() -> None:
    prof = LLMProfileConfig.model_validate(
        {
            "provider": "vllm_p",
            "model": "qwen-2.5-72b",
            "max_output_tokens": 512,
            "capabilities": {
                "supports_tools": True,
                "supports_strict_tool_schema": True,
                "supports_temperature": True,
                "supports_prompt_cache_key": True,
                "reasoning_effort": "low",
                "max_tokens_field": "max_completion_tokens",
            },
            "pricing_per_1m_usd": {"input": 0.5, "output": 1.5},
        }
    )
    tc = LLMToolCall(
        call_id="call_42",
        name="read_record",
        arguments={"entity_id": "doc:plan"},
        raw_arguments_json='{"entity_id":"doc:plan"}',
    )
    req = LLMRequest(
        profile_id="p_chat",
        system_prefix="Be accurate.",
        tools=(_READ_TOOL,),
        messages=(
            LLMMessage(role="user", content="Read doc:plan"),
            LLMMessage(role="assistant", content="", tool_calls=(tc,)),
            LLMMessage(
                role="tool",
                tool_call_id="call_42",
                tool_name="read_record",
                content='{"status":"committed","body":"v2"}',
            ),
            LLMMessage(role="assistant", content=""),
        ),
        temperature=0.2,
        prefix_cache_key="stable-prefix-key-123",
    )

    payload = encode_chat_payload(req, prof, provider_id="vllm_p", profile_id="p_chat")
    assert payload["model"] == "qwen-2.5-72b"
    assert payload["max_completion_tokens"] == 512
    assert payload["temperature"] == 0.2
    assert payload["reasoning_effort"] == "low"
    assert payload["prompt_cache_key"] == "stable-prefix-key-123"
    assert payload["tools"][0]["function"]["strict"] is True

    msgs = payload["messages"]
    assert msgs[0] == {"role": "system", "content": "Be accurate."}
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"] is None
    assert msgs[2]["tool_calls"] == [
        {
            "id": "call_42",
            "type": "function",
            "function": {"name": "read_record", "arguments": '{"entity_id":"doc:plan"}'},
        }
    ]
    assert msgs[3] == {
        "role": "tool",
        "tool_call_id": "call_42",
        "content": '{"status":"committed","body":"v2"}',
    }
    # Empty assistant message without tool_calls becomes "" (not None)
    assert msgs[4] == {"role": "assistant", "content": ""}

    # Profile with supports_tools=False rejects requests carrying tools
    no_tools_prof = LLMProfileConfig.model_validate(
        {
            "provider": "vllm_p",
            "model": "text-only",
            "capabilities": {"supports_tools": False},
            "pricing_per_1m_usd": {"input": 0.5, "output": 1.5},
        }
    )
    with pytest.raises(LLMProtocolCapabilityError, match="supports_tools=False"):
        encode_chat_payload(req, no_tools_prof, provider_id="vllm_p", profile_id="p_text")


def test_openai_chat_decode_content_parts_rlvr_logprobs_and_missing_choices() -> None:
    prof = LLMProfileConfig.model_validate(
        {
            "provider": "vllm_p",
            "model": "qwen-2.5",
            "pricing_per_1m_usd": {"input": 1.0, "output": 2.0},
        }
    )
    body = {
        "id": "cmpl-99",
        "model": "qwen-2.5-served",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Hello "},
                        {"type": "text", "text": "Meridian"},
                    ],
                },
                "finish_reason": "stop",
                "logprobs": {
                    "content": [
                        {"token": "Hello", "token_id": 101, "logprob": -0.1},
                        {"token": "Meridian", "token_id": 202, "logprob": -0.2},
                    ]
                },
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 10},
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    }
    resp = decode_chat_body(
        body,
        headers=httpx.Headers({"x-request-id": "hdr-req-1"}),
        latency_ms=15.0,
        provider_id="vllm_p",
        profile_id="p_chat",
        profile_cfg=prof,
    )
    assert resp.text == "Hello Meridian"
    assert resp.token_ids == (101, 202)
    assert resp.logprobs == (-0.1, -0.2)
    assert resp.request_id == "hdr-req-1"
    assert resp.usage.cached_tokens == 10
    assert resp.usage.reasoning_tokens == 1

    # Missing choices raises LLMTransientServerError
    with pytest.raises(LLMTransientServerError, match="missing choices"):
        decode_chat_body(
            {"id": "bad"},
            headers=httpx.Headers(),
            latency_ms=1.0,
            provider_id="vllm_p",
            profile_id="p_chat",
            profile_cfg=prof,
        )


# ---------------------------------------------------------------------------
# 2. llm/drivers/_http.py: parse_retry_after, resolve_endpoint_url, redaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("headers", "expected_min", "expected_max"),
    [
        ({"retry-after-ms": "1500"}, 1.5, 1.5),
        ({"Retry-After-Ms": "999999"}, 300.0, 300.0),
        ({"Retry-After": "12"}, 12.0, 12.0),
        ({"Retry-After": "1m30s"}, 90.0, 90.0),
        ({"Retry-After": "250ms"}, 0.25, 0.25),
        ({"Retry-After": "2h"}, 300.0, 300.0),  # capped at 300s
        ({"x-ratelimit-reset-requests": "3s500ms"}, 3.5, 3.5),
        ({"x-ratelimit-reset-tokens": "2m"}, 120.0, 120.0),
    ],
)
def test_parse_retry_after_all_duration_formats(
    headers: dict[str, str], expected_min: float, expected_max: float
) -> None:
    got = parse_retry_after(headers)
    assert got is not None
    assert expected_min <= got <= expected_max


def test_parse_retry_after_http_date_and_invalid_headers() -> None:
    future_dt = datetime.now(UTC) + timedelta(seconds=25)
    got = parse_retry_after({"Retry-After": format_datetime(future_dt, usegmt=True)})
    assert got is not None
    assert 15.0 <= got <= 30.0

    assert parse_retry_after({"retry-after-ms": "not-a-number", "Retry-After": "bogus"}) is None
    assert parse_retry_after({}) is None


def test_resolve_endpoint_url_errors_and_leading_slash_and_error_secret_redaction() -> None:
    prov = LLMProviderConfig.model_validate(
        {
            "dialect": "openai_chat",
            "base_url": "https://api.example.com/",
            "url_style": "custom",
            "path_template": "/v1/chat/{deployment}",
            "auth": {"kind": "none"},
        }
    )
    prof = LLMProfileConfig.model_validate(
        {
            "provider": "p",
            "model": "gpt-demo",
            "pricing_per_1m_usd": {"input": 1.0, "output": 1.0},
        }
    )
    assert (
        resolve_endpoint_url(prov, prof, default_paths={})
        == "https://api.example.com/v1/chat/gpt-demo"
    )
    # Leading-slash normalization when default_paths omits leading "/"
    prov_std = LLMProviderConfig.model_validate(
        {
            "dialect": "openai_chat",
            "base_url": "https://api.example.com/",
            "url_style": "standard",
            "auth": {"kind": "none"},
        }
    )
    assert (
        resolve_endpoint_url(prov_std, prof, default_paths={"standard": "chat/completions"})
        == "https://api.example.com/chat/completions"
    )

    prov_missing = LLMProviderConfig.model_validate(
        {
            "dialect": "openai_chat",
            "base_url": "https://api.example.com",
            "url_style": "azure_v1",
            "auth": {"kind": "none"},
        }
    )
    with pytest.raises(LLMProtocolCapabilityError, match="does not define a default path"):
        resolve_endpoint_url(prov_missing, prof, default_paths={"standard": "/chat/completions"})

    # Secret redaction in _extract_safe_error_message across JSON + plain-text error echoes
    tok_a = uuid.uuid4().hex[:16]
    tok_b = uuid.uuid4().hex[:16]
    tok_c = uuid.uuid4().hex[:12]
    fake_sk = f"sk-{tok_a}"
    fake_bearer = f"Bearer {tok_b}"
    resp_json = httpx.Response(
        401,
        json={"error": {"message": f"Rejected auth {fake_bearer} key={fake_sk} api_key={tok_c}"}},
    )
    msg_json = _extract_safe_error_message(resp_json)
    assert fake_sk not in msg_json
    assert tok_b not in msg_json
    assert tok_c not in msg_json
    assert "<REDACTED>" in msg_json

    resp_plain = httpx.Response(500, text=f"upstream panic x-api-key: {fake_sk}")
    msg_plain = _extract_safe_error_message(resp_plain)
    assert fake_sk not in msg_plain
    assert "<REDACTED>" in msg_plain


def test_pricing_cache_write_defaults_to_input_rate_and_rejects_underpricing() -> None:
    """Azure/OpenAI Responses API reports non-zero cache_write_tokens on cold fills.

    Omitting cache_write must bill cache_write_tokens at 1.0x input (never $0.00), while
    explicitly setting cache_write < input when input > 0 fails closed at config parse time.
    """
    azure_pricing = LLMPricingConfig(input=2.0, cached_input=0.5, output=8.0)
    assert azure_pricing.effective_cache_write == 2.0
    assert azure_pricing.effective_cached_input == 0.5

    cold_usage = LLMUsage(
        input_tokens=2_181,
        cached_tokens=0,
        cache_write_tokens=2_178,
        output_tokens=23,
    )
    # 3 uncached * $2 + 2178 cache_write * $2 + 23 out * $8 = $0.004546 (NOT $0.000190!)
    assert compute_cost_usd(cold_usage, azure_pricing) == pytest.approx(0.004546)

    # Omitting cached_input falls back conservatively to input rate
    simple_pricing = LLMPricingConfig(input=2.0, output=8.0)
    warm_usage = LLMUsage(input_tokens=1_000, cached_tokens=800, output_tokens=100)
    assert compute_cost_usd(warm_usage, simple_pricing) == pytest.approx(0.0028)

    # Anthropic explicit 1.25x cache_write rate works cleanly
    anth_pricing = LLMPricingConfig(input=3.0, cached_input=0.3, cache_write=3.75, output=15.0)
    assert anth_pricing.effective_cache_write == 3.75

    # Accidentally passing cache_write=0.0 when input > 0 fails closed!
    with pytest.raises(ValueError, match="TOTAL per-1M token rate"):
        LLMPricingConfig(input=2.0, cached_input=0.5, cache_write=0.0, output=8.0)


# ---------------------------------------------------------------------------
# 3. llm/probe.py: openai_embeddings & http_rerank probe branches
# ---------------------------------------------------------------------------


def test_run_profile_probe_embeddings_rerank_and_token_bounds() -> None:
    cfg = LLMConfig.model_validate(
        {
            "providers": {
                "embed_p": {
                    "dialect": "openai_embeddings",
                    "base_url": "https://embed.local/v1",
                    "auth": {"kind": "none"},
                },
                "rerank_p": {
                    "dialect": "http_rerank",
                    "base_url": "https://rerank.local/v1",
                    "auth": {"kind": "none"},
                },
            },
            "profiles": {
                "p_embed": {
                    "provider": "embed_p",
                    "model": "text-embed-384",
                    "dimensions": EMBEDDING_DIMENSIONS,
                    "pricing_per_1m_usd": {"input": 0.02, "output": 0.0},
                },
                "p_rerank": {
                    "provider": "rerank_p",
                    "model": "bge-rerank",
                    "pricing_per_1m_usd": {"input": 0.01, "output": 0.0},
                },
            },
        }
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            vec = [0.01] * EMBEDDING_DIMENSIONS
            return httpx.Response(
                200,
                json={
                    "model": "text-embed-384",
                    "data": [{"index": 0, "embedding": vec}],
                    "usage": {"prompt_tokens": 5},
                },
            )
        if request.url.path.endswith("/rerank"):
            body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
            assert len(body["documents"]) == 2
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"index": 0, "relevance_score": 0.92},
                        {"index": 1, "relevance_score": 0.15},
                    ]
                },
            )
        return httpx.Response(404, json={"error": "unexpected"})

    async def _run() -> None:
        async with LLMRegistry(cfg, transport=httpx.MockTransport(_handler)) as reg:
            rep_e = await run_profile_probe(reg, "p_embed")
            assert rep_e.passed is True
            assert rep_e.dialect == "openai_embeddings"
            assert rep_e.checks[0].check_name == "embedding_384d"

            rep_r = await run_profile_probe(reg, "p_rerank")
            assert rep_r.passed is True
            assert rep_r.dialect == "http_rerank"
            assert rep_r.checks[0].check_name == "rerank_ordering"

            with pytest.raises(ValueError, match="max_output_tokens"):
                await run_profile_probe(reg, "p_embed", max_output_tokens=999)

    asyncio.run(_run())
