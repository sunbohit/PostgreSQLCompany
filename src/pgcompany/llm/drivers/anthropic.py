"""Anthropic Messages API wire driver (``anthropic_messages``) with explicit prefix cache."""

from __future__ import annotations

from typing import Any

import httpx

from pgcompany.contracts.config import LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import (
    LLMProtocolCapabilityError,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
)
from pgcompany.llm.auth import AuthProvider
from pgcompany.llm.drivers._http import (
    build_usage,
    parse_tool_arguments,
    post_json,
    post_json_sync,
    resolve_endpoint_url,
)

_DEFAULT_PATHS: dict[str, str] = {
    "standard": "/v1/messages",
}


def encode_anthropic_payload(
    request: LLMRequest,
    profile_cfg: LLMProfileConfig,
    *,
    provider_id: str,
    profile_id: str,
) -> dict[str, Any]:
    """Encode ``LLMRequest`` into Anthropic ``/v1/messages`` JSON with ``cache_control``."""
    caps = profile_cfg.capabilities
    if request.tools and not caps.supports_tools:
        raise LLMProtocolCapabilityError(
            f"[{provider_id}/{profile_id}] Profile declares supports_tools=False "
            "but request supplied tools",
            status_code=None,
            provider_id=provider_id,
            profile_id=profile_id,
        )

    explicit_cache = caps.cache_style == "anthropic_explicit"
    messages: list[dict[str, Any]] = []
    extra_sys: list[str] = []

    for msg in request.messages:
        if msg.role == "system":
            if msg.content:
                extra_sys.append(msg.content)
        elif msg.role == "user":
            # Anthropic forbids two consecutive user turns (e.g. tool_result followed by a
            # dynamic tail delta): merge cleanly into the preceding user content block list.
            if messages and messages[-1]["role"] == "user":
                prev_content = messages[-1]["content"]
                if isinstance(prev_content, list):
                    prev_content.append({"type": "text", "text": msg.content})
                else:
                    messages[-1]["content"] = [
                        {"type": "text", "text": str(prev_content)},
                        {"type": "text", "text": msg.content},
                    ]
            else:
                messages.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for tc in msg.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.call_id,
                        "name": tc.name,
                        "input": tc.arguments if tc.arguments is not None else {},
                    }
                )
            messages.append(
                {"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]}
            )
        elif msg.role == "tool":
            # Anthropic requires consecutive tool_result blocks to be coalesced in one user turn.
            result_block = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": msg.content,
            }
            if (
                messages
                and messages[-1]["role"] == "user"
                and isinstance(messages[-1]["content"], list)
                and messages[-1]["content"]
                and messages[-1]["content"][0].get("type") == "tool_result"
            ):
                messages[-1]["content"].append(result_block)
            else:
                messages.append({"role": "user", "content": [result_block]})

    max_tokens = request.max_output_tokens or profile_cfg.max_output_tokens
    payload: dict[str, Any] = {
        "model": profile_cfg.effective_deployment,
        "max_tokens": max_tokens,
        "messages": messages,
    }

    sys_parts = [p for p in (request.system_prefix, *extra_sys) if p]
    if sys_parts:
        full_sys = "\n\n".join(sys_parts)
        if explicit_cache:
            payload["system"] = [
                {"type": "text", "text": full_sys, "cache_control": {"type": "ephemeral"}}
            ]
        else:
            payload["system"] = full_sys

    if request.tools:
        tools_payload: list[dict[str, Any]] = [
            {
                "name": tool.exposed_name,
                "description": tool.description,
                "input_schema": tool.parameters_schema,
            }
            for tool in request.tools
        ]
        if explicit_cache and tools_payload:
            tools_payload[-1]["cache_control"] = {"type": "ephemeral"}
        payload["tools"] = tools_payload

    if caps.supports_temperature and request.temperature is not None:
        payload["temperature"] = request.temperature

    return payload


def decode_anthropic_body(
    body: dict[str, Any],
    *,
    headers: httpx.Headers,
    latency_ms: float,
    provider_id: str,
    profile_id: str,
    profile_cfg: LLMProfileConfig,
) -> LLMResponse:
    """Decode Anthropic ``/v1/messages`` response and normalize cached/cache_write usage."""
    text_parts: list[str] = []
    tool_calls: list[LLMToolCall] = []

    raw_content = body.get("content")
    if isinstance(raw_content, list):
        for block in raw_content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and isinstance(block.get("text"), str):
                text_parts.append(block["text"])
            elif btype == "tool_use":
                call_id = str(block.get("id") or f"toolu_{len(tool_calls)}")
                name = str(block.get("name") or "")
                parsed_args, raw_json, parse_err = parse_tool_arguments(block.get("input"))
                if name:
                    tool_calls.append(
                        LLMToolCall(
                            call_id=call_id,
                            name=name,
                            arguments=parsed_args,
                            raw_arguments_json=raw_json,
                            parse_error=parse_err,
                        )
                    )

    raw_usage_val = body.get("usage")
    raw_usage: dict[str, Any] = raw_usage_val if isinstance(raw_usage_val, dict) else {}
    uncached = int(raw_usage.get("input_tokens") or 0)
    cached = int(raw_usage.get("cache_read_input_tokens") or 0)
    cache_write = int(raw_usage.get("cache_creation_input_tokens") or 0)
    output_tokens = int(raw_usage.get("output_tokens") or 0)
    # Normalize input_tokens = total prompt tokens across uncached + cached + cache_write
    usage = build_usage(
        input_tokens=uncached + cached + cache_write,
        cached_tokens=cached,
        cache_write_tokens=cache_write,
        output_tokens=output_tokens,
        reasoning_tokens=0,
        pricing=profile_cfg.effective_pricing,
    )

    requested_model = profile_cfg.effective_deployment
    served_model = str(body.get("model") or requested_model)
    stop_reason = str(body.get("stop_reason") or ("tool_use" if tool_calls else "end_turn"))
    request_id = headers.get("request-id") or (
        str(body["id"]) if isinstance(body.get("id"), str) else None
    )

    return LLMResponse(
        text="".join(text_parts),
        tool_calls=tuple(tool_calls),
        stop_reason=stop_reason,
        requested_model=requested_model,
        served_model=served_model,
        provider_id=provider_id,
        profile_id=profile_id,
        dialect="anthropic_messages",
        latency_ms=latency_ms,
        usage=usage,
        request_id=request_id,
    )


async def call_anthropic_messages(
    client: httpx.AsyncClient,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    request: LLMRequest,
) -> LLMResponse:
    """Invoke Anthropic ``/v1/messages`` over ``httpx``."""
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = encode_anthropic_payload(
        request, profile_cfg, provider_id=provider_id, profile_id=profile_id
    )
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
        **provider_cfg.extra_headers,
    }
    headers.update(await auth.get_headers())
    body, resp_headers, latency_ms = await post_json(
        client,
        url=url,
        headers=headers,
        query_params=provider_cfg.extra_query_params,
        payload=payload,
        timeout_seconds=provider_cfg.timeout_seconds,
        provider_id=provider_id,
        profile_id=profile_id,
    )
    return decode_anthropic_body(
        body,
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )


def call_anthropic_messages_sync(
    client: httpx.Client,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    request: LLMRequest,
) -> LLMResponse:
    """Sync Anthropic ``/v1/messages`` call backed by dedicated ``httpx.Client``."""
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = encode_anthropic_payload(
        request, profile_cfg, provider_id=provider_id, profile_id=profile_id
    )
    headers = {
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
        **provider_cfg.extra_headers,
    }
    headers.update(auth.get_headers_sync())
    body, resp_headers, latency_ms = post_json_sync(
        client,
        url=url,
        headers=headers,
        query_params=provider_cfg.extra_query_params,
        payload=payload,
        timeout_seconds=provider_cfg.timeout_seconds,
        provider_id=provider_id,
        profile_id=profile_id,
    )
    return decode_anthropic_body(
        body,
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )
