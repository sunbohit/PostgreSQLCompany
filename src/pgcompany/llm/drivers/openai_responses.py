"""OpenAI & Azure OpenAI Responses API wire driver (``openai_responses``)."""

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
    "standard": "/responses",
    "azure_v1": "/openai/v1/responses",
    "azure_deployment": "/openai/responses",
}


def encode_responses_payload(
    request: LLMRequest,
    profile_cfg: LLMProfileConfig,
    *,
    provider_id: str,
    profile_id: str,
) -> dict[str, Any]:
    """Encode a vendor-agnostic ``LLMRequest`` into OpenAI/Azure Responses API JSON."""
    caps = profile_cfg.capabilities
    if request.tools and not caps.supports_tools:
        raise LLMProtocolCapabilityError(
            f"[{provider_id}/{profile_id}] Profile declares supports_tools=False "
            "but request supplied tools",
            status_code=None,
            provider_id=provider_id,
            profile_id=profile_id,
        )

    input_items: list[dict[str, Any]] = []
    for msg in request.messages:
        if msg.role == "user":
            input_items.append({"type": "message", "role": "user", "content": msg.content})
        elif msg.role == "system":
            input_items.append({"type": "message", "role": "developer", "content": msg.content})
        elif msg.role == "assistant":
            if msg.content:
                input_items.append({"type": "message", "role": "assistant", "content": msg.content})
            for tc in msg.tool_calls:
                input_items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.call_id,
                        "name": tc.name,
                        "arguments": tc.raw_arguments_json,
                    }
                )
        elif msg.role == "tool":
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.tool_call_id,
                    "output": msg.content,
                }
            )

    max_tokens = request.max_output_tokens or profile_cfg.max_output_tokens
    max_field = caps.max_tokens_field or "max_output_tokens"
    payload: dict[str, Any] = {
        "model": profile_cfg.effective_deployment,
        "input": input_items,
        max_field: max_tokens,
    }
    if request.system_prefix:
        payload["instructions"] = request.system_prefix

    if request.tools:
        tools_payload: list[dict[str, Any]] = []
        for tool in request.tools:
            entry: dict[str, Any] = {
                "type": "function",
                "name": tool.exposed_name,
                "description": tool.description,
                "parameters": tool.parameters_schema,
            }
            if caps.supports_strict_tool_schema:
                entry["strict"] = True
            tools_payload.append(entry)
        payload["tools"] = tools_payload

    if caps.supports_temperature and request.temperature is not None:
        payload["temperature"] = request.temperature

    eff_reasoning = request.reasoning_effort or caps.reasoning_effort
    if eff_reasoning is not None:
        payload["reasoning"] = {"effort": eff_reasoning}

    if caps.supports_prompt_cache_key and request.prefix_cache_key:
        payload["prompt_cache_key"] = request.prefix_cache_key

    return payload


def decode_responses_body(
    body: dict[str, Any],
    *,
    headers: httpx.Headers,
    latency_ms: float,
    provider_id: str,
    profile_id: str,
    profile_cfg: LLMProfileConfig,
) -> LLMResponse:
    """Decode an OpenAI/Azure Responses API JSON body into a normalized ``LLMResponse``."""
    text_parts: list[str] = []
    tool_calls: list[LLMToolCall] = []

    raw_output = body.get("output")
    if isinstance(raw_output, list):
        for item in raw_output:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "message":
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        if part.get("type") in ("output_text", "text"):
                            val = part.get("text")
                            if isinstance(val, str):
                                text_parts.append(val)
                elif isinstance(content, str):
                    text_parts.append(content)
            elif itype == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or f"call_{len(tool_calls)}")
                name = str(item.get("name") or "")
                parsed_args, raw_json, parse_err = parse_tool_arguments(item.get("arguments"))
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

    if not text_parts and isinstance(body.get("output_text"), str):
        text_parts.append(body["output_text"])

    raw_usage_val = body.get("usage")
    raw_usage: dict[str, Any] = raw_usage_val if isinstance(raw_usage_val, dict) else {}
    in_det_val = raw_usage.get("input_tokens_details")
    in_details: dict[str, Any] = in_det_val if isinstance(in_det_val, dict) else {}
    out_det_val = raw_usage.get("output_tokens_details")
    out_details: dict[str, Any] = out_det_val if isinstance(out_det_val, dict) else {}
    usage = build_usage(
        input_tokens=int(raw_usage.get("input_tokens") or 0),
        cached_tokens=int(in_details.get("cached_tokens") or 0),
        cache_write_tokens=int(in_details.get("cache_write_tokens") or 0),
        output_tokens=int(raw_usage.get("output_tokens") or 0),
        reasoning_tokens=int(out_details.get("reasoning_tokens") or 0),
        pricing=profile_cfg.effective_pricing,
    )

    status = str(body.get("status") or ("tool_calls" if tool_calls else "completed"))
    inc_details = body.get("incomplete_details")
    if status == "incomplete" and isinstance(inc_details, dict) and inc_details.get("reason"):
        status = f"incomplete:{inc_details['reason']}"
    elif status == "completed" and tool_calls:
        status = "tool_calls"

    requested_model = profile_cfg.effective_deployment
    served_model = str(body.get("model") or requested_model)
    request_id = headers.get("x-request-id") or (
        str(body["id"]) if isinstance(body.get("id"), str) else None
    )

    return LLMResponse(
        text="".join(text_parts),
        tool_calls=tuple(tool_calls),
        stop_reason=status,
        requested_model=requested_model,
        served_model=served_model,
        provider_id=provider_id,
        profile_id=profile_id,
        dialect="openai_responses",
        latency_ms=latency_ms,
        usage=usage,
        request_id=request_id,
    )


async def call_openai_responses(
    client: httpx.AsyncClient,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    request: LLMRequest,
) -> LLMResponse:
    """Invoke an OpenAI or Azure OpenAI ``/responses`` endpoint over ``httpx``."""
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = encode_responses_payload(
        request, profile_cfg, provider_id=provider_id, profile_id=profile_id
    )
    headers = {"Content-Type": "application/json", **provider_cfg.extra_headers}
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
    return decode_responses_body(
        body,
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )


def call_openai_responses_sync(
    client: httpx.Client,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    request: LLMRequest,
) -> LLMResponse:
    """Sync ``/responses`` call backed by dedicated ``httpx.Client``."""
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = encode_responses_payload(
        request, profile_cfg, provider_id=provider_id, profile_id=profile_id
    )
    headers = {"Content-Type": "application/json", **provider_cfg.extra_headers}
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
    return decode_responses_body(
        body,
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )
