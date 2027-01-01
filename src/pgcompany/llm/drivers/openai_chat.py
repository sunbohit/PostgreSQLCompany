"""OpenAI-compatible Chat Completions wire driver (``openai_chat``).

Covers OpenAI, Azure OpenAI deployments, DeepSeek, Qwen, OpenRouter, Together, Fireworks,
vLLM, SGLang, Ollama, and LiteLLM Proxy over a single ~190-line ``httpx`` driver.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import httpx

from pgcompany.contracts.config import LLMProfileConfig, LLMProviderConfig
from pgcompany.contracts.llm import (
    LLMProtocolCapabilityError,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
    LLMTransientServerError,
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
    "standard": "/chat/completions",
    "azure_v1": "/openai/v1/chat/completions",
    "azure_deployment": "/openai/deployments/{deployment}/chat/completions",
}
_NON_STRICT_NON_STRING_UNION_TYPES: frozenset[str] = frozenset(
    {"integer", "number", "boolean", "array", "object"}
)


def _project_non_strict_tool_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Project optional non-string nullable unions to plain types for non-strict APIs.

    Some OpenAI-compatible backends (notably DashScope / Qwen XML tool-call parsers when
    ``supports_strict_tool_schema=False``) degrade JSON Schema union arrays such as
    ``["integer", "null"]``, ``["boolean", "null"]``, ``["array", "null"]``, or
    ``["object", "null"]`` into raw string parameters. Projecting optional non-string unions
    to non-union ``{"type": "integer"|"number"|"boolean"|"array"|"object"}`` (while keeping
    them out of ``required``) restores native typed argument generation without affecting
    OpenAI/Azure strict-schema paths.
    """
    out: dict[str, Any] = copy.deepcopy(dict(schema))
    props = out.get("properties")
    if not isinstance(props, dict):
        return out
    required = set(out.get("required") or ())

    for prop_name, raw_prop in props.items():
        if not isinstance(raw_prop, dict):
            continue
        if prop_name not in required:
            prop_type = raw_prop.get("type")
            if isinstance(prop_type, list) and "null" in prop_type:
                non_null = [t for t in prop_type if t != "null"]
                if len(non_null) == 1 and non_null[0] in _NON_STRICT_NON_STRING_UNION_TYPES:
                    raw_prop["type"] = non_null[0]
                    if isinstance(raw_prop.get("enum"), list):
                        raw_prop["enum"] = [v for v in raw_prop["enum"] if v is not None]
            elif isinstance(raw_prop.get("anyOf"), list) and len(raw_prop["anyOf"]) == 2:
                branches = [b for b in raw_prop["anyOf"] if isinstance(b, dict)]
                null_branches = [b for b in branches if b.get("type") == "null"]
                non_string_branches = [
                    b for b in branches if b.get("type") in _NON_STRICT_NON_STRING_UNION_TYPES
                ]
                if len(null_branches) == 1 and len(non_string_branches) == 1:
                    outer_desc = raw_prop.get("description")
                    projected = copy.deepcopy(non_string_branches[0])
                    if outer_desc is not None and "description" not in projected:
                        projected["description"] = outer_desc
                    raw_prop.clear()
                    raw_prop.update(projected)

        if isinstance(raw_prop.get("properties"), dict):
            props[prop_name] = _project_non_strict_tool_schema(raw_prop)
            continue

        items = raw_prop.get("items")
        if isinstance(items, dict):
            if isinstance(items.get("properties"), dict):
                raw_prop["items"] = _project_non_strict_tool_schema(items)
            elif isinstance(items.get("anyOf"), list):
                for idx, branch in enumerate(items["anyOf"]):
                    if isinstance(branch, dict) and isinstance(branch.get("properties"), dict):
                        items["anyOf"][idx] = _project_non_strict_tool_schema(branch)

    return out


def encode_chat_payload(
    request: LLMRequest,
    profile_cfg: LLMProfileConfig,
    *,
    provider_id: str,
    profile_id: str,
) -> dict[str, Any]:
    """Encode a vendor-agnostic ``LLMRequest`` into ``/chat/completions`` JSON."""
    caps = profile_cfg.capabilities
    if request.tools and not caps.supports_tools:
        raise LLMProtocolCapabilityError(
            f"[{provider_id}/{profile_id}] Profile declares supports_tools=False "
            "but request supplied tools",
            status_code=None,
            provider_id=provider_id,
            profile_id=profile_id,
        )

    messages: list[dict[str, Any]] = []
    if request.system_prefix:
        messages.append({"role": "system", "content": request.system_prefix})

    for msg in request.messages:
        if msg.role in ("system", "user"):
            messages.append({"role": msg.role, "content": msg.content})
        elif msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.call_id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.raw_arguments_json},
                    }
                    for tc in msg.tool_calls
                ]
            elif entry["content"] is None:
                entry["content"] = ""
            messages.append(entry)
        elif msg.role == "tool":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id,
                    "content": msg.content,
                }
            )

    max_tokens = request.max_output_tokens or profile_cfg.max_output_tokens
    max_field = caps.max_tokens_field or "max_tokens"
    payload: dict[str, Any] = {
        "model": profile_cfg.effective_deployment,
        "messages": messages,
        max_field: max_tokens,
    }

    if request.tools:
        tools_payload: list[dict[str, Any]] = []
        for tool in request.tools:
            params = (
                tool.parameters_schema
                if caps.supports_strict_tool_schema
                else _project_non_strict_tool_schema(tool.parameters_schema)
            )
            fn: dict[str, Any] = {
                "name": tool.exposed_name,
                "description": tool.description,
                "parameters": params,
            }
            if caps.supports_strict_tool_schema:
                fn["strict"] = True
            tools_payload.append({"type": "function", "function": fn})
        payload["tools"] = tools_payload

    if caps.supports_temperature and request.temperature is not None:
        payload["temperature"] = request.temperature

    eff_reasoning = request.reasoning_effort or caps.reasoning_effort
    if eff_reasoning is not None:
        payload["reasoning_effort"] = eff_reasoning

    if caps.supports_prompt_cache_key and request.prefix_cache_key:
        payload["prompt_cache_key"] = request.prefix_cache_key

    return payload


def _extract_rlvr_tokens(
    choice: dict[str, Any],
) -> tuple[tuple[int, ...] | None, tuple[float, ...] | None]:
    raw_lp = choice.get("logprobs")
    if not isinstance(raw_lp, dict):
        return None, None
    content = raw_lp.get("content")
    if not isinstance(content, list) or not content:
        return None, None
    logprobs: list[float] = []
    token_ids: list[int] = []
    has_ids = True
    for item in content:
        if not isinstance(item, dict) or "logprob" not in item:
            return None, None
        logprobs.append(float(item["logprob"]))
        tid = item.get("token_id")
        if isinstance(tid, int) and not isinstance(tid, bool):
            token_ids.append(tid)
        else:
            has_ids = False
    return (tuple(token_ids) if has_ids else None), tuple(logprobs)


def decode_chat_body(
    body: dict[str, Any],
    *,
    headers: httpx.Headers,
    latency_ms: float,
    provider_id: str,
    profile_id: str,
    profile_cfg: LLMProfileConfig,
) -> LLMResponse:
    """Decode an OpenAI-compatible ``/chat/completions`` JSON body into ``LLMResponse``."""
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise LLMTransientServerError(
            f"[{provider_id}/{profile_id}] Chat response missing choices[0]",
            provider_id=provider_id,
            profile_id=profile_id,
        )
    choice = choices[0]
    msg_val = choice.get("message")
    message: dict[str, Any] = msg_val if isinstance(msg_val, dict) else {}
    raw_content = message.get("content")
    if isinstance(raw_content, str):
        text = raw_content
    elif isinstance(raw_content, list):
        text = "".join(
            str(p.get("text", ""))
            for p in raw_content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    else:
        text = ""

    tool_calls: list[LLMToolCall] = []
    raw_tcs = message.get("tool_calls")
    if isinstance(raw_tcs, list):
        for tc in raw_tcs:
            if not isinstance(tc, dict):
                continue
            fn_val = tc.get("function")
            fn: dict[str, Any] = fn_val if isinstance(fn_val, dict) else {}
            call_id = str(tc.get("id") or f"call_{len(tool_calls)}")
            name = str(fn.get("name") or "")
            parsed_args, raw_json, parse_err = parse_tool_arguments(fn.get("arguments"))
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
    p_det_val = raw_usage.get("prompt_tokens_details")
    p_details: dict[str, Any] = p_det_val if isinstance(p_det_val, dict) else {}
    c_det_val = raw_usage.get("completion_tokens_details")
    c_details: dict[str, Any] = c_det_val if isinstance(c_det_val, dict) else {}
    usage = build_usage(
        input_tokens=int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0),
        cached_tokens=int(p_details.get("cached_tokens") or 0),
        cache_write_tokens=int(p_details.get("cache_write_tokens") or 0),
        output_tokens=int(
            raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0
        ),
        reasoning_tokens=int(c_details.get("reasoning_tokens") or 0),
        pricing=profile_cfg.effective_pricing,
    )

    token_ids, logprobs = _extract_rlvr_tokens(choice)
    requested_model = profile_cfg.effective_deployment
    served_model = str(body.get("model") or requested_model)
    stop_reason = str(choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop"))
    request_id = headers.get("x-request-id") or (
        str(body["id"]) if isinstance(body.get("id"), str) else None
    )

    return LLMResponse(
        text=text,
        tool_calls=tuple(tool_calls),
        stop_reason=stop_reason,
        requested_model=requested_model,
        served_model=served_model,
        provider_id=provider_id,
        profile_id=profile_id,
        dialect="openai_chat",
        latency_ms=latency_ms,
        usage=usage,
        request_id=request_id,
        token_ids=token_ids,
        logprobs=logprobs,
    )


async def call_openai_chat(
    client: httpx.AsyncClient,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    request: LLMRequest,
) -> LLMResponse:
    """Invoke an OpenAI-compatible ``/chat/completions`` endpoint over ``httpx``."""
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = encode_chat_payload(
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
    return decode_chat_body(
        body,
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )


def call_openai_chat_sync(
    client: httpx.Client,
    *,
    provider_id: str,
    profile_id: str,
    provider_cfg: LLMProviderConfig,
    profile_cfg: LLMProfileConfig,
    auth: AuthProvider,
    request: LLMRequest,
) -> LLMResponse:
    """Sync ``/chat/completions`` call backed by dedicated ``httpx.Client``."""
    url = resolve_endpoint_url(provider_cfg, profile_cfg, default_paths=_DEFAULT_PATHS)
    payload = encode_chat_payload(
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
    return decode_chat_body(
        body,
        headers=resp_headers,
        latency_ms=latency_ms,
        provider_id=provider_id,
        profile_id=profile_id,
        profile_cfg=profile_cfg,
    )
