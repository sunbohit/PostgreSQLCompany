"""Standard MCP (``2025-06-18``) JSON-RPC 2.0 tool gateway & async client (TC-P2).

Exposes ``AsyncRLVREpisodeManager`` (``EnvSession`` + ``OverlayStoreAdapter`` +
``SplitTagFirewall``) as a protocol-compliant Model Context Protocol server over BOTH:
- **Streamable HTTP** (``POST /mcp`` + ``DELETE /mcp`` with ``MCP-Session-Id`` &
  ``MCP-Protocol-Version`` headers, mountable directly on ``OpenEnvServer`` or standalone);
- **Async stdio** (newline-delimited JSON-RPC 2.0 via ``serve_stdio()``).

Zero third-party web/HTTP SDK dependencies (100% pure Python 3.12 stdlib ``asyncio``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pgcompany.env_adapters._episode_manager import (
    AsyncRLVREpisodeManager,
    GymProtocolError,
    serialize_tool_spec,
)
from pgcompany.env_adapters._gym_clients import AsyncMCPClient, MCPClientError
from pgcompany.env_adapters._http_ws_transport import (
    HTTPRequest,
    HTTPResponse,
    strict_json_loads,
)
from pgcompany.env_adapters.split_firewall import SplitProtectionError

MCP_PROTOCOL_VERSION = "2025-06-18"
_SUPPORTED_PROTOCOL_VERSIONS: frozenset[str] = frozenset(
    {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}
)

# JSON-RPC 2.0 standard & typed server error codes
JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603
MCP_ERR_SPLIT_PROTECTION = -32003
MCP_ERR_UNSUPPORTED_STEP_MODE = -32004
MCP_ERR_EPISODE_STATE = -32009
MCP_ERR_NOT_FOUND = -32044
MCP_ERR_CAPACITY = -32029
MCP_ERR_INFRA = -32053

_LIFECYCLE_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "env_reset",
        "description": (
            "Start an isolated RLVR episode in a pooled UNLOGGED overlay branch for a registered "
            "task_id (enforces split_tag holdout firewall; supports step_mode='frozen_company')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "minLength": 1},
                "step_mode": {"type": "string", "enum": ["frozen_company", "reactive_sim"]},
                "max_steps": {"type": "integer", "minimum": 1},
                "auto_verify_on_done": {"type": "boolean"},
                "split_tag": {"type": "string"},
                "anchor": {"type": "object"},
                "contract": {"type": "object"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_state",
        "description": "Inspect current episode state (or server aggregate state if omitted).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_verify",
        "description": (
            "Run deterministic 3-leg SQLTaskVerifier over the active overlay branch and return "
            "decomposed RLVR reward + safety constraint costs (reward=null on infra env_error)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": "string"},
                "task_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_close",
        "description": "Close the episode and release its pooled UNLOGGED overlay branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "episode_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "env_search",
        "description": "Run read-only ACL-enforced BM25/hybrid search inside the active branch.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query_text": {"type": "string", "minLength": 1},
                "episode_id": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                "enable_vector": {"type": "boolean"},
            },
            "required": ["query_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "env_read_page",
        "description": (
            "Read a short record in full or a positioned character-offset page of a long "
            "record inside the active branch, returning outline & honest read_scope."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity_id": {"type": "string", "minLength": 1},
                "episode_id": {"type": "string"},
                "char_start": {"type": ["integer", "null"], "minimum": 0},
                "char_end": {"type": ["integer", "null"], "minimum": 0},
                "search_term": {"type": ["string", "null"]},
                "page_chars": {"type": ["integer", "null"], "minimum": 1, "maximum": 20000},
            },
            "required": ["entity_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "env_final_response",
        "description": "Submit the agent's final answer and terminate the active episode.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content_text": {"type": "string"},
                "episode_id": {"type": "string"},
                "token_ids": {"type": "array", "items": {"type": "integer"}},
                "logprobs": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["content_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "env_wait",
        "description": "Terminate the active episode with an explicit wait reason.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "wait_reason": {
                    "type": "string",
                    "enum": [
                        "waiting_dependency",
                        "no_actionable_work",
                        "need_clarification",
                    ],
                },
                "content_text": {"type": "string"},
                "episode_id": {"type": "string"},
                "token_ids": {"type": "array", "items": {"type": "integer"}},
                "logprobs": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["wait_reason"],
            "additionalProperties": False,
        },
    },
)


def _map_gym_error_to_jsonrpc(exc: GymProtocolError) -> int:
    if exc.error_code == "UNSUPPORTED_STEP_MODE":
        return MCP_ERR_UNSUPPORTED_STEP_MODE
    if exc.status_code == 403:
        return MCP_ERR_SPLIT_PROTECTION
    if exc.status_code == 404:
        return MCP_ERR_NOT_FOUND
    if exc.status_code == 409:
        return MCP_ERR_EPISODE_STATE
    if exc.status_code == 429:
        return MCP_ERR_CAPACITY
    if exc.status_code == 503:
        return MCP_ERR_INFRA
    return JSONRPC_INVALID_PARAMS


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any,
    code: int,
    message: str,
    *,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _mcp_tool_content(payload: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    """Format standard MCP 2025-06-18 ``tools/call`` result with text + structuredContent."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": payload,
        "isError": is_error,
    }


@dataclass
class _MCPSessionState:
    session_id: str
    protocol_version: str = MCP_PROTOCOL_VERSION
    initialized: bool = False
    current_episode_id: str | None = None
    owned_episodes: set[str] = field(default_factory=set)
    last_activity_mono: float = field(default_factory=time.monotonic)


class MCPToolGateway:
    """MCP ``2025-06-18`` JSON-RPC 2.0 gateway wrapping ``AsyncRLVREpisodeManager``."""

    def __init__(
        self,
        manager: AsyncRLVREpisodeManager,
        *,
        session_ttl_seconds: float | None = None,
    ) -> None:
        self._manager = manager
        self._session_ttl_seconds = (
            manager.config.mcp_session_ttl_seconds
            if session_ttl_seconds is None
            else session_ttl_seconds
        )
        self._sessions: dict[str, _MCPSessionState] = {}
        self._sessions_lock = asyncio.Lock()

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    async def _create_fresh_session(self, *, fixed_id: str | None = None) -> _MCPSessionState:
        async with self._sessions_lock:
            sid = fixed_id or f"mcp-{uuid.uuid4().hex[:16]}"
            st = _MCPSessionState(session_id=sid, last_activity_mono=time.monotonic())
            self._sessions[sid] = st
            return st

    async def _lookup_existing_session(self, session_id: str) -> _MCPSessionState | None:
        async with self._sessions_lock:
            st = self._sessions.get(session_id)
            if st is not None:
                st.last_activity_mono = time.monotonic()
            return st

    async def _get_or_create_stdio_session(self, session_id: str | None) -> _MCPSessionState:
        async with self._sessions_lock:
            if session_id and session_id in self._sessions:
                st = self._sessions[session_id]
                st.last_activity_mono = time.monotonic()
                return st
            sid = session_id or f"mcp-stdio-{uuid.uuid4().hex[:12]}"
            st = _MCPSessionState(session_id=sid, last_activity_mono=time.monotonic())
            self._sessions[sid] = st
            return st

    async def close_mcp_session(self, session_id: str) -> bool:
        """Close an MCP session and release any unclosed episodes; return True if existed."""
        async with self._sessions_lock:
            st = self._sessions.pop(session_id, None)
        if st is None:
            return False
        for eid in list(st.owned_episodes):
            with contextlib.suppress(Exception):
                await self._manager.close(eid, reason="client_close", truncate_if_slot_idle=True)
        return True

    async def reap_expired_sessions(self, *, ttl_seconds: float | None = None) -> list[str]:
        """Evict idle MCP sessions exceeding TTL and close any episodes they still own."""
        limit = self._session_ttl_seconds if ttl_seconds is None else ttl_seconds
        now = time.monotonic()
        async with self._sessions_lock:
            expired = [
                sid for sid, st in self._sessions.items() if (now - st.last_activity_mono) >= limit
            ]
        reaped: list[str] = []
        for sid in expired:
            if await self.close_mcp_session(sid):
                reaped.append(sid)
        return reaped

    async def handle_jsonrpc_message(
        self,
        raw_msg: Any,
        *,
        session_id: str | None = None,
        transport: Literal["http", "stdio"] = "stdio",
    ) -> tuple[dict[str, Any] | None, str, int]:
        """Dispatch one JSON-RPC 2.0 message -> ``(response_or_None, session_id, http_code)``."""
        if not isinstance(raw_msg, Mapping):
            return (
                _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "JSON-RPC message must be an object"),
                "",
                400,
            )
        if raw_msg.get("jsonrpc") != "2.0":
            return (
                _jsonrpc_error(
                    raw_msg.get("id"),
                    JSONRPC_INVALID_REQUEST,
                    "Only JSON-RPC 2.0 is supported",
                ),
                "",
                400,
            )

        method = raw_msg.get("method")
        if not isinstance(method, str) or not method:
            return (
                _jsonrpc_error(raw_msg.get("id"), JSONRPC_INVALID_REQUEST, "Missing method"),
                "",
                400,
            )
        req_id = raw_msg.get("id")
        is_notification = "id" not in raw_msg
        params = raw_msg.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            return (
                _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "params must be a JSON object"),
                "",
                400,
            )

        # MCP 2025-06-18 Streamable HTTP session rules:
        # - initialize always allocates a fresh server-generated MCP-Session-Id.
        # - Non-initialize requests with unknown/deleted MCP-Session-Id MUST return HTTP 404.
        # - Non-initialize requests without MCP-Session-Id return HTTP 400.
        if transport == "http":
            if method == "initialize":
                sess = await self._create_fresh_session()
            else:
                if not session_id or not session_id.strip():
                    return (
                        _jsonrpc_error(
                            req_id,
                            JSONRPC_INVALID_REQUEST,
                            "Missing MCP-Session-Id header; call initialize first",
                            data={"error_code": "MCP_SESSION_REQUIRED", "status_code": 400},
                        ),
                        "",
                        400,
                    )
                existing = await self._lookup_existing_session(session_id.strip())
                if existing is None:
                    return (
                        _jsonrpc_error(
                            req_id,
                            MCP_ERR_NOT_FOUND,
                            f"Unknown or terminated MCP-Session-Id {session_id!r}; re-initialize",
                            data={"error_code": "MCP_SESSION_NOT_FOUND", "status_code": 404},
                        ),
                        "",
                        404,
                    )
                sess = existing
        else:
            sess = await self._get_or_create_stdio_session(session_id)

        if method == "notifications/initialized":
            sess.initialized = True
            return (None if is_notification else _jsonrpc_result(req_id, {})), sess.session_id, 202

        if method == "initialize":
            client_ver = str(params.get("protocolVersion", MCP_PROTOCOL_VERSION))
            negotiated = (
                client_ver if client_ver in _SUPPORTED_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSION
            )
            sess.protocol_version = negotiated
            result = {
                "protocolVersion": negotiated,
                "capabilities": {
                    "tools": {"listChanged": True},
                },
                "serverInfo": {
                    "name": "pgcompany-mcp-gateway",
                    "version": "0.1.0",
                },
                "instructions": (
                    "Call env_reset with a registered task_id to open an isolated overlay branch, "
                    "invoke authorized domain tools via tools/call, submit env_final_response, "
                    "then call env_verify and env_close."
                ),
            }
            return _jsonrpc_result(req_id, result), sess.session_id, 200

        if method == "ping":
            return _jsonrpc_result(req_id, {}), sess.session_id, 200

        if method == "tools/list":
            tools: list[dict[str, Any]] = list(_LIFECYCLE_TOOL_SPECS)
            ep_id = params.get("episode_id") or sess.current_episode_id
            if isinstance(ep_id, str) and ep_id:
                for spec in self._manager.get_active_visible_tools(ep_id):
                    tools.append(serialize_tool_spec(spec))
            return _jsonrpc_result(req_id, {"tools": tools}), sess.session_id, 200

        if method == "tools/call":
            return await self._handle_tool_call(req_id, params, sess)

        if is_notification:
            return None, sess.session_id, 202
        return (
            _jsonrpc_error(req_id, JSONRPC_METHOD_NOT_FOUND, f"Unknown MCP method {method!r}"),
            sess.session_id,
            200,
        )

    async def _handle_tool_call(
        self,
        req_id: Any,
        params: Mapping[str, Any],
        sess: _MCPSessionState,
    ) -> tuple[dict[str, Any], str, int]:
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return (
                _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "tools/call requires 'name'"),
                sess.session_id,
                400,
            )
        raw_args = params.get("arguments", {})
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, Mapping):
            return (
                _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "arguments must be an object"),
                sess.session_id,
                400,
            )
        meta = params.get("_meta")
        meta_map: Mapping[str, Any] = meta if isinstance(meta, Mapping) else {}
        tname = tool_name.strip()

        try:
            if tname == "env_reset":
                res = await self._manager.reset(raw_args)
                eid = str(res["episode_id"])
                sess.current_episode_id = eid
                sess.owned_episodes.add(eid)
                return _jsonrpc_result(req_id, _mcp_tool_content(res)), sess.session_id, 200

            if tname == "env_state":
                eid_raw = raw_args.get("episode_id", sess.current_episode_id)
                if eid_raw is not None and not isinstance(eid_raw, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "episode_id must be a string")
                res = await self._manager.state(eid_raw)
                return _jsonrpc_result(req_id, _mcp_tool_content(res)), sess.session_id, 200

            if tname == "env_verify":
                eid = self._resolve_episode_id(raw_args, meta_map, sess)
                tid = raw_args.get("task_id")
                if tid is not None and not isinstance(tid, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "task_id must be a string")
                res = await self._manager.verify(eid, task_id=tid)
                is_err = res.get("execution_status") == "env_error"
                return (
                    _jsonrpc_result(req_id, _mcp_tool_content(res, is_error=is_err)),
                    sess.session_id,
                    200,
                )

            if tname == "env_close":
                eid = self._resolve_episode_id(raw_args, meta_map, sess)
                res = await self._manager.close(eid)
                sess.owned_episodes.discard(eid)
                return _jsonrpc_result(req_id, _mcp_tool_content(res)), sess.session_id, 200

            if tname == "env_search":
                eid = self._resolve_episode_id(raw_args, meta_map, sess)
                raw_q = raw_args.get("query_text", "")
                if not isinstance(raw_q, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "query_text must be a string")
                raw_limit = raw_args.get("limit", 10)
                if type(raw_limit) is not int:
                    raise GymProtocolError(400, "INVALID_REQUEST", "limit must be an integer")
                raw_vec = raw_args.get("enable_vector", False)
                if type(raw_vec) is not bool:
                    raise GymProtocolError(
                        400, "INVALID_REQUEST", "enable_vector must be a boolean"
                    )
                res = await self._manager.search_episode(
                    eid,
                    query_text=raw_q,
                    limit=raw_limit,
                    enable_vector=raw_vec,
                )
                return _jsonrpc_result(req_id, _mcp_tool_content(res)), sess.session_id, 200

            if tname == "env_read_page":
                eid = self._resolve_episode_id(raw_args, meta_map, sess)
                res = await self._manager.read_record_page_episode(eid, raw_args)
                return _jsonrpc_result(req_id, _mcp_tool_content(res)), sess.session_id, 200

            if tname == "env_final_response":
                eid = self._resolve_episode_id(raw_args, meta_map, sess)
                raw_ct = raw_args.get("content_text", "")
                if not isinstance(raw_ct, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "content_text must be a string")
                action: dict[str, Any] = {
                    "proposal_kind": "final_response",
                    "content_text": raw_ct,
                }
                if "token_ids" in raw_args:
                    action["token_ids"] = raw_args["token_ids"]
                if "logprobs" in raw_args:
                    action["logprobs"] = raw_args["logprobs"]
                res = await self._manager.step(eid, action)
                is_err = res.get("infra_error") is not None
                return (
                    _jsonrpc_result(req_id, _mcp_tool_content(res, is_error=is_err)),
                    sess.session_id,
                    200,
                )

            if tname == "env_wait":
                eid = self._resolve_episode_id(raw_args, meta_map, sess)
                raw_ct = raw_args.get("content_text", "")
                if not isinstance(raw_ct, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "content_text must be a string")
                action = {
                    "proposal_kind": "wait",
                    "wait_reason": raw_args.get("wait_reason"),
                    "content_text": raw_ct,
                }
                if "token_ids" in raw_args:
                    action["token_ids"] = raw_args["token_ids"]
                if "logprobs" in raw_args:
                    action["logprobs"] = raw_args["logprobs"]
                res = await self._manager.step(eid, action)
                is_err = res.get("infra_error") is not None
                return (
                    _jsonrpc_result(req_id, _mcp_tool_content(res, is_error=is_err)),
                    sess.session_id,
                    200,
                )

            # DomainPack canonical/exposed tool call routed through EnvSession.step()
            eid = self._resolve_episode_id(raw_args, meta_map, sess)
            clean_args = {
                k: v for k, v in raw_args.items() if k not in ("_episode_id", "episode_id")
            }
            action = {
                "proposal_kind": "tool_call",
                "tool_name": tname,
                "arguments": clean_args,
            }
            if "token_ids" in meta_map:
                action["token_ids"] = meta_map["token_ids"]
            if "logprobs" in meta_map:
                action["logprobs"] = meta_map["logprobs"]
            res = await self._manager.step(eid, action)
            receipt = res.get("receipt")
            is_err = res.get("infra_error") is not None or (
                isinstance(receipt, Mapping) and receipt.get("status") == "rejected"
            )
            return (
                _jsonrpc_result(req_id, _mcp_tool_content(res, is_error=is_err)),
                sess.session_id,
                200,
            )
        except SplitProtectionError as exc:
            return (
                _jsonrpc_error(
                    req_id, MCP_ERR_SPLIT_PROTECTION, str(exc), data=exc.to_error_dict()
                ),
                sess.session_id,
                403,
            )
        except GymProtocolError as exc:
            return (
                _jsonrpc_error(
                    req_id, _map_gym_error_to_jsonrpc(exc), str(exc), data=exc.to_error_dict()
                ),
                sess.session_id,
                exc.status_code if exc.status_code in (400, 403, 404, 409, 429, 503) else 200,
            )
        except (ValueError, TypeError) as exc:
            return (
                _jsonrpc_error(
                    req_id,
                    JSONRPC_INVALID_PARAMS,
                    str(exc),
                    data={"error_code": "INVALID_REQUEST", "status_code": 400},
                ),
                sess.session_id,
                400,
            )
        except Exception as exc:
            return (
                _jsonrpc_error(
                    req_id,
                    JSONRPC_INTERNAL_ERROR,
                    f"{type(exc).__name__}: {exc}",
                    data={"error_code": "INTERNAL_ERROR", "status_code": 500},
                ),
                sess.session_id,
                500,
            )

    @staticmethod
    def _resolve_episode_id(
        raw_args: Mapping[str, Any],
        meta: Mapping[str, Any],
        sess: _MCPSessionState,
    ) -> str:
        eid_raw = (
            raw_args.get("episode_id")
            or raw_args.get("_episode_id")
            or meta.get("episode_id")
            or sess.current_episode_id
        )
        if not isinstance(eid_raw, str) or not eid_raw.strip():
            raise GymProtocolError(
                400,
                "INVALID_REQUEST",
                "No active episode_id bound to this MCP session; call env_reset first.",
            )
        return eid_raw.strip()

    async def handle_http(self, req: HTTPRequest) -> HTTPResponse:
        """Streamable HTTP handler (``POST /mcp`` & ``DELETE /mcp``)."""
        sid = req.headers.get("mcp-session-id")
        if req.method == "DELETE":
            if not sid or not sid.strip():
                return HTTPResponse.json(
                    400,
                    _jsonrpc_error(
                        None,
                        JSONRPC_INVALID_REQUEST,
                        "DELETE /mcp requires MCP-Session-Id header",
                        data={"error_code": "MCP_SESSION_REQUIRED", "status_code": 400},
                    ),
                )
            existed = await self.close_mcp_session(sid.strip())
            if not existed:
                return HTTPResponse.json(
                    404,
                    _jsonrpc_error(
                        None,
                        MCP_ERR_NOT_FOUND,
                        f"Unknown or already deleted MCP-Session-Id {sid!r}",
                        data={"error_code": "MCP_SESSION_NOT_FOUND", "status_code": 404},
                    ),
                )
            return HTTPResponse.empty(204)

        if req.method != "POST":
            return HTTPResponse.json(
                405,
                _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, f"Method {req.method} not allowed"),
            )
        try:
            raw_msg = strict_json_loads(req.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return HTTPResponse.json(
                400,
                _jsonrpc_error(
                    None,
                    JSONRPC_PARSE_ERROR,
                    f"Invalid JSON: {exc}",
                    data={"error_code": "INVALID_JSON", "status_code": 400},
                ),
            )

        resp_obj, bound_sid, http_status = await self.handle_jsonrpc_message(
            raw_msg, session_id=sid, transport="http"
        )
        out_headers: dict[str, str] = {"MCP-Protocol-Version": MCP_PROTOCOL_VERSION}
        if bound_sid:
            out_headers["MCP-Session-Id"] = bound_sid
        if resp_obj is None:
            return HTTPResponse.empty(202, headers=out_headers)
        return HTTPResponse.json(http_status, resp_obj, headers=out_headers)

    async def serve_stdio(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        session_id: str | None = None,
    ) -> None:
        """Serve newline-delimited JSON-RPC 2.0 MCP over async ``reader`` / ``writer`` streams."""
        sid = session_id or f"mcp-stdio-{uuid.uuid4().hex[:12]}"
        try:
            while True:
                raw_line = await reader.readline()
                if not raw_line:
                    return
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = strict_json_loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    err = _jsonrpc_error(
                        None,
                        JSONRPC_PARSE_ERROR,
                        f"Invalid JSON: {exc}",
                        data={"error_code": "INVALID_JSON", "status_code": 400},
                    )
                    writer.write((json.dumps(err, allow_nan=False) + "\n").encode("utf-8"))
                    await writer.drain()
                    continue
                try:
                    resp_obj, sid, _code = await self.handle_jsonrpc_message(
                        msg, session_id=sid, transport="stdio"
                    )
                except Exception as exc:
                    req_id = msg.get("id") if isinstance(msg, Mapping) else None
                    resp_obj = _jsonrpc_error(
                        req_id,
                        JSONRPC_INTERNAL_ERROR,
                        f"{type(exc).__name__}: {exc}",
                        data={"error_code": "INTERNAL_ERROR", "status_code": 500},
                    )
                if resp_obj is not None:
                    writer.write(
                        (
                            json.dumps(
                                resp_obj,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                allow_nan=False,
                            )
                            + "\n"
                        ).encode("utf-8")
                    )
                    await writer.drain()
        finally:
            await self.close_mcp_session(sid)


__all__ = [
    "MCP_ERR_CAPACITY",
    "MCP_ERR_EPISODE_STATE",
    "MCP_ERR_INFRA",
    "MCP_ERR_NOT_FOUND",
    "MCP_ERR_SPLIT_PROTECTION",
    "MCP_ERR_UNSUPPORTED_STEP_MODE",
    "MCP_PROTOCOL_VERSION",
    "AsyncMCPClient",
    "MCPClientError",
    "MCPToolGateway",
]
