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
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pgcompany.env_adapters._episode_manager import (
    AsyncRLVREpisodeManager,
    GymProtocolError,
    serialize_tool_spec,
)
from pgcompany.env_adapters._http_ws_transport import (
    HTTPRequest,
    HTTPResponse,
    http_json_request,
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
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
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


class MCPToolGateway:
    """MCP ``2025-06-18`` JSON-RPC 2.0 gateway wrapping ``AsyncRLVREpisodeManager``."""

    def __init__(self, manager: AsyncRLVREpisodeManager) -> None:
        self._manager = manager
        self._sessions: dict[str, _MCPSessionState] = {}
        self._sessions_lock = asyncio.Lock()

    async def _get_or_create_session(self, session_id: str | None) -> _MCPSessionState:
        async with self._sessions_lock:
            if session_id and session_id in self._sessions:
                return self._sessions[session_id]
            sid = session_id or f"mcp-{uuid.uuid4().hex[:16]}"
            st = _MCPSessionState(session_id=sid)
            self._sessions[sid] = st
            return st

    async def close_mcp_session(self, session_id: str) -> int:
        """Close an MCP session and release any unclosed episodes it opened."""
        async with self._sessions_lock:
            st = self._sessions.pop(session_id, None)
        if st is None:
            return 0
        closed = 0
        for eid in list(st.owned_episodes):
            with contextlib.suppress(Exception):
                await self._manager.close(eid, reason="client_close", truncate_if_slot_idle=True)
                closed += 1
        return closed

    async def handle_jsonrpc_message(
        self,
        raw_msg: Any,
        *,
        session_id: str | None = None,
    ) -> tuple[dict[str, Any] | None, str, int]:
        """Dispatch one JSON-RPC 2.0 message -> ``(response_or_None, session_id, http_code)``."""
        if not isinstance(raw_msg, Mapping):
            return (
                _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "JSON-RPC message must be an object"),
                session_id or "",
                400,
            )
        if raw_msg.get("jsonrpc") != "2.0":
            return (
                _jsonrpc_error(
                    raw_msg.get("id"),
                    JSONRPC_INVALID_REQUEST,
                    "Only JSON-RPC 2.0 is supported",
                ),
                session_id or "",
                400,
            )

        method = raw_msg.get("method")
        if not isinstance(method, str) or not method:
            return (
                _jsonrpc_error(raw_msg.get("id"), JSONRPC_INVALID_REQUEST, "Missing method"),
                session_id or "",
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
                session_id or "",
                400,
            )

        sess = await self._get_or_create_session(session_id)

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
                res = await self._manager.state(str(eid_raw) if eid_raw is not None else None)
                return _jsonrpc_result(req_id, _mcp_tool_content(res)), sess.session_id, 200

            if tname == "env_verify":
                eid = self._resolve_episode_id(raw_args, meta_map, sess)
                tid = raw_args.get("task_id")
                res = await self._manager.verify(eid, task_id=str(tid) if tid is not None else None)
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
                res = await self._manager.search_episode(
                    eid,
                    query_text=str(raw_args.get("query_text", "")),
                    limit=int(raw_args.get("limit", 10)),
                    enable_vector=bool(raw_args.get("enable_vector", False)),
                )
                return _jsonrpc_result(req_id, _mcp_tool_content(res)), sess.session_id, 200

            if tname == "env_final_response":
                eid = self._resolve_episode_id(raw_args, meta_map, sess)
                action: dict[str, Any] = {
                    "proposal_kind": "final_response",
                    "content_text": str(raw_args.get("content_text", "")),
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
                action = {
                    "proposal_kind": "wait",
                    "wait_reason": raw_args.get("wait_reason"),
                    "content_text": str(raw_args.get("content_text", "")),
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
            clean_args = {k: v for k, v in raw_args.items() if k != "_episode_id"}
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
        except ValueError as exc:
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
            if sid:
                await self.close_mcp_session(sid)
            return HTTPResponse.empty(204)

        if req.method != "POST":
            return HTTPResponse.json(
                405,
                _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, f"Method {req.method} not allowed"),
            )
        try:
            raw_msg = json.loads(req.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return HTTPResponse.json(
                400, _jsonrpc_error(None, JSONRPC_PARSE_ERROR, f"Invalid JSON: {exc}")
            )

        resp_obj, bound_sid, http_status = await self.handle_jsonrpc_message(
            raw_msg, session_id=sid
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
                    msg = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    err = _jsonrpc_error(None, JSONRPC_PARSE_ERROR, f"Invalid JSON: {exc}")
                    writer.write((json.dumps(err) + "\n").encode("utf-8"))
                    await writer.drain()
                    continue
                resp_obj, sid, _code = await self.handle_jsonrpc_message(msg, session_id=sid)
                if resp_obj is not None:
                    writer.write(
                        (
                            json.dumps(resp_obj, ensure_ascii=False, separators=(",", ":")) + "\n"
                        ).encode("utf-8")
                    )
                    await writer.drain()
        finally:
            await self.close_mcp_session(sid)


class MCPClientError(RuntimeError):
    """Typed JSON-RPC 2.0 / MCP client error."""

    def __init__(
        self,
        code: int,
        error_code: str,
        message: str,
        *,
        data: dict[str, Any] | None = None,
        http_status: int | None = None,
    ) -> None:
        self.code = code
        self.error_code = error_code
        self.data = data or {}
        self.http_status = http_status
        super().__init__(f"[MCP {code} {error_code}] {message}")


class AsyncMCPClient:
    """Zero-dependency MCP ``2025-06-18`` JSON-RPC 2.0 client (Streamable HTTP or stdio)."""

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        path: str = "/mcp",
        stdio_reader: asyncio.StreamReader | None = None,
        stdio_writer: asyncio.StreamWriter | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._host = host
        self._port = port
        self._path = path
        self._reader = stdio_reader
        self._writer = stdio_writer
        self._timeout = timeout
        self._session_id: str | None = None
        self._req_seq = 0

    @classmethod
    def http(
        cls, host: str, port: int, *, path: str = "/mcp", timeout: float = 30.0
    ) -> AsyncMCPClient:
        return cls(host=host, port=port, path=path, timeout=timeout)

    @classmethod
    def stdio(
        cls,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        timeout: float = 30.0,
    ) -> AsyncMCPClient:
        return cls(stdio_reader=reader, stdio_writer=writer, timeout=timeout)

    @property
    def session_id(self) -> str | None:
        return self._session_id

    async def _rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        notification: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notification:
            self._req_seq += 1
            payload["id"] = self._req_seq
        if params is not None:
            payload["params"] = params

        if self._host is not None and self._port is not None:
            hdrs: dict[str, str] = {"MCP-Protocol-Version": MCP_PROTOCOL_VERSION}
            if self._session_id is not None:
                hdrs["MCP-Session-Id"] = self._session_id
            status, resp_hdrs, data = await http_json_request(
                self._host,
                self._port,
                "POST",
                self._path,
                body=payload,
                headers=hdrs,
                timeout=self._timeout,
            )
            if "mcp-session-id" in resp_hdrs:
                self._session_id = resp_hdrs["mcp-session-id"]
            if notification:
                return {}
            if not isinstance(data, dict):
                raise MCPClientError(
                    JSONRPC_INTERNAL_ERROR, "INVALID_RESPONSE", f"HTTP {status}", http_status=status
                )
            if "error" in data:
                err = data["error"]
                edata = err.get("data") if isinstance(err.get("data"), dict) else {}
                raise MCPClientError(
                    int(err.get("code", JSONRPC_INTERNAL_ERROR)),
                    str(edata.get("error_code", "MCP_ERROR")),
                    str(err.get("message", "MCP error")),
                    data=edata,
                    http_status=status,
                )
            res = data.get("result")
            return dict(res) if isinstance(res, dict) else {}

        if self._reader is None or self._writer is None:
            raise MCPClientError(
                JSONRPC_INTERNAL_ERROR,
                "UNCONFIGURED_CLIENT",
                "AsyncMCPClient requires either HTTP (host, port) or stdio (reader, writer)",
            )
        self._writer.write((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
        await self._writer.drain()
        if notification:
            return {}
        line = await asyncio.wait_for(self._reader.readline(), timeout=self._timeout)
        if not line:
            raise MCPClientError(MCP_ERR_INFRA, "EOF", "MCP stdio stream closed")
        data = json.loads(line.decode("utf-8"))
        if "error" in data:
            err = data["error"]
            edata = err.get("data") if isinstance(err.get("data"), dict) else {}
            raise MCPClientError(
                int(err.get("code", JSONRPC_INTERNAL_ERROR)),
                str(edata.get("error_code", "MCP_ERROR")),
                str(err.get("message", "MCP error")),
                data=edata,
            )
        res = data.get("result")
        return dict(res) if isinstance(res, dict) else {}

    async def initialize(self, *, client_name: str = "pgcompany-test-client") -> dict[str, Any]:
        res = await self._rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": "0.1.0"},
            },
        )
        await self._rpc("notifications/initialized", {}, notification=True)
        return res

    async def ping(self) -> dict[str, Any]:
        return await self._rpc("ping", {})

    async def list_tools(self, *, episode_id: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if episode_id is not None:
            params["episode_id"] = episode_id
        res = await self._rpc("tools/list", params)
        raw_tools = res.get("tools", [])
        return [dict(t) for t in raw_tools if isinstance(t, Mapping)]

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name, "arguments": dict(arguments or {})}
        if meta is not None:
            params["_meta"] = dict(meta)
        return await self._rpc("tools/call", params)

    async def close_session(self) -> None:
        if self._host is not None and self._port is not None and self._session_id is not None:
            await http_json_request(
                self._host,
                self._port,
                "DELETE",
                self._path,
                headers={"MCP-Session-Id": self._session_id},
                timeout=self._timeout,
            )
            self._session_id = None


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
