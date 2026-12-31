"""Zero-dependency pure-stdlib async OpenEnv & MCP 2025-06-18 clients (TC-P2).

Extracted from ``openenv_server.py`` and ``mcp_gateway.py`` to keep every server module
crisp and comfortably below the 800-line hygiene limit while preserving 100% re-export
compatibility.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlencode

from pgcompany.env_adapters._http_ws_transport import (
    WSConnection,
    http_json_request,
    strict_json_loads,
    ws_connect,
)
from pgcompany.env_adapters.split_firewall import ManifestFramework

_MCP_PROTOCOL_VERSION = "2025-06-18"
_JSONRPC_INTERNAL_ERROR = -32603
_MCP_ERR_INFRA = -32053


class OpenEnvClientError(RuntimeError):
    """Typed client error raised when OpenEnv server returns non-2xx or WS error frame."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.payload = payload or {}
        super().__init__(f"[{status_code} {error_code}] {message}")


class AsyncOpenEnvWSSession:
    """Persistent WebSocket client session returned by ``AsyncOpenEnvClient.connect_ws()``."""

    def __init__(self, ws: WSConnection) -> None:
        self._ws = ws
        self._seq = 0

    async def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._seq += 1
        req = {"request_id": f"req-{self._seq}", **payload}
        await self._ws.send_json(req)
        resp = await self._ws.recv_json()
        if not isinstance(resp, dict):
            raise OpenEnvClientError(503, "CONNECTION_CLOSED", "WebSocket closed unexpectedly")
        if resp.get("type") == "error":
            raise OpenEnvClientError(
                int(resp.get("status_code", 400)),
                str(resp.get("error_code", "ERROR")),
                str(resp.get("message", "OpenEnv WebSocket error")),
                resp,
            )
        return resp

    async def reset(self, **kwargs: Any) -> dict[str, Any]:
        return await self._rpc({"type": "reset", **kwargs})

    async def step(
        self, action: Mapping[str, Any], *, episode_id: str | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "step", "action": dict(action)}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        return await self._rpc(payload)

    async def verify(
        self, *, episode_id: str | None = None, task_id: str | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "verify"}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        if task_id is not None:
            payload["task_id"] = task_id
        return await self._rpc(payload)

    async def state(self, *, episode_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "state"}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        return await self._rpc(payload)

    async def search(
        self, query_text: str, *, episode_id: str | None = None, limit: int = 10
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "search", "query_text": query_text, "limit": limit}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        return await self._rpc(payload)

    async def read_page(
        self,
        entity_id: str,
        *,
        episode_id: str | None = None,
        char_start: int | None = None,
        char_end: int | None = None,
        search_term: str | None = None,
        page_chars: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "read_page", "entity_id": entity_id}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        if char_start is not None:
            payload["char_start"] = char_start
        if char_end is not None:
            payload["char_end"] = char_end
        if search_term is not None:
            payload["search_term"] = search_term
        if page_chars is not None:
            payload["page_chars"] = page_chars
        return await self._rpc(payload)

    async def list_records(
        self,
        *,
        episode_id: str | None = None,
        entity_type: str | None = None,
        status: str | None = None,
        parent_entity_id: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "list_records"}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        if entity_type is not None:
            payload["entity_type"] = entity_type
        if status is not None:
            payload["status"] = status
        if parent_entity_id is not None:
            payload["parent_entity_id"] = parent_entity_id
        if limit is not None:
            payload["limit"] = limit
        if offset is not None:
            payload["offset"] = offset
        return await self._rpc(payload)

    async def list_obligations(
        self,
        *,
        episode_id: str | None = None,
        state: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "list_obligations"}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        if state is not None:
            payload["state"] = state
        if limit is not None:
            payload["limit"] = limit
        return await self._rpc(payload)

    async def lookup_directory(
        self,
        *,
        episode_id: str | None = None,
        group_id: str | None = None,
        role_query: str | None = None,
        include_inactive: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "lookup_directory"}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        if group_id is not None:
            payload["group_id"] = group_id
        if role_query is not None:
            payload["role_query"] = role_query
        if include_inactive is not None:
            payload["include_inactive"] = include_inactive
        return await self._rpc(payload)

    async def close(self, *, episode_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": "close"}
        if episode_id is not None:
            payload["episode_id"] = episode_id
        return await self._rpc(payload)

    async def disconnect(self) -> None:
        await self._ws.close()

    async def __aenter__(self) -> AsyncOpenEnvWSSession:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.disconnect()


class AsyncOpenEnvClient:
    """Zero-dependency standard OpenEnv async client (HTTP/1.1 + WebSocket)."""

    def __init__(self, host: str, port: int, *, timeout: float = 30.0) -> None:
        self._host = host
        self._port = port
        self._timeout = timeout

    async def _req(self, method: str, path: str, body: Any | None = None) -> dict[str, Any]:
        status, _hdrs, data = await http_json_request(
            self._host, self._port, method, path, body=body, timeout=self._timeout
        )
        if status >= 400:
            err_dict = data if isinstance(data, dict) else {}
            raise OpenEnvClientError(
                status,
                str(err_dict.get("error_code", "HTTP_ERROR")),
                str(err_dict.get("message", f"HTTP {status}")),
                err_dict,
            )
        return data if isinstance(data, dict) else {"data": data}

    async def health(self) -> dict[str, Any]:
        return await self._req("GET", "/health")

    async def schema(self) -> dict[str, Any]:
        return await self._req("GET", "/schema")

    async def list_tasks(self) -> dict[str, Any]:
        return await self._req("GET", "/tasks")

    async def pareto(self) -> dict[str, Any]:
        return await self._req("GET", "/pareto")

    async def reset(self, **kwargs: Any) -> dict[str, Any]:
        return await self._req("POST", "/reset", kwargs)

    async def batch_reset(self, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return await self._req("POST", "/reset/batch", {"items": [dict(i) for i in items]})

    async def step(self, episode_id: str, action: Mapping[str, Any]) -> dict[str, Any]:
        return await self._req("POST", "/step", {"episode_id": episode_id, "action": dict(action)})

    async def verify(self, episode_id: str, *, task_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id}
        if task_id is not None:
            payload["task_id"] = task_id
        return await self._req("POST", "/verify", payload)

    async def state(self, episode_id: str | None = None) -> dict[str, Any]:
        qs = f"?{urlencode({'episode_id': episode_id})}" if episode_id is not None else ""
        return await self._req("GET", f"/state{qs}")

    async def close(self, episode_id: str) -> dict[str, Any]:
        return await self._req("POST", "/close", {"episode_id": episode_id})

    async def search(
        self,
        episode_id: str,
        query_text: str,
        *,
        limit: int = 10,
        enable_vector: bool = False,
    ) -> dict[str, Any]:
        return await self._req(
            "POST",
            "/search",
            {
                "episode_id": episode_id,
                "query_text": query_text,
                "limit": limit,
                "enable_vector": enable_vector,
            },
        )

    async def read_page(
        self,
        episode_id: str,
        entity_id: str,
        *,
        char_start: int | None = None,
        char_end: int | None = None,
        search_term: str | None = None,
        page_chars: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id, "entity_id": entity_id}
        if char_start is not None:
            payload["char_start"] = char_start
        if char_end is not None:
            payload["char_end"] = char_end
        if search_term is not None:
            payload["search_term"] = search_term
        if page_chars is not None:
            payload["page_chars"] = page_chars
        return await self._req("POST", "/read_page", payload)

    async def list_records(
        self,
        episode_id: str,
        *,
        entity_type: str | None = None,
        status: str | None = None,
        parent_entity_id: str | None = None,
        limit: int | None = None,
        offset: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id}
        if entity_type is not None:
            payload["entity_type"] = entity_type
        if status is not None:
            payload["status"] = status
        if parent_entity_id is not None:
            payload["parent_entity_id"] = parent_entity_id
        if limit is not None:
            payload["limit"] = limit
        if offset is not None:
            payload["offset"] = offset
        return await self._req("POST", "/list_records", payload)

    async def list_obligations(
        self,
        episode_id: str,
        *,
        state: str | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id}
        if state is not None:
            payload["state"] = state
        if limit is not None:
            payload["limit"] = limit
        return await self._req("POST", "/list_obligations", payload)

    async def lookup_directory(
        self,
        episode_id: str,
        *,
        group_id: str | None = None,
        role_query: str | None = None,
        include_inactive: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id}
        if group_id is not None:
            payload["group_id"] = group_id
        if role_query is not None:
            payload["role_query"] = role_query
        if include_inactive is not None:
            payload["include_inactive"] = include_inactive
        return await self._req("POST", "/lookup_directory", payload)

    async def manifest(
        self,
        *,
        task_ids: Sequence[str] | None = None,
        framework: ManifestFramework = "generic",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"framework": framework}
        if task_ids is not None:
            payload["task_ids"] = list(task_ids)
        return await self._req("POST", "/manifest", payload)

    async def connect_ws(self, path: str = "/ws") -> AsyncOpenEnvWSSession:
        ws = await ws_connect(self._host, self._port, path=path, timeout=self._timeout)
        return AsyncOpenEnvWSSession(ws)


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
            hdrs: dict[str, str] = {"MCP-Protocol-Version": _MCP_PROTOCOL_VERSION}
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
            if notification and status < 400:
                return {}
            if not isinstance(data, dict):
                raise MCPClientError(
                    _JSONRPC_INTERNAL_ERROR,
                    "INVALID_RESPONSE",
                    f"HTTP {status}",
                    http_status=status,
                )
            if "error" in data:
                err = data["error"]
                edata = err.get("data") if isinstance(err.get("data"), dict) else {}
                raise MCPClientError(
                    int(err.get("code", _JSONRPC_INTERNAL_ERROR)),
                    str(edata.get("error_code", "MCP_ERROR")),
                    str(err.get("message", "MCP error")),
                    data=edata,
                    http_status=status,
                )
            res = data.get("result")
            return dict(res) if isinstance(res, dict) else {}

        if self._reader is None or self._writer is None:
            raise MCPClientError(
                _JSONRPC_INTERNAL_ERROR,
                "UNCONFIGURED_CLIENT",
                "AsyncMCPClient requires either HTTP (host, port) or stdio (reader, writer)",
            )
        self._writer.write((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
        await self._writer.drain()
        if notification:
            return {}
        line = await asyncio.wait_for(self._reader.readline(), timeout=self._timeout)
        if not line:
            raise MCPClientError(_MCP_ERR_INFRA, "EOF", "MCP stdio stream closed")
        data = strict_json_loads(line.decode("utf-8"))
        if "error" in data:
            err = data["error"]
            edata = err.get("data") if isinstance(err.get("data"), dict) else {}
            raise MCPClientError(
                int(err.get("code", _JSONRPC_INTERNAL_ERROR)),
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
                "protocolVersion": _MCP_PROTOCOL_VERSION,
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
    "AsyncMCPClient",
    "AsyncOpenEnvClient",
    "AsyncOpenEnvWSSession",
    "MCPClientError",
    "OpenEnvClientError",
]
