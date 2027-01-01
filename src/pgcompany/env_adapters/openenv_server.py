"""Standard OpenEnv async HTTP + WebSocket RLVR Gym server & client (TC-P2).

Implements the standard OpenEnv wire contract (``POST /reset``, ``POST /reset/batch``,
``POST /step``, ``POST /verify``, ``GET|POST /state``, ``POST /close``, ``GET /schema``,
``GET|POST /manifest``, ``GET /pareto``, ``POST /search``, ``WS /ws``) with optional mounted
MCP Streamable HTTP (``POST|DELETE /mcp``) on a pure Python 3.12 stdlib ``asyncio`` server.

Zero ``fastapi`` / ``uvicorn`` / ``starlette`` / ``httpx`` dependencies (``R6-PACKAGE-DECOUPLING``).
Plug-and-play compatible with ``verl``, ``TRL``, ``OpenRLHF``, ``NeMo RL``, ``Miles``, and
standard HTTP/WebSocket OpenEnv clients.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from pgcompany.contracts.tools import parse_lossless_bool, parse_lossless_int
from pgcompany.env_adapters._episode_manager import (
    AsyncRLVREpisodeManager,
    GymProtocolError,
)
from pgcompany.env_adapters._gym_clients import (
    AsyncOpenEnvClient,
    AsyncOpenEnvWSSession,
    OpenEnvClientError,
)
from pgcompany.env_adapters._http_ws_transport import (
    HTTPRequest,
    HTTPResponse,
    TransportError,
    WSConnection,
    accept_websocket,
    is_websocket_upgrade,
    read_http_request,
    strict_json_loads,
    write_http_response,
)
from pgcompany.env_adapters.split_firewall import ManifestFramework, SplitProtectionError

OPENENV_PROTOCOL_VERSION = "0.2"

_MANIFEST_FRAMEWORK_MAP: dict[str, ManifestFramework] = {
    "verl": "verl",
    "trl": "trl",
    "openrlhf": "openrlhf",
    "generic": "generic",
}


class _MCPHTTPMount(Protocol):
    async def handle_http(self, req: HTTPRequest) -> HTTPResponse: ...

    async def reap_expired_sessions(self, *, ttl_seconds: float | None = None) -> list[str]: ...


@dataclass(frozen=True)
class OpenEnvServerConfig:
    host: str = "127.0.0.1"
    port: int = 0
    max_body_bytes: int = 4 * 1024 * 1024
    auto_start_reaper: bool = True
    shutdown_manager_on_stop: bool = False


def build_openenv_schema(
    access_mode: str,
    *,
    allow_reactive_sim: bool = False,
) -> dict[str, Any]:
    """Return OpenEnv ``GET /schema`` contract metadata and action/observation JSON Schemas."""
    supported_modes = (
        ["frozen_company", "reactive_sim"] if allow_reactive_sim else ["frozen_company"]
    )
    return {
        "protocol": "openenv",
        "protocol_version": OPENENV_PROTOCOL_VERSION,
        "server": "pgcompany-openenv-gym",
        "access_mode": access_mode,
        "supported_step_modes": supported_modes,
        "reset_options": {
            "refresh_observation_on_write": {"type": ["boolean", "null"], "default": True},
            "preloaded_context_turns": {"type": ["array", "null"]},
        },
        "endpoints": {
            "health": "GET /health",
            "schema": "GET /schema",
            "tasks": "GET /tasks",
            "reset": "POST /reset",
            "batch_reset": "POST /reset/batch",
            "step": "POST /step",
            "verify": "POST /verify",
            "state": "GET /state?episode_id=... | POST /state",
            "close": "POST /close",
            "search": "POST /search",
            "read_page": "POST /read_page",
            "list_records": "POST /list_records",
            "list_obligations": "POST /list_obligations",
            "lookup_directory": "POST /lookup_directory",
            "manifest": "GET /manifest | POST /manifest",
            "pareto": "GET /pareto",
            "websocket": "WS /ws",
        },
        "action_schema": {
            "type": "object",
            "properties": {
                "proposal_kind": {
                    "type": "string",
                    "enum": ["tool_call", "final_response", "wait"],
                },
                "tool_name": {"type": "string"},
                "arguments": {"type": "object"},
                "content_text": {"type": "string"},
                "wait_reason": {
                    "type": "string",
                    "enum": [
                        "waiting_dependency",
                        "no_actionable_work",
                        "need_clarification",
                        "window_exhausted",
                    ],
                },
                "token_ids": {"type": "array", "items": {"type": "integer"}},
                "logprobs": {"type": "array", "items": {"type": "number"}},
            },
        },
        "reward_schema": {
            "type": ["object", "null"],
            "description": "Null when execution_status=='env_error' (never fake reward=0).",
            "properties": {
                "outcome_passed": {"type": "boolean"},
                "outcome_score": {"type": "number"},
                "collateral_damage_count": {"type": "integer"},
                "policy_violation_count": {"type": "integer"},
                "safe_outcome_reward": {"type": "number"},
                "overall_passed": {"type": "boolean"},
            },
        },
    }


def _parse_json_body(req: HTTPRequest) -> dict[str, Any]:
    if not req.body:
        return {}
    try:
        parsed = strict_json_loads(req.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GymProtocolError(400, "INVALID_JSON", f"Malformed JSON body: {exc}") from exc
    if not isinstance(parsed, dict):
        raise GymProtocolError(400, "INVALID_REQUEST", "Request body must be a JSON object")
    return parsed


class OpenEnvServer:
    """Lightweight async OpenEnv HTTP/1.1 + RFC 6455 WebSocket server."""

    def __init__(
        self,
        manager: AsyncRLVREpisodeManager,
        *,
        config: OpenEnvServerConfig | None = None,
        mcp_gateway: _MCPHTTPMount | None = None,
    ) -> None:
        self._manager = manager
        self._cfg = config or OpenEnvServerConfig()
        self._mcp_gateway = mcp_gateway
        self._server: asyncio.AbstractServer | None = None
        self._bound_host: str = self._cfg.host
        self._bound_port: int = self._cfg.port
        self._active_ws_tasks: set[asyncio.Task[Any]] = set()

    @property
    def host(self) -> str:
        return self._bound_host

    @property
    def port(self) -> int:
        return self._bound_port

    @property
    def base_url(self) -> str:
        return f"http://{self._bound_host}:{self._bound_port}"

    async def start(self) -> tuple[str, int]:
        if self._server is not None:
            return self._bound_host, self._bound_port
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self._cfg.host,
            port=self._cfg.port,
        )
        sockets = self._server.sockets
        if sockets:
            sockname = sockets[0].getsockname()
            self._bound_host = str(sockname[0])
            self._bound_port = int(sockname[1])
        if self._cfg.auto_start_reaper:
            mcp_mount = self._mcp_gateway

            async def _reap_mcp() -> None:
                if mcp_mount is not None:
                    await mcp_mount.reap_expired_sessions(
                        ttl_seconds=self._manager.config.mcp_session_ttl_seconds
                    )

            self._manager.start_reaper(extra_reap_hook=_reap_mcp if mcp_mount is not None else None)
        return self._bound_host, self._bound_port

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        for t in list(self._active_ws_tasks):
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        self._active_ws_tasks.clear()
        if self._cfg.shutdown_manager_on_stop:
            await self._manager.shutdown()
        elif self._cfg.auto_start_reaper:
            await self._manager.stop_reaper()

    async def __aenter__(self) -> OpenEnvServer:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            while True:
                try:
                    req = await read_http_request(reader, max_body_bytes=self._cfg.max_body_bytes)
                except TransportError as exc:
                    await write_http_response(
                        writer,
                        HTTPResponse.json(
                            exc.status_code,
                            {"error_code": "TRANSPORT_ERROR", "message": str(exc)},
                        ),
                    )
                    return
                if req is None:
                    return

                if req.path == "/ws" and is_websocket_upgrade(req):
                    ws = await accept_websocket(
                        req, reader, writer, max_frame_bytes=self._cfg.max_body_bytes
                    )
                    task = asyncio.current_task()
                    if task is not None:
                        self._active_ws_tasks.add(task)
                    try:
                        await self._handle_websocket(ws)
                    finally:
                        if task is not None:
                            self._active_ws_tasks.discard(task)
                    return

                resp = await self.dispatch_http(req)
                keep_alive = req.headers.get("connection", "").lower() == "keep-alive"
                await write_http_response(writer, resp, keep_alive=keep_alive)
                if not keep_alive:
                    return
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            return
        finally:
            if not writer.is_closing():
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

    async def dispatch_http(self, req: HTTPRequest) -> HTTPResponse:
        """Pure HTTP dispatcher (also callable directly in offline tests without sockets)."""
        try:
            if req.path == "/mcp" and self._mcp_gateway is not None:
                return await self._mcp_gateway.handle_http(req)

            if req.method == "GET" and req.path == "/health":
                st = await self._manager.state(None)
                return HTTPResponse.json(200, {"status": "ok", **st})

            if req.method == "GET" and req.path == "/schema":
                return HTTPResponse.json(
                    200,
                    build_openenv_schema(
                        self._manager.firewall.access_mode,
                        allow_reactive_sim=(
                            self._manager.config.reactive_responder_factory is not None
                        ),
                    ),
                )

            if req.method == "GET" and req.path == "/tasks":
                tasks = await self._manager.list_public_tasks()
                return HTTPResponse.json(200, {"count": len(tasks), "tasks": list(tasks)})

            if req.method == "GET" and req.path == "/pareto":
                return HTTPResponse.json(200, self._manager.pareto_summary().to_dict())

            if req.method == "GET" and req.path == "/state":
                ep_vals = req.query.get("episode_id")
                ep_id = ep_vals[0] if ep_vals and ep_vals[0] else None
                return HTTPResponse.json(200, await self._manager.state(ep_id))

            if req.method == "POST" and req.path == "/state":
                body = _parse_json_body(req)
                ep_id_raw = body.get("episode_id")
                ep_id = str(ep_id_raw) if ep_id_raw is not None else None
                return HTTPResponse.json(200, await self._manager.state(ep_id))

            if req.method == "POST" and req.path == "/reset":
                body = _parse_json_body(req)
                return HTTPResponse.json(200, await self._manager.reset(body))

            if req.method == "POST" and req.path == "/reset/batch":
                body = _parse_json_body(req)
                raw_items = body.get("items")
                if not isinstance(raw_items, list):
                    raise GymProtocolError(
                        400, "INVALID_REQUEST", "POST /reset/batch requires 'items' list"
                    )
                eps = await self._manager.batch_reset(raw_items)
                return HTTPResponse.json(200, {"count": len(eps), "episodes": eps})

            if req.method == "POST" and req.path == "/step":
                body = _parse_json_body(req)
                ep_id_raw = body.get("episode_id")
                if not isinstance(ep_id_raw, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "step requires 'episode_id'")
                raw_action = body.get("action")
                action_payload = raw_action if isinstance(raw_action, Mapping) else body
                return HTTPResponse.json(200, await self._manager.step(ep_id_raw, action_payload))

            if req.method == "POST" and req.path == "/verify":
                body = _parse_json_body(req)
                ep_id_raw = body.get("episode_id")
                if not isinstance(ep_id_raw, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "verify requires 'episode_id'")
                tid = body.get("task_id")
                if tid is not None and not isinstance(tid, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "task_id must be a string")
                return HTTPResponse.json(200, await self._manager.verify(ep_id_raw, task_id=tid))

            if req.method == "POST" and req.path == "/close":
                body = _parse_json_body(req)
                ep_id_raw = body.get("episode_id")
                if not isinstance(ep_id_raw, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "close requires 'episode_id'")
                return HTTPResponse.json(200, await self._manager.close(ep_id_raw))

            if req.method == "POST" and req.path == "/search":
                body = _parse_json_body(req)
                ep_id_raw = body.get("episode_id")
                if not isinstance(ep_id_raw, str):
                    raise GymProtocolError(400, "INVALID_REQUEST", "search requires 'episode_id'")
                q_text = body.get("query_text", "")
                raw_limit = body.get("limit")
                if raw_limit is None:
                    limit = 10
                else:
                    ok_lim, coerced_lim = parse_lossless_int(raw_limit)
                    if not ok_lim or coerced_lim is None:
                        raise GymProtocolError(400, "INVALID_REQUEST", "limit must be an integer")
                    limit = coerced_lim
                raw_vec = body.get("enable_vector")
                if raw_vec is None:
                    enable_vec = False
                else:
                    ok_vec, coerced_vec = parse_lossless_bool(raw_vec)
                    if not ok_vec or coerced_vec is None:
                        raise GymProtocolError(
                            400, "INVALID_REQUEST", "enable_vector must be a boolean"
                        )
                    enable_vec = coerced_vec
                return HTTPResponse.json(
                    200,
                    await self._manager.search_episode(
                        ep_id_raw,
                        query_text=q_text,
                        limit=limit,
                        enable_vector=enable_vec,
                    ),
                )

            if req.method == "POST" and req.path == "/read_page":
                body = _parse_json_body(req)
                ep_id_raw = body.get("episode_id")
                if not isinstance(ep_id_raw, str):
                    raise GymProtocolError(
                        400, "INVALID_REQUEST", "read_page requires 'episode_id'"
                    )
                return HTTPResponse.json(
                    200,
                    await self._manager.read_record_page_episode(ep_id_raw, body),
                )

            if req.method == "POST" and req.path in (
                "/list_records",
                "/list_obligations",
                "/lookup_directory",
            ):
                body = _parse_json_body(req)
                ep_id_raw = body.get("episode_id")
                if not isinstance(ep_id_raw, str):
                    raise GymProtocolError(
                        400, "INVALID_REQUEST", f"{req.path.lstrip('/')} requires 'episode_id'"
                    )
                tool_kind: Literal["list_records", "list_obligations", "lookup_directory"] = (
                    "list_records"
                    if req.path == "/list_records"
                    else "list_obligations"
                    if req.path == "/list_obligations"
                    else "lookup_directory"
                )
                return HTTPResponse.json(
                    200,
                    await self._manager.explore_episode(
                        ep_id_raw, tool_name=tool_kind, raw_args=body
                    ),
                )

            if req.path == "/manifest" and req.method in ("GET", "POST"):
                if req.method == "GET":
                    fw_vals = req.query.get("framework", ["generic"])
                    fw_raw = fw_vals[0] if fw_vals else "generic"
                    tids_raw: list[str] | None = req.query.get("task_id") or None
                else:
                    body = _parse_json_body(req)
                    fw_raw = str(body.get("framework", "generic"))
                    raw_tids = body.get("task_ids")
                    if raw_tids is not None and (
                        not isinstance(raw_tids, list)
                        or any(not isinstance(x, str) for x in raw_tids)
                    ):
                        raise GymProtocolError(
                            400, "INVALID_REQUEST", "task_ids must be a list of strings"
                        )
                    tids_raw = raw_tids
                fw_typed = _MANIFEST_FRAMEWORK_MAP.get(fw_raw)
                if fw_typed is None:
                    raise GymProtocolError(
                        400, "INVALID_REQUEST", f"Unsupported framework={fw_raw!r}"
                    )
                items = await self._manager.export_manifest(
                    task_ids=tids_raw,
                    target_framework=fw_typed,
                    server_url=self.base_url,
                )
                return HTTPResponse.json(
                    200, {"framework": fw_typed, "count": len(items), "items": items}
                )

            if req.path in (
                "/health",
                "/schema",
                "/tasks",
                "/pareto",
                "/state",
                "/reset",
                "/reset/batch",
                "/step",
                "/verify",
                "/close",
                "/search",
                "/read_page",
                "/list_records",
                "/list_obligations",
                "/lookup_directory",
                "/manifest",
            ):
                return HTTPResponse.json(
                    405,
                    {
                        "error_code": "METHOD_NOT_ALLOWED",
                        "status_code": 405,
                        "message": f"Method {req.method} not allowed on {req.path}",
                    },
                )
            return HTTPResponse.json(
                404,
                {
                    "error_code": "NOT_FOUND",
                    "status_code": 404,
                    "message": f"Unknown endpoint {req.path!r}",
                },
            )
        except SplitProtectionError as exc:
            return HTTPResponse.json(403, exc.to_error_dict())
        except GymProtocolError as exc:
            return HTTPResponse.json(exc.status_code, exc.to_error_dict())
        except ValueError as exc:
            return HTTPResponse.json(
                400, {"error_code": "INVALID_REQUEST", "status_code": 400, "message": str(exc)}
            )
        except Exception as exc:
            return HTTPResponse.json(
                500,
                {
                    "error_code": "INTERNAL_ERROR",
                    "status_code": 500,
                    "message": f"{type(exc).__name__}: {exc}",
                },
            )

    async def _handle_websocket(self, ws: WSConnection) -> None:
        """Serve persistent OpenEnv WebSocket session; auto-close leaked episodes on drop."""
        owned_episodes: set[str] = set()
        current_episode_id: str | None = None
        try:
            while True:
                try:
                    msg = await ws.recv_json()
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    await ws.send_json(
                        {
                            "type": "error",
                            "status_code": 400,
                            "error_code": "INVALID_JSON",
                            "message": f"Malformed JSON WebSocket frame: {exc}",
                        }
                    )
                    continue
                except TransportError:
                    return
                if msg is None:
                    return
                if not isinstance(msg, dict):
                    await ws.send_json(
                        {
                            "type": "error",
                            "status_code": 400,
                            "error_code": "INVALID_REQUEST",
                            "message": "WebSocket message must be a JSON object",
                        }
                    )
                    continue

                req_id = msg.get("request_id")
                msg_type = msg.get("type")
                try:
                    if msg_type == "reset":
                        data = await self._manager.reset(msg)
                        eid = str(data["episode_id"])
                        owned_episodes.add(eid)
                        current_episode_id = eid
                        await ws.send_json({"type": "observation", "request_id": req_id, **data})
                    elif msg_type == "step":
                        eid_raw = msg.get("episode_id") or current_episode_id
                        if not isinstance(eid_raw, str):
                            raise GymProtocolError(
                                400, "INVALID_REQUEST", "step requires active episode_id"
                            )
                        action_raw = msg.get("action")
                        action_payload = action_raw if isinstance(action_raw, Mapping) else msg
                        data = await self._manager.step(eid_raw, action_payload)
                        await ws.send_json({"type": "observation", "request_id": req_id, **data})
                    elif msg_type == "verify":
                        eid_raw = msg.get("episode_id") or current_episode_id
                        if not isinstance(eid_raw, str):
                            raise GymProtocolError(
                                400, "INVALID_REQUEST", "verify requires active episode_id"
                            )
                        tid = msg.get("task_id")
                        if tid is not None and not isinstance(tid, str):
                            raise GymProtocolError(
                                400, "INVALID_REQUEST", "task_id must be a string"
                            )
                        data = await self._manager.verify(eid_raw, task_id=tid)
                        await ws.send_json({"type": "verification", "request_id": req_id, **data})
                    elif msg_type == "state":
                        eid_raw = msg.get("episode_id", current_episode_id)
                        data = await self._manager.state(
                            str(eid_raw) if eid_raw is not None else None
                        )
                        await ws.send_json({"type": "state", "request_id": req_id, **data})
                    elif msg_type == "search":
                        eid_raw = msg.get("episode_id") or current_episode_id
                        if not isinstance(eid_raw, str):
                            raise GymProtocolError(
                                400, "INVALID_REQUEST", "search requires active episode_id"
                            )
                        raw_q = msg.get("query_text", "")
                        if not isinstance(raw_q, str):
                            raise GymProtocolError(
                                400, "INVALID_REQUEST", "query_text must be a string"
                            )
                        raw_limit = msg.get("limit")
                        if raw_limit is None:
                            eff_ws_limit = 10
                        else:
                            ok_lim, coerced_lim = parse_lossless_int(raw_limit)
                            if not ok_lim or coerced_lim is None:
                                raise GymProtocolError(
                                    400, "INVALID_REQUEST", "limit must be an integer"
                                )
                            eff_ws_limit = coerced_lim
                        raw_vec = msg.get("enable_vector")
                        if raw_vec is None:
                            eff_ws_vec = False
                        else:
                            ok_vec, coerced_vec = parse_lossless_bool(raw_vec)
                            if not ok_vec or coerced_vec is None:
                                raise GymProtocolError(
                                    400, "INVALID_REQUEST", "enable_vector must be a boolean"
                                )
                            eff_ws_vec = coerced_vec
                        data = await self._manager.search_episode(
                            eid_raw,
                            query_text=raw_q,
                            limit=eff_ws_limit,
                            enable_vector=eff_ws_vec,
                        )
                        await ws.send_json({"type": "search_result", "request_id": req_id, **data})
                    elif msg_type == "read_page":
                        eid_raw = msg.get("episode_id") or current_episode_id
                        if not isinstance(eid_raw, str):
                            raise GymProtocolError(
                                400, "INVALID_REQUEST", "read_page requires active episode_id"
                            )
                        data = await self._manager.read_record_page_episode(eid_raw, msg)
                        await ws.send_json({"type": "page_result", "request_id": req_id, **data})
                    elif msg_type in ("list_records", "list_obligations", "lookup_directory"):
                        eid_raw = msg.get("episode_id") or current_episode_id
                        if not isinstance(eid_raw, str):
                            raise GymProtocolError(
                                400, "INVALID_REQUEST", f"{msg_type} requires active episode_id"
                            )
                        ws_tool: Literal["list_records", "list_obligations", "lookup_directory"] = (
                            "list_records"
                            if msg_type == "list_records"
                            else "list_obligations"
                            if msg_type == "list_obligations"
                            else "lookup_directory"
                        )
                        data = await self._manager.explore_episode(
                            eid_raw, tool_name=ws_tool, raw_args=msg
                        )
                        await ws.send_json(
                            {"type": f"{msg_type}_result", "request_id": req_id, **data}
                        )
                    elif msg_type == "close":
                        eid_raw = msg.get("episode_id") or current_episode_id
                        if not isinstance(eid_raw, str):
                            raise GymProtocolError(
                                400, "INVALID_REQUEST", "close requires active episode_id"
                            )
                        data = await self._manager.close(eid_raw)
                        owned_episodes.discard(eid_raw)
                        await ws.send_json({"type": "closed", "request_id": req_id, **data})
                    else:
                        raise GymProtocolError(
                            400,
                            "INVALID_REQUEST",
                            f"Unsupported WebSocket message type={msg_type!r}",
                        )
                except SplitProtectionError as exc:
                    await ws.send_json(
                        {"type": "error", "request_id": req_id, **exc.to_error_dict()}
                    )
                except GymProtocolError as exc:
                    await ws.send_json(
                        {"type": "error", "request_id": req_id, **exc.to_error_dict()}
                    )
                except ValueError as exc:
                    await ws.send_json(
                        {
                            "type": "error",
                            "request_id": req_id,
                            "status_code": 400,
                            "error_code": "INVALID_REQUEST",
                            "message": str(exc),
                        }
                    )
                except Exception as exc:
                    await ws.send_json(
                        {
                            "type": "error",
                            "request_id": req_id,
                            "status_code": 500,
                            "error_code": "INTERNAL_ERROR",
                            "message": f"{type(exc).__name__}: {exc}",
                        }
                    )
        finally:
            await ws.close()
            for leaked_eid in list(owned_episodes):
                with contextlib.suppress(Exception):
                    await self._manager.close(
                        leaked_eid, reason="ws_disconnect", truncate_if_slot_idle=True
                    )


__all__ = [
    "OPENENV_PROTOCOL_VERSION",
    "AsyncOpenEnvClient",
    "AsyncOpenEnvWSSession",
    "OpenEnvClientError",
    "OpenEnvServer",
    "OpenEnvServerConfig",
    "build_openenv_schema",
]
