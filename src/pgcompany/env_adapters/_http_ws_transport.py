"""Pure-stdlib ``asyncio`` HTTP/1.1 + RFC 6455 WebSocket transport for Path A (TC-P2).

Zero third-party dependencies (100% Python 3.12 stdlib) so ``pgcompany[env]`` remains strictly
decoupled from ``fastapi`` / ``uvicorn`` / ``starlette`` / ``httpx`` (``R6-PACKAGE-DECOUPLING``).
Supports standard external HTTP/WebSocket clients (``httpx``, ``websockets``, ``curl``,
``verl``, ``TRL``, ``OpenRLHF``) alongside our companion pure-stdlib async clients.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import struct
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs, urlsplit

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_HTTP_REASON_PHRASES: dict[int, str] = {
    101: "Switching Protocols",
    200: "OK",
    202: "Accepted",
    204: "No Content",
    400: "Bad Request",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    409: "Conflict",
    413: "Payload Too Large",
    429: "Too Many Requests",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


class TransportError(RuntimeError):
    """Raised on malformed HTTP/1.1 or RFC 6455 WebSocket framing."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


def _reject_non_finite_constant(token: str) -> Any:
    raise json.JSONDecodeError(
        f"Non-finite JSON constant {token!r} is forbidden by RFC 8259", token, 0
    )


def strict_json_loads(text: str) -> Any:
    """Parse JSON strictly per RFC 8259 (rejects ``NaN``, ``Infinity``, ``-Infinity``)."""
    return json.loads(text, parse_constant=_reject_non_finite_constant)


@dataclass(frozen=True)
class HTTPRequest:
    method: str
    path: str
    query: dict[str, list[str]]
    headers: dict[str, str]
    body: bytes
    http_version: str = "HTTP/1.1"


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    body: bytes = b""
    content_type: str = "application/json; charset=utf-8"
    headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def json(
        cls,
        status: int,
        payload: Any,
        *,
        headers: dict[str, str] | None = None,
    ) -> HTTPResponse:
        raw = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return cls(
            status=status,
            body=raw,
            content_type="application/json; charset=utf-8",
            headers=dict(headers) if headers else {},
        )

    @classmethod
    def empty(cls, status: int, *, headers: dict[str, str] | None = None) -> HTTPResponse:
        return cls(
            status=status,
            body=b"",
            content_type="",
            headers=dict(headers) if headers else {},
        )


async def _read_chunked_body(
    reader: asyncio.StreamReader,
    *,
    max_body_bytes: int,
    timeout: float,
) -> bytes:
    """Decode an RFC 9112 ``Transfer-Encoding: chunked`` body with strict size cap."""
    buf = bytearray()
    while True:
        try:
            raw_size_line = await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout=timeout)
        except (asyncio.IncompleteReadError, TimeoutError, asyncio.LimitOverrunError) as exc:
            raise TransportError(400, "Malformed or incomplete chunked size line") from exc
        size_token = raw_size_line[:-2].decode("latin-1").split(";", 1)[0].strip()
        if not size_token:
            raise TransportError(400, "Empty chunk size line")
        try:
            chunk_size = int(size_token, 16)
        except ValueError as exc:
            raise TransportError(400, f"Invalid hex chunk size: {size_token!r}") from exc
        if chunk_size < 0:
            raise TransportError(400, "Negative chunk size")
        if chunk_size == 0:
            # Consume optional trailer headers up to final CRLF
            while True:
                try:
                    trailer = await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout=timeout)
                except (asyncio.IncompleteReadError, TimeoutError, asyncio.LimitOverrunError) as e:
                    raise TransportError(400, "Incomplete chunked trailer section") from e
                if trailer == b"\r\n":
                    return bytes(buf)
        if len(buf) + chunk_size > max_body_bytes:
            raise TransportError(413, f"Chunked request body exceeds {max_body_bytes} bytes")
        try:
            chunk = await asyncio.wait_for(reader.readexactly(chunk_size), timeout=timeout)
            crlf = await asyncio.wait_for(reader.readexactly(2), timeout=timeout)
        except (asyncio.IncompleteReadError, TimeoutError) as exc:
            raise TransportError(400, "Incomplete chunked body payload") from exc
        if crlf != b"\r\n":
            raise TransportError(400, "Missing CRLF after chunk payload")
        buf.extend(chunk)


async def read_http_request(
    reader: asyncio.StreamReader,
    *,
    max_body_bytes: int = 4 * 1024 * 1024,
    header_timeout: float = 30.0,
) -> HTTPRequest | None:
    """Read one HTTP/1.1 request from ``reader``; return ``None`` on clean EOF."""
    try:
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=header_timeout)
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        return None
    except TimeoutError:
        return None
    except asyncio.LimitOverrunError as exc:
        raise TransportError(413, "HTTP headers exceed stream buffer limit") from exc

    head_text = raw_head[:-4].decode("latin-1")
    lines = head_text.split("\r\n")
    if not lines or not lines[0].strip():
        return None
    req_parts = lines[0].split(" ", 2)
    if len(req_parts) != 3:
        raise TransportError(400, f"Malformed HTTP request line: {lines[0]!r}")
    method, target, version = req_parts[0].upper(), req_parts[1], req_parts[2]

    headers: dict[str, str] = {}
    for hdr_line in lines[1:]:
        if ":" not in hdr_line:
            continue
        k, v = hdr_line.split(":", 1)
        lk = k.strip().lower()
        val = v.strip()
        if lk == "content-length" and lk in headers and headers[lk] != val:
            raise TransportError(400, "Conflicting duplicate Content-Length headers")
        if lk == "transfer-encoding" and lk in headers:
            headers[lk] = f"{headers[lk]}, {val}"
        else:
            headers[lk] = val

    te_raw = headers.get("transfer-encoding")
    content_len_raw = headers.get("content-length")
    if te_raw is not None and content_len_raw is not None:
        raise TransportError(400, "Conflicting Transfer-Encoding and Content-Length headers")

    body = b""
    if te_raw is not None:
        te_tokens = [t.strip().lower() for t in te_raw.split(",") if t.strip()]
        if te_tokens != ["chunked"]:
            raise TransportError(400, f"Unsupported Transfer-Encoding: {te_raw!r}")
        body = await _read_chunked_body(
            reader, max_body_bytes=max_body_bytes, timeout=header_timeout
        )
    elif content_len_raw is not None:
        try:
            content_len = int(content_len_raw)
        except ValueError as exc:
            raise TransportError(400, f"Invalid Content-Length: {content_len_raw!r}") from exc
        if content_len < 0:
            raise TransportError(400, "Negative Content-Length")
        if content_len > max_body_bytes:
            raise TransportError(413, f"Request body exceeds {max_body_bytes} bytes")
        if content_len > 0:
            try:
                body = await asyncio.wait_for(
                    reader.readexactly(content_len), timeout=header_timeout
                )
            except (asyncio.IncompleteReadError, TimeoutError) as exc:
                raise TransportError(400, "Incomplete HTTP request body") from exc

    parsed = urlsplit(target)
    return HTTPRequest(
        method=method,
        path=parsed.path or "/",
        query=parse_qs(parsed.query, keep_blank_values=True),
        headers=headers,
        body=body,
        http_version=version,
    )


async def write_http_response(
    writer: asyncio.StreamWriter,
    resp: HTTPResponse,
    *,
    keep_alive: bool = False,
) -> None:
    reason = _HTTP_REASON_PHRASES.get(resp.status, "OK")
    lines = [f"HTTP/1.1 {resp.status} {reason}"]
    if resp.content_type:
        lines.append(f"Content-Type: {resp.content_type}")
    lines.append(f"Content-Length: {len(resp.body)}")
    lines.append(f"Connection: {'keep-alive' if keep_alive else 'close'}")
    for k, v in resp.headers.items():
        lines.append(f"{k}: {v}")
    head_bytes = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    writer.write(head_bytes)
    if resp.body:
        writer.write(resp.body)
    await writer.drain()


def is_websocket_upgrade(req: HTTPRequest) -> bool:
    upgrade = req.headers.get("upgrade", "").lower()
    conn_hdr = req.headers.get("connection", "").lower()
    return upgrade == "websocket" and "upgrade" in conn_hdr and "sec-websocket-key" in req.headers


def _compute_ws_accept(ws_key: str) -> str:
    # RFC 6455 §4.2.2 mandates SHA-1 for Sec-WebSocket-Accept handshake header (not crypto auth).
    digest = hashlib.sha1(
        (ws_key.strip() + _WS_GUID).encode("ascii"), usedforsecurity=False
    ).digest()
    return base64.b64encode(digest).decode("ascii")


async def accept_websocket(
    req: HTTPRequest,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    max_frame_bytes: int = 4 * 1024 * 1024,
) -> WSConnection:
    ws_key = req.headers.get("sec-websocket-key", "")
    if not ws_key:
        raise TransportError(400, "Missing Sec-WebSocket-Key")
    accept_val = _compute_ws_accept(ws_key)
    handshake = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept_val}\r\n"
        "\r\n"
    ).encode("ascii")
    writer.write(handshake)
    await writer.drain()
    return WSConnection(reader, writer, is_server=True, max_frame_bytes=max_frame_bytes)


def _apply_ws_mask(payload: bytes, mask_key: bytes) -> bytes:
    if not payload:
        return b""
    buf = bytearray(payload)
    m0, m1, m2, m3 = mask_key[0], mask_key[1], mask_key[2], mask_key[3]
    for idx in range(len(buf)):
        mod = idx & 3
        if mod == 0:
            buf[idx] ^= m0
        elif mod == 1:
            buf[idx] ^= m1
        elif mod == 2:
            buf[idx] ^= m2
        else:
            buf[idx] ^= m3
    return bytes(buf)


class WSConnection:
    """Minimal RFC 6455 WebSocket connection supporting text, ping/pong & close frames."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        is_server: bool,
        max_frame_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._is_server = is_server
        self._max_frame_bytes = max_frame_bytes
        self._closed = False
        self._write_lock = asyncio.Lock()

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed:
            return
        fin_op = 0x80 | (opcode & 0x0F)
        mask_bit = 0x00 if self._is_server else 0x80
        length = len(payload)
        if length < 126:
            header = struct.pack("!BB", fin_op, mask_bit | length)
        elif length < 65_536:
            header = struct.pack("!BBH", fin_op, mask_bit | 126, length)
        else:
            header = struct.pack("!BBQ", fin_op, mask_bit | 127, length)

        if self._is_server:
            frame = header + payload
        else:
            mask_key = os.urandom(4)
            frame = header + mask_key + _apply_ws_mask(payload, mask_key)

        async with self._write_lock:
            if not self._closed:
                self._writer.write(frame)
                await self._writer.drain()

    async def send_json(self, obj: Any) -> None:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
        await self._send_frame(0x1, raw)

    async def recv_json(self, *, timeout: float | None = None) -> Any | None:
        """Read next JSON text message with cumulative fragment limit & RFC 6455 FSM."""
        fragments: list[bytes] = []
        total_bytes = 0
        while True:
            try:
                head2 = await (
                    asyncio.wait_for(self._reader.readexactly(2), timeout=timeout)
                    if timeout is not None
                    else self._reader.readexactly(2)
                )
            except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
                self._closed = True
                return None

            b0, b1 = head2[0], head2[1]
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F

            if self._is_server and not masked:
                await self.close(code=1002)
                raise TransportError(400, "RFC 6455 violation: client WebSocket frame unmasked")
            if not self._is_server and masked:
                await self.close(code=1002)
                raise TransportError(400, "RFC 6455 violation: server WebSocket frame masked")

            if length == 126:
                length = struct.unpack("!H", await self._reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await self._reader.readexactly(8))[0]

            if opcode >= 0x8:  # Control frames (RFC 6455 §5.5: fin=1, len<=125)
                if not fin or length > 125:
                    await self.close(code=1002)
                    raise TransportError(400, "RFC 6455 violation: invalid control frame")
            elif length > self._max_frame_bytes or (total_bytes + length) > self._max_frame_bytes:
                await self.close(code=1009)
                raise TransportError(
                    413,
                    f"WebSocket message exceeds cumulative limit of {self._max_frame_bytes} bytes",
                )

            mask_key = await self._reader.readexactly(4) if masked else b""
            payload = await self._reader.readexactly(length) if length > 0 else b""
            if masked:
                payload = _apply_ws_mask(payload, mask_key)

            if opcode == 0x8:  # CLOSE
                await self.close(code=1000)
                return None
            if opcode == 0x9:  # PING
                await self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # PONG
                continue
            if opcode == 0x0:  # CONTINUATION
                if not fragments:
                    await self.close(code=1002)
                    raise TransportError(
                        400,
                        "RFC 6455 violation: unexpected continuation frame without initial frame",
                    )
                fragments.append(payload)
                total_bytes += length
                if fin:
                    text = b"".join(fragments).decode("utf-8")
                    return strict_json_loads(text)
            elif opcode == 0x1:  # TEXT
                if fragments:
                    await self.close(code=1002)
                    raise TransportError(
                        400,
                        "RFC 6455 violation: new text frame started before prior message completed",
                    )
                fragments.append(payload)
                total_bytes += length
                if fin:
                    text = b"".join(fragments).decode("utf-8")
                    return strict_json_loads(text)
            else:
                await self.close(code=1003)
                raise TransportError(400, f"Unsupported WebSocket opcode={opcode}")

    async def close(self, *, code: int = 1000) -> None:
        if self._closed:
            return
        with contextlib.suppress(Exception):
            await self._send_frame(0x8, struct.pack("!H", code))
        self._closed = True
        with contextlib.suppress(Exception):
            self._writer.close()
            await self._writer.wait_closed()


async def http_json_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: Any | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], Any]:
    """Pure-stdlib async HTTP/1.1 JSON client request (zero ``httpx`` dependency)."""
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
    try:
        raw_body = (
            json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if body is not None
            else b""
        )
        req_lines = [
            f"{method.upper()} {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Accept: application/json",
            "Connection: close",
            f"Content-Length: {len(raw_body)}",
        ]
        if body is not None:
            req_lines.append("Content-Type: application/json; charset=utf-8")
        if headers:
            for k, v in headers.items():
                req_lines.append(f"{k}: {v}")
        writer.write(("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1"))
        if raw_body:
            writer.write(raw_body)
        await writer.drain()

        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
        head_lines = raw_head[:-4].decode("latin-1").split("\r\n")
        status_parts = head_lines[0].split(" ", 2)
        status = int(status_parts[1])
        resp_headers: dict[str, str] = {}
        for ln in head_lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        cl_raw = resp_headers.get("content-length")
        if cl_raw is not None:
            cl = int(cl_raw)
            resp_body = (
                await asyncio.wait_for(reader.readexactly(cl), timeout=timeout) if cl > 0 else b""
            )
        else:
            resp_body = await asyncio.wait_for(reader.read(), timeout=timeout)

        parsed_body: Any = None
        if resp_body:
            parsed_body = json.loads(resp_body.decode("utf-8"))
        return status, resp_headers, parsed_body
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def ws_connect(
    host: str,
    port: int,
    path: str = "/ws",
    *,
    timeout: float = 30.0,
) -> WSConnection:
    """Pure-stdlib async RFC 6455 WebSocket client handshake."""
    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout)
    ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
    expected_accept = _compute_ws_accept(ws_key)
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {ws_key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "\r\n"
    ).encode("ascii")
    writer.write(req)
    await writer.drain()

    raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
    lines = raw_head[:-4].decode("latin-1").split("\r\n")
    if not lines or " 101 " not in lines[0]:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        raise TransportError(400, f"WebSocket upgrade failed: {lines[0] if lines else ''!r}")
    hdrs: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    if hdrs.get("sec-websocket-accept") != expected_accept:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        raise TransportError(400, "Invalid Sec-WebSocket-Accept header")
    return WSConnection(reader, writer, is_server=False)


__all__ = [
    "HTTPRequest",
    "HTTPResponse",
    "TransportError",
    "WSConnection",
    "accept_websocket",
    "http_json_request",
    "is_websocket_upgrade",
    "read_http_request",
    "strict_json_loads",
    "write_http_response",
    "ws_connect",
]
