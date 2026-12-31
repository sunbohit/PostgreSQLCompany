"""Resident isolated document-parser subprocess with RSS high-water mark recycling (TC-25).

Design guarantees:
1. **Zero heavy third-party dependencies in ``pgcompany[core]``**: provides pure-stdlib
   ``BuiltinTextDocumentParser`` while allowing heavy PDF/Office plugins to be loaded ONLY
   inside a dedicated child process via an explicit trusted ``module:factory`` spec.
2. **Automatic memory recycling**: monitors the child worker's RSS after every document and
   transparently recycles the process whenever ``rss_bytes >= max_rss_bytes`` (default
   ``405 MiB``), preventing long-running PDF/Office parser leaks from OOM-killing workers.
3. **Crash & timeout containment**: a segfaulting or hung parser child is killed and respawned
   cleanly without taking down the parent import worker.
"""

from __future__ import annotations

import base64
import contextlib
import ctypes
import importlib
import json
import os
import re
import struct
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import Any

from pgcompany.contracts.archive import (
    DEFAULT_PARSER_SANDBOX_MAX_RSS_BYTES,
    DocumentParserPlugin,
    ParsedDocumentResult,
)

_FRAME_HEADER = struct.Struct("!I")
_MAX_FRAME_BYTES: int = 128 * 1024 * 1024  # 128 MiB frame cap
_TRUSTED_FACTORY_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$"
)


class ParserSandboxError(RuntimeError):
    """Raised when the isolated parser subprocess crashes, times out, or returns invalid data."""


class BuiltinTextDocumentParser:
    """Zero-dependency stdlib parser for plain text / Markdown / CSV / JSON / HTML / XML."""

    _SUPPORTED: frozenset[str] = frozenset(
        {
            "text/plain",
            "text/markdown",
            "text/csv",
            "text/html",
            "text/xml",
            "application/json",
            "application/xml",
            "application/octet-stream",
        }
    )

    @property
    def parser_version(self) -> str:
        return "builtin-text-v1"

    @property
    def supported_mime_types(self) -> frozenset[str]:
        return self._SUPPORTED

    def parse_bytes(
        self,
        data: bytes,
        *,
        mime_type: str,
        filename: str,
    ) -> ParsedDocumentResult:
        text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
        return ParsedDocumentResult(
            extracted_text=text,
            page_count=1,
            page_offsets=({"page": 1, "char_start": 0, "char_end": len(text)},),
            parser_version=self.parser_version,
        )


def builtin_text_parser_factory() -> DocumentParserPlugin:
    """Default trusted ``module:factory`` entrypoint for ``IsolatedParserSandbox``."""
    return BuiltinTextDocumentParser()


def _load_trusted_parser_factory(factory_spec: str) -> DocumentParserPlugin:
    if _TRUSTED_FACTORY_RE.fullmatch(factory_spec) is None:
        raise ValueError(
            f"Invalid parser_factory_spec {factory_spec!r}; expected 'package.module:callable'"
        )
    mod_name, attr_name = factory_spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    factory = getattr(mod, attr_name)
    plugin = factory()
    if not isinstance(plugin, DocumentParserPlugin):
        raise TypeError(
            f"Parser factory {factory_spec!r} returned {type(plugin).__name__}, "
            "which does not satisfy DocumentParserPlugin"
        )
    return plugin


def get_process_rss_bytes(pid: int) -> int | None:
    """Best-effort cross-platform RSS lookup in bytes (Windows psapi / Linux /proc)."""
    if sys.platform == "win32":
        try:

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            handle = k32.OpenProcess(0x0400 | 0x0010, False, int(pid))
            if not handle:
                return None
            try:
                counters = _ProcessMemoryCounters()
                counters.cb = ctypes.sizeof(counters)
                if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                    return int(counters.WorkingSetSize)
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return None
        return None

    proc_status = f"/proc/{pid}/status"
    try:
        with open(proc_status, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def _write_frame(stream: Any, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > _MAX_FRAME_BYTES:
        raise ParserSandboxError(f"Frame exceeds {_MAX_FRAME_BYTES} bytes")
    stream.write(_FRAME_HEADER.pack(len(raw)))
    stream.write(raw)
    stream.flush()


def _read_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("Parser sandbox child stream closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _read_frame(stream: Any) -> dict[str, Any]:
    hdr = _read_exact(stream, _FRAME_HEADER.size)
    (size,) = _FRAME_HEADER.unpack(hdr)
    if size > _MAX_FRAME_BYTES:
        raise ParserSandboxError(f"Child response frame too large: {size} bytes")
    raw = _read_exact(stream, size)
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ParserSandboxError("Child response frame was not a JSON object")
    return obj


@dataclass(frozen=True)
class SandboxParseTelemetry:
    worker_pid: int
    rss_bytes: int | None
    recycled_after: bool


class IsolatedParserSandbox:
    """Resident isolated parser child process with automatic RSS high-water mark recycling."""

    def __init__(
        self,
        *,
        parser_factory_spec: str = "pgcompany.store._parser_sandbox:builtin_text_parser_factory",
        max_rss_bytes: int = DEFAULT_PARSER_SANDBOX_MAX_RSS_BYTES,
        per_file_timeout_seconds: float = 30.0,
        max_requests_per_worker: int = 10_000,
    ) -> None:
        if _TRUSTED_FACTORY_RE.fullmatch(parser_factory_spec) is None:
            raise ValueError(f"Untrusted or malformed parser_factory_spec: {parser_factory_spec!r}")
        if type(max_rss_bytes) is not int or max_rss_bytes < 1:
            raise ValueError(f"max_rss_bytes must be an integer >= 1, got {max_rss_bytes!r}")
        if per_file_timeout_seconds <= 0.0:
            raise ValueError("per_file_timeout_seconds must be > 0")
        if type(max_requests_per_worker) is not int or max_requests_per_worker < 1:
            raise ValueError("max_requests_per_worker must be an integer >= 1")

        self._factory_spec = parser_factory_spec
        self._max_rss_bytes = max_rss_bytes
        self._timeout = per_file_timeout_seconds
        self._max_reqs = max_requests_per_worker
        self._proc: subprocess.Popen[bytes] | None = None
        self._reqs_on_current: int = 0
        self._recycle_count: int = 0
        self._spawn_count: int = 0
        self._parser_version: str | None = None

    @property
    def parser_version(self) -> str:
        if self._parser_version is None:
            self._ensure_worker()
        return self._parser_version or "unknown"

    @property
    def spawn_count(self) -> int:
        return self._spawn_count

    @property
    def recycle_count(self) -> int:
        return self._recycle_count

    @property
    def current_worker_pid(self) -> int | None:
        return self._proc.pid if self._proc is not None and self._proc.poll() is None else None

    def _ensure_worker(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._kill_worker()
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-m",
                "pgcompany.store._parser_sandbox",
                "--factory",
                self._factory_spec,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        self._proc = proc
        self._reqs_on_current = 0
        self._spawn_count += 1
        # Handshake to confirm factory loaded & learn exact parser_version
        resp = self._roundtrip(proc, {"op": "hello"})
        if not resp.get("ok"):
            self._kill_worker()
            raise ParserSandboxError(
                f"Parser sandbox failed startup handshake: {resp.get('error', 'unknown')}"
            )
        self._parser_version = str(resp["parser_version"])
        return proc

    def _roundtrip(self, proc: subprocess.Popen[bytes], req: dict[str, Any]) -> dict[str, Any]:
        if proc.stdin is None or proc.stdout is None:
            raise ParserSandboxError("Parser sandbox child stdin/stdout pipes unavailable")
        result_box: list[dict[str, Any]] = []
        err_box: list[BaseException] = []

        def _io() -> None:
            try:
                _write_frame(proc.stdin, req)
                result_box.append(_read_frame(proc.stdout))
            except BaseException as exc:
                err_box.append(exc)

        t = threading.Thread(target=_io, daemon=True)
        t.start()
        t.join(timeout=self._timeout)
        if t.is_alive():
            self._kill_worker()
            t.join(timeout=1.0)
            raise ParserSandboxError(
                f"Parser sandbox timed out after {self._timeout:.1f}s and was recycled"
            )
        if err_box:
            stderr_tail = ""
            if proc.stderr is not None:
                try:
                    proc.poll()
                    if proc.returncode is not None:
                        stderr_tail = proc.stderr.read().decode("utf-8", errors="replace")[-400:]
                except Exception:
                    stderr_tail = ""
            self._kill_worker()
            raise ParserSandboxError(
                f"Parser sandbox child crashed ({err_box[0]}): {stderr_tail}"
            ) from err_box[0]
        return result_box[0]

    def _kill_worker(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.SubprocessError):
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    proc.kill()
                    proc.wait(timeout=2.0)

    def parse_bytes_with_telemetry(
        self,
        data: bytes,
        *,
        mime_type: str,
        filename: str,
    ) -> tuple[ParsedDocumentResult, SandboxParseTelemetry]:
        proc = self._ensure_worker()
        pid = proc.pid
        resp = self._roundtrip(
            proc,
            {
                "op": "parse",
                "mime_type": mime_type,
                "filename": filename,
                "data_b64": base64.b64encode(data).decode("ascii"),
            },
        )
        if not resp.get("ok"):
            raise ParserSandboxError(
                f"Parser plugin failed on {filename!r}: {resp.get('error', 'unknown')}"
            )
        self._reqs_on_current += 1
        rss = get_process_rss_bytes(pid)
        if rss is None and isinstance(resp.get("rss_bytes"), int):
            rss = int(resp["rss_bytes"])

        recycled = False
        if (
            rss is not None and rss >= self._max_rss_bytes
        ) or self._reqs_on_current >= self._max_reqs:
            self._kill_worker()
            self._recycle_count += 1
            recycled = True

        parsed = ParsedDocumentResult(
            extracted_text=str(resp["extracted_text"]),
            page_count=int(resp["page_count"]) if resp.get("page_count") is not None else None,
            page_offsets=tuple(dict(p) for p in resp.get("page_offsets", ())),
            parser_version=str(resp["parser_version"]),
        )
        return parsed, SandboxParseTelemetry(worker_pid=pid, rss_bytes=rss, recycled_after=recycled)

    def parse_bytes(
        self,
        data: bytes,
        *,
        mime_type: str,
        filename: str,
    ) -> ParsedDocumentResult:
        parsed, _tel = self.parse_bytes_with_telemetry(data, mime_type=mime_type, filename=filename)
        return parsed

    def close(self) -> None:
        self._kill_worker()

    def __enter__(self) -> IsolatedParserSandbox:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _worker_main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2 or args[0] != "--factory":
        sys.stderr.write("Usage: python -m pgcompany.store._parser_sandbox --factory <mod:fn>\n")
        return 2
    factory_spec = args[1]
    stdin_bin = sys.stdin.buffer
    stdout_bin = sys.stdout.buffer

    try:
        plugin = _load_trusted_parser_factory(factory_spec)
    except Exception as exc:
        with contextlib.suppress(OSError, EOFError, ValueError, ParserSandboxError):
            _ = _read_frame(stdin_bin)
            _write_frame(stdout_bin, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1

    while True:
        try:
            req = _read_frame(stdin_bin)
        except EOFError:
            return 0
        except Exception as exc:
            _write_frame(stdout_bin, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return 1

        op = req.get("op")
        if op == "hello":
            _write_frame(stdout_bin, {"ok": True, "parser_version": plugin.parser_version})
            continue
        if op == "parse":
            try:
                raw = base64.b64decode(str(req["data_b64"]))
                res = plugin.parse_bytes(
                    raw,
                    mime_type=str(req.get("mime_type", "application/octet-stream")),
                    filename=str(req.get("filename", "")),
                )
                rss = get_process_rss_bytes(os.getpid())
                _write_frame(
                    stdout_bin,
                    {
                        "ok": True,
                        "extracted_text": res.extracted_text,
                        "page_count": res.page_count,
                        "page_offsets": [dict(p) for p in res.page_offsets],
                        "parser_version": res.parser_version,
                        "rss_bytes": rss,
                    },
                )
            except Exception as exc:
                _write_frame(stdout_bin, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            continue
        _write_frame(stdout_bin, {"ok": False, "error": f"Unknown op: {op!r}"})


if __name__ == "__main__":
    raise SystemExit(_worker_main())


__all__ = [
    "BuiltinTextDocumentParser",
    "IsolatedParserSandbox",
    "ParserSandboxError",
    "SandboxParseTelemetry",
    "builtin_text_parser_factory",
    "get_process_rss_bytes",
]
