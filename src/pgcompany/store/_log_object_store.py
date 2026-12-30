"""Pluggable object-storage backend & segment key codec for ``log_segments`` (TC-13).

Enforces ``store_map`` registration (``logs/...``, ``kind="audit_log"``,
``include_in_snapshot=False``, ``download_on_boot=False``) and atomic ``If-None-Match: *``
idempotent upload semantics without ever touching PostgreSQL.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import re
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

import zstandard as zstd

from pgcompany.store.store_map import assert_role_can_access

LogStreamKind = Literal["llm_usage", "audit_body", "system_event"]

VALID_STREAM_KINDS: frozenset[str] = frozenset({"llm_usage", "audit_body", "system_event"})
OPEN_SPOOL_FILE_RE = re.compile(r"^open-(llm_usage|audit_body|system_event)-(\d{8})\.jsonl$")
SEALED_SPOOL_FILE_RE = re.compile(
    r"^sealed-(llm_usage|audit_body|system_event)-(\d{8})\.jsonl\.zst$"
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SEGMENT_FILENAME_RE = re.compile(
    r"^(llm_usage|audit_body|system_event)-(\d{8})\.jsonl(?:\.(zst|gz))?$"
)


class SegmentConflictError(RuntimeError):
    """Raised fail-closed when an immutable segment key already exists with DIFFERENT bytes."""


class SegmentIntegrityError(RuntimeError):
    """Raised when a stored segment fails decompression or structural decoding."""


def validate_safe_segment_token(value: str, field_name: str) -> str:
    """Validate ``writer_id`` / ``boot_stamp`` against path traversal or unsafe characters."""
    cleaned = value.strip()
    if not _SAFE_ID_RE.fullmatch(cleaned) or cleaned in (".", "..") or ".." in cleaned:
        raise ValueError(
            f"Invalid {field_name}={value!r}: must match ^[A-Za-z0-9._-]{{1,64}}$ without '..'"
        )
    return cleaned


@dataclass(frozen=True)
class SegmentKey:
    """Parsed identity of one immutable contention-free log segment."""

    company_id: UUID
    writer_id: str
    boot_stamp: str
    stream_kind: LogStreamKind
    seq: int
    rel_path: str

    @classmethod
    def build(
        cls,
        *,
        company_id: UUID,
        writer_id: str,
        boot_stamp: str,
        stream_kind: LogStreamKind,
        seq: int,
    ) -> SegmentKey:
        safe_writer = validate_safe_segment_token(writer_id, "writer_id")
        safe_boot = validate_safe_segment_token(boot_stamp, "boot_stamp")
        if stream_kind not in VALID_STREAM_KINDS:
            raise ValueError(f"Unsupported stream_kind={stream_kind!r}")
        if type(seq) is not int or seq < 1:
            raise ValueError(f"Segment seq must be an int >= 1, got {seq!r}")
        rel_path = f"logs/{company_id}/{safe_writer}/{safe_boot}/{stream_kind}-{seq:08d}.jsonl.zst"
        assert_role_can_access(rel_path, "log_segments", mode="write")
        return cls(
            company_id=company_id,
            writer_id=safe_writer,
            boot_stamp=safe_boot,
            stream_kind=stream_kind,
            seq=seq,
            rel_path=rel_path,
        )

    @classmethod
    def parse(cls, rel_path: str) -> SegmentKey | None:
        normalized = rel_path.replace("\\", "/").strip()
        parts = normalized.split("/")
        if len(parts) != 5 or parts[0] != "logs":
            return None
        try:
            cid = UUID(parts[1])
        except ValueError:
            return None
        writer_id, boot_stamp, filename = parts[2], parts[3], parts[4]
        if not (_SAFE_ID_RE.fullmatch(writer_id) and _SAFE_ID_RE.fullmatch(boot_stamp)):
            return None
        m = _SEGMENT_FILENAME_RE.fullmatch(filename)
        if m is None:
            return None
        kind_raw = m.group(1)
        if kind_raw == "llm_usage":
            kind: LogStreamKind = "llm_usage"
        elif kind_raw == "audit_body":
            kind = "audit_body"
        else:
            kind = "system_event"
        return cls(
            company_id=cid,
            writer_id=writer_id,
            boot_stamp=boot_stamp,
            stream_kind=kind,
            seq=int(m.group(2)),
            rel_path=normalized,
        )


def compress_zstd(raw_bytes: bytes, *, level: int = 3) -> bytes:
    """Compress payload with standard Zstandard framing."""
    return zstd.ZstdCompressor(level=level).compress(raw_bytes)


def iter_segment_lines(rel_path: str, raw_bytes: bytes) -> Iterator[str]:
    """Stream UTF-8 text lines lazily from a ``.jsonl.zst``, ``.jsonl.gz``, or ``.jsonl`` blob."""
    low = rel_path.lower()
    if low.endswith(".zst"):
        dctx = zstd.ZstdDecompressor()
        try:
            with (
                dctx.stream_reader(io.BytesIO(raw_bytes)) as reader,
                io.TextIOWrapper(reader, encoding="utf-8") as text_stream,
            ):
                yield from text_stream
        except (zstd.ZstdError, UnicodeDecodeError) as exc:
            raise SegmentIntegrityError(
                f"Failed to decompress zstd log segment {rel_path!r}: {exc}"
            ) from exc
        return

    if low.endswith(".gz"):
        try:
            with (
                gzip.GzipFile(fileobj=io.BytesIO(raw_bytes), mode="rb") as gz,
                io.TextIOWrapper(gz, encoding="utf-8") as text_stream,
            ):
                yield from text_stream
        except (OSError, UnicodeDecodeError) as exc:
            raise SegmentIntegrityError(
                f"Failed to decompress gzip log segment {rel_path!r}: {exc}"
            ) from exc
        return

    try:
        yield from raw_bytes.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise SegmentIntegrityError(
            f"Failed to decode plain JSONL segment {rel_path!r}: {exc}"
        ) from exc


@runtime_checkable
class LogObjectStore(Protocol):
    """Pluggable object-storage seam supporting idempotent ``If-None-Match: *`` uploads."""

    def put_if_absent(self, rel_path: str, data: bytes) -> bool:
        """Upload ``data`` at ``rel_path`` with ``If-None-Match: *`` semantics.

        Returns ``True`` if newly created, ``False`` if an identical object already existed
        (idempotent retry after dropped ACK), or raises ``SegmentConflictError`` if an object
        already exists at ``rel_path`` with DIFFERENT content.
        """
        ...

    def list_segments(
        self,
        *,
        company_id: UUID | None = None,
        stream_kinds: tuple[LogStreamKind, ...] | None = None,
    ) -> tuple[str, ...]: ...

    def get_bytes(self, rel_path: str) -> bytes: ...

    def exists(self, rel_path: str) -> bool: ...


class LocalLogObjectStore:
    """Local object-storage directory implementation rooted at ``<root>/logs/...``."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).resolve()
        (self._root / "logs").mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def _resolve_safe(self, rel_path: str, *, mode: Literal["read", "write"]) -> Path:
        role = "log_segments" if mode == "write" else "audit_reader"
        assert_role_can_access(rel_path, role, mode=mode)
        normalized = rel_path.replace("\\", "/").strip()
        target = (self._root / normalized).resolve()
        if not target.is_relative_to(self._root):
            raise ValueError(f"Resolved path escapes object store root: {rel_path!r}")
        return target

    def put_if_absent(self, rel_path: str, data: bytes) -> bool:
        """Atomic create-if-absent (``If-None-Match: *``) with idempotent SHA-256 verification."""
        target = self._resolve_safe(rel_path, mode="write")
        target.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_name = tempfile.mkstemp(prefix=".seg-tmp-", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                # Hard-link fails atomically with FileExistsError if target already exists
                # on both POSIX and Windows NTFS, while exposing only fully-fsynced bytes.
                os.link(tmp_path, target)
                return True
            except FileExistsError:
                existing = target.read_bytes()
                if hashlib.sha256(existing).digest() == hashlib.sha256(data).digest():
                    return False
                raise SegmentConflictError(
                    f"Immutable log segment conflict at {rel_path!r}: "
                    "existing object has different SHA-256 content"
                ) from None
        finally:
            tmp_path.unlink(missing_ok=True)

    def list_segments(
        self,
        *,
        company_id: UUID | None = None,
        stream_kinds: tuple[LogStreamKind, ...] | None = None,
    ) -> tuple[str, ...]:
        base = self._root / "logs"
        if company_id is not None:
            base = base / str(company_id)
        if not base.is_dir():
            return ()
        allowed_kinds = set(stream_kinds) if stream_kinds is not None else None
        found: list[str] = []
        for path in base.rglob("*"):
            if not path.is_file() or path.name.startswith("."):
                continue
            rel = path.relative_to(self._root).as_posix()
            parsed = SegmentKey.parse(rel)
            if parsed is None:
                continue
            if company_id is not None and parsed.company_id != company_id:
                continue
            if allowed_kinds is not None and parsed.stream_kind not in allowed_kinds:
                continue
            found.append(rel)
        found.sort()
        return tuple(found)

    def get_bytes(self, rel_path: str) -> bytes:
        target = self._resolve_safe(rel_path, mode="read")
        if not target.is_file():
            raise FileNotFoundError(f"Log segment not found: {rel_path!r}")
        return target.read_bytes()

    def exists(self, rel_path: str) -> bool:
        target = self._resolve_safe(rel_path, mode="read")
        return target.is_file()


@dataclass(frozen=True)
class LogRecord:
    """Single immutable structured record read from or written to a segmented log stream."""

    ts_utc: datetime
    company_id: UUID
    writer_id: str
    boot_stamp: str
    segment_seq: int
    line_index: int
    stream_kind: LogStreamKind
    record_type: str
    payload: dict[str, Any]

    def sort_key(self) -> tuple[datetime, str, str, int, int]:
        return (self.ts_utc, self.writer_id, self.boot_stamp, self.segment_seq, self.line_index)


def encode_jsonl_line(
    *,
    ts_utc: datetime,
    company_id: UUID,
    writer_id: str,
    boot_stamp: str,
    stream_kind: LogStreamKind,
    record_type: str,
    payload: Mapping[str, Any],
) -> bytes:
    if ts_utc.tzinfo is None:
        raise ValueError("Log record timestamp ts_utc must be timezone-aware")
    obj = {
        "ts_utc": ts_utc.astimezone(UTC).isoformat(),
        "company_id": str(company_id),
        "writer_id": writer_id,
        "boot_stamp": boot_stamp,
        "stream_kind": stream_kind,
        "record_type": record_type,
        "payload": dict(payload),
    }
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def parse_jsonl_line(
    line: str,
    *,
    fallback_company_id: UUID,
    fallback_writer_id: str,
    fallback_boot_stamp: str,
    fallback_stream_kind: LogStreamKind,
    segment_seq: int,
    line_index: int,
) -> LogRecord | None:
    stripped = line.strip()
    if not stripped:
        return None
    try:
        raw = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise SegmentIntegrityError(
            f"Malformed JSON in segment seq={segment_seq} line={line_index}: {exc.msg}"
        ) from exc
    if not isinstance(raw, dict):
        raise SegmentIntegrityError(
            f"Expected JSON object in segment seq={segment_seq} line={line_index}, "
            f"got {type(raw).__name__}"
        )
    ts_raw = raw.get("ts_utc")
    try:
        ts = datetime.fromisoformat(str(ts_raw))
    except ValueError as exc:
        raise SegmentIntegrityError(
            f"Invalid ts_utc in segment seq={segment_seq} line={line_index}"
        ) from exc
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    try:
        cid = UUID(str(raw["company_id"])) if raw.get("company_id") else fallback_company_id
    except ValueError as exc:
        raise SegmentIntegrityError(
            f"Invalid company_id in segment seq={segment_seq} line={line_index}"
        ) from exc
    kind_s = str(raw.get("stream_kind") or fallback_stream_kind)
    if kind_s == "llm_usage":
        sk: LogStreamKind = "llm_usage"
    elif kind_s == "audit_body":
        sk = "audit_body"
    else:
        sk = "system_event"
    payload_val = raw.get("payload")
    payload: dict[str, Any] = dict(payload_val) if isinstance(payload_val, dict) else {}
    return LogRecord(
        ts_utc=ts.astimezone(UTC),
        company_id=cid,
        writer_id=str(raw.get("writer_id") or fallback_writer_id),
        boot_stamp=str(raw.get("boot_stamp") or fallback_boot_stamp),
        segment_seq=segment_seq,
        line_index=line_index,
        stream_kind=sk,
        record_type=str(raw.get("record_type") or "unknown"),
        payload=payload,
    )


__all__ = [
    "OPEN_SPOOL_FILE_RE",
    "SEALED_SPOOL_FILE_RE",
    "VALID_STREAM_KINDS",
    "LocalLogObjectStore",
    "LogObjectStore",
    "LogRecord",
    "LogStreamKind",
    "SegmentConflictError",
    "SegmentIntegrityError",
    "SegmentKey",
    "compress_zstd",
    "encode_jsonl_line",
    "iter_segment_lines",
    "parse_jsonl_line",
    "validate_safe_segment_token",
]
