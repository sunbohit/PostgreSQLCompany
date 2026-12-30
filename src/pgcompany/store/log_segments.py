"""Contention-free segmented log pipeline, Spool circuit breaker & streaming reader (TC-13).

Design invariants (Chapter 17 + Chapter 16 + Plan 02 §4.1):
1. Zero PostgreSQL writes: NEVER imports ``psycopg``; GB-scale raw LLM prompt/response logs
   stay in local spool -> zstd ``logs/<company>/<writer>/<boot>/<kind>-<seq>.jsonl.zst``.
2. Contention-free append: each ``(company_id, writer_id, boot_stamp)`` appends sequentially
   to node-local spool files with zero network blocking, sealing at ``60 s`` or ``4 MiB`` into
   atomic Zstandard segments and uploading idempotently via ``If-None-Match: *`` semantics.
3. Spool disk circuit breaker: enforces a hard physical disk ceiling (``spool_max_bytes``)
   measured directly on disk; when object storage is unreachable, evicts large ``audit_body``
   segments FIRST, preserves lightweight ``llm_usage`` summaries losslessly, and emits explicit
   ``log_spool_drop`` loss-disclosure records obeying exact record/byte conservation.
4. Zero-body diagnostic logs vs authorized audit segments: ``logging`` calls in this module
   NEVER emit prompt/response bodies, tool argument values, or credentials (even at ``DEBUG``),
   while authorized ``audit_body`` segments preserve verbatim raw LLM responses for Chapter 16
   post-hoc verification.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pgcompany.store._log_object_store import (
    OPEN_SPOOL_FILE_RE,
    SEALED_SPOOL_FILE_RE,
    VALID_STREAM_KINDS,
    LocalLogObjectStore,
    LogObjectStore,
    LogRecord,
    LogStreamKind,
    SegmentConflictError,
    SegmentIntegrityError,
    SegmentKey,
    compress_zstd,
    encode_jsonl_line,
    iter_segment_lines,
    validate_safe_segment_token,
)
from pgcompany.store._log_reader import (
    LogSegmentReader,
    ZeroBodyDiagnosticAuditError,
    assert_zero_body_diagnostic_logs,
    build_llm_audit_hook,
)

logger = logging.getLogger("pgcompany.store.log_segments")

DEFAULT_MAX_SEGMENT_BYTES: int = 4 * 1024 * 1024  # 4 MiB
DEFAULT_MAX_SEGMENT_AGE_SECONDS: float = 60.0
DEFAULT_SPOOL_MAX_BYTES: int = 256 * 1024 * 1024  # 256 MiB
_DROP_COALESCE_FLUSH_COUNT: int = 32
_EVICTION_STREAM_ORDER: tuple[LogStreamKind, ...] = ("audit_body", "system_event")

ClockFn = Callable[[], float]
WallNowFn = Callable[[], datetime]


@dataclass(frozen=True)
class SpoolConfig:
    """Configuration controlling segment sealing thresholds and Spool disk quota."""

    max_segment_bytes: int = DEFAULT_MAX_SEGMENT_BYTES
    max_segment_age_seconds: float = DEFAULT_MAX_SEGMENT_AGE_SECONDS
    spool_max_bytes: int = DEFAULT_SPOOL_MAX_BYTES
    usage_reserve_bytes: int | None = None
    zstd_level: int = 3

    def __post_init__(self) -> None:
        if type(self.max_segment_bytes) is not int or self.max_segment_bytes < 256:
            raise ValueError("SpoolConfig.max_segment_bytes must be >= 256")
        if self.max_segment_age_seconds <= 0.0:
            raise ValueError("SpoolConfig.max_segment_age_seconds must be > 0.0")
        if type(self.spool_max_bytes) is not int or self.spool_max_bytes < 4_096:
            raise ValueError("SpoolConfig.spool_max_bytes must be >= 4096")
        if not (1 <= self.zstd_level <= 22):
            raise ValueError("SpoolConfig.zstd_level must be in [1, 22]")

    @property
    def effective_usage_reserve_bytes(self) -> int:
        if self.usage_reserve_bytes is not None:
            return max(2_048, min(self.usage_reserve_bytes, self.spool_max_bytes // 2))
        return max(4_096, min(64 * 1024, self.spool_max_bytes // 4))

    @property
    def audit_body_budget_bytes(self) -> int:
        return max(0, self.spool_max_bytes - self.effective_usage_reserve_bytes)


@dataclass(frozen=True)
class UploadSummary:
    uploaded_new: int
    uploaded_idempotent: int
    failed_count: int
    remaining_sealed: int


@dataclass
class _OpenSpoolHandle:
    company_id: UUID
    stream_kind: LogStreamKind
    seq: int
    path: Path
    opened_mono: float
    record_count: int = 0
    byte_size: int = 0


@dataclass
class _PendingDropAccumulator:
    dropped_records: int = 0
    dropped_bytes: int = 0
    first_emitted: bool = False


def _default_boot_stamp() -> str:
    now = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{now}-{uuid.uuid4().hex[:8]}"


def _default_wall_now() -> datetime:
    return datetime.now(UTC)


class LogSegmentWriter:
    """Thread-safe local-spool segmented log writer with disk circuit breaker & zstd sealing."""

    def __init__(
        self,
        *,
        spool_dir: str | Path,
        object_store: LogObjectStore,
        writer_id: str,
        boot_stamp: str | None = None,
        config: SpoolConfig | None = None,
        clock: ClockFn = time.monotonic,
        wall_now: WallNowFn = _default_wall_now,
    ) -> None:
        self._spool_dir = Path(spool_dir).resolve()
        self._spool_dir.mkdir(parents=True, exist_ok=True)
        self._object_store = object_store
        self._writer_id = validate_safe_segment_token(writer_id, "writer_id")
        self._boot_stamp = validate_safe_segment_token(
            boot_stamp or _default_boot_stamp(), "boot_stamp"
        )
        self._cfg = config or SpoolConfig()
        self._clock = clock
        self._wall_now = wall_now

        self._lock = threading.Lock()
        self._upload_lock = threading.Lock()
        self._next_seq_by_company: dict[UUID, int] = {}
        self._open_handles: dict[tuple[UUID, LogStreamKind], _OpenSpoolHandle] = {}
        self._pending_drops: dict[tuple[UUID, LogStreamKind], _PendingDropAccumulator] = {}

        # Cumulative metrics for verification & observability
        self.total_dropped_records: int = 0
        self.total_dropped_bytes: int = 0
        self.total_disclosure_events: int = 0

    @property
    def spool_dir(self) -> Path:
        return self._spool_dir

    @property
    def writer_id(self) -> str:
        return self._writer_id

    @property
    def boot_stamp(self) -> str:
        return self._boot_stamp

    def current_spool_bytes(self) -> int:
        """Measure actual physical bytes currently occupied on disk under ``spool_dir``."""
        total = 0
        if not self._spool_dir.is_dir():
            return 0
        for p in self._spool_dir.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except FileNotFoundError:
                    continue
        return total

    def _allocate_seq_locked(self, company_id: UUID) -> int:
        seq = self._next_seq_by_company.get(company_id, 0) + 1
        self._next_seq_by_company[company_id] = seq
        return seq

    def _company_boot_dir(self, company_id: UUID) -> Path:
        d = self._spool_dir / str(company_id) / self._writer_id / self._boot_stamp
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _get_or_open_handle_locked(
        self, company_id: UUID, stream_kind: LogStreamKind
    ) -> _OpenSpoolHandle:
        key = (company_id, stream_kind)
        handle = self._open_handles.get(key)
        if handle is not None and handle.path.is_file():
            return handle
        seq = self._allocate_seq_locked(company_id)
        boot_dir = self._company_boot_dir(company_id)
        path = boot_dir / f"open-{stream_kind}-{seq:08d}.jsonl"
        path.touch(exist_ok=True)
        handle = _OpenSpoolHandle(
            company_id=company_id,
            stream_kind=stream_kind,
            seq=seq,
            path=path,
            opened_mono=self._clock(),
        )
        self._open_handles[key] = handle
        return handle

    def _write_line_raw_locked(
        self,
        *,
        company_id: UUID,
        stream_kind: LogStreamKind,
        record_type: str,
        payload: Mapping[str, Any],
        ts_utc: datetime,
    ) -> int:
        line = encode_jsonl_line(
            ts_utc=ts_utc,
            company_id=company_id,
            writer_id=self._writer_id,
            boot_stamp=self._boot_stamp,
            stream_kind=stream_kind,
            record_type=record_type,
            payload=payload,
        )
        handle = self._get_or_open_handle_locked(company_id, stream_kind)
        with handle.path.open("ab") as fh:
            fh.write(line)
            fh.flush()
        handle.record_count += 1
        handle.byte_size += len(line)

        age = self._clock() - handle.opened_mono
        if (
            handle.byte_size >= self._cfg.max_segment_bytes
            or age >= self._cfg.max_segment_age_seconds
        ):
            self._seal_handle_locked(handle)
        return len(line)

    def _seal_handle_locked(self, handle: _OpenSpoolHandle) -> Path | None:
        key = (handle.company_id, handle.stream_kind)
        if self._open_handles.get(key) is handle:
            del self._open_handles[key]
        if not handle.path.is_file():
            return None
        raw_bytes = handle.path.read_bytes()
        if not raw_bytes:
            handle.path.unlink(missing_ok=True)
            return None

        compressed = compress_zstd(raw_bytes, level=self._cfg.zstd_level)
        sealed_path = handle.path.parent / f"sealed-{handle.stream_kind}-{handle.seq:08d}.jsonl.zst"
        fd, tmp_name = tempfile.mkstemp(prefix=".seal-tmp-", dir=str(handle.path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(compressed)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, sealed_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        handle.path.unlink(missing_ok=True)

        # Strictly metadata-only diagnostic log (ZERO body/credentials even at DEBUG!)
        logger.debug(
            "log_segment_sealed company=%s writer=%s boot=%s stream=%s seq=%d "
            "records=%d raw_bytes=%d zstd_bytes=%d",
            handle.company_id,
            self._writer_id,
            self._boot_stamp,
            handle.stream_kind,
            handle.seq,
            handle.record_count,
            len(raw_bytes),
            len(compressed),
        )
        return sealed_path

    def _emit_drop_disclosure_locked(
        self,
        *,
        company_id: UUID,
        dropped_stream_kind: LogStreamKind,
        dropped_records: int,
        dropped_bytes: int,
        dropped_segments: Sequence[str],
        spool_bytes_before: int,
        spool_bytes_after: int,
        ts_utc: datetime,
    ) -> None:
        if dropped_records <= 0 and dropped_bytes <= 0:
            return
        self.total_dropped_records += dropped_records
        self.total_dropped_bytes += dropped_bytes
        self.total_disclosure_events += 1
        disclosure_payload: dict[str, Any] = {
            "dropped_stream_kind": dropped_stream_kind,
            "dropped_records": dropped_records,
            "dropped_bytes": dropped_bytes,
            "dropped_segments": list(dropped_segments),
            "spool_bytes_before": spool_bytes_before,
            "spool_bytes_after": spool_bytes_after,
            "spool_max_bytes": self._cfg.spool_max_bytes,
            "reason": "spool_quota_exceeded",
        }
        self._write_line_raw_locked(
            company_id=company_id,
            stream_kind="llm_usage",
            record_type="log_spool_drop",
            payload=disclosure_payload,
            ts_utc=ts_utc,
        )
        logger.warning(
            "log_spool_drop company=%s stream=%s dropped_records=%d dropped_bytes=%d "
            "spool_after=%d spool_max=%d",
            company_id,
            dropped_stream_kind,
            dropped_records,
            dropped_bytes,
            spool_bytes_after,
            self._cfg.spool_max_bytes,
        )

    def _flush_pending_drops_locked(
        self,
        company_id: UUID | None = None,
        stream_kind: LogStreamKind | None = None,
    ) -> None:
        now_ts = self._wall_now()
        keys = [
            k
            for k in self._pending_drops
            if (company_id is None or k[0] == company_id)
            and (stream_kind is None or k[1] == stream_kind)
        ]
        for cid, sk in keys:
            acc = self._pending_drops.get((cid, sk))
            if acc is None or (acc.dropped_records == 0 and acc.dropped_bytes == 0):
                continue
            cur_bytes = self.current_spool_bytes()
            recs, nbytes = acc.dropped_records, acc.dropped_bytes
            acc.dropped_records = 0
            acc.dropped_bytes = 0
            self._emit_drop_disclosure_locked(
                company_id=cid,
                dropped_stream_kind=sk,
                dropped_records=recs,
                dropped_bytes=nbytes,
                dropped_segments=(),
                spool_bytes_before=cur_bytes,
                spool_bytes_after=cur_bytes,
                ts_utc=now_ts,
            )

    def _list_evictable_spool_files_locked(
        self, stream_kind: LogStreamKind
    ) -> list[tuple[float, Path, UUID, int]]:
        """List oldest sealed spool files of ``stream_kind`` across all companies."""
        items: list[tuple[float, Path, UUID, int]] = []
        for p in self._spool_dir.rglob(f"sealed-{stream_kind}-*.jsonl.zst"):
            if not p.is_file():
                continue
            try:
                st = p.stat()
                rel_parts = p.relative_to(self._spool_dir).parts
                cid = UUID(rel_parts[0])
            except (FileNotFoundError, ValueError, IndexError):
                continue
            items.append((st.st_mtime, p, cid, st.st_size))
        items.sort(key=lambda item: (item[0], str(item[1])))
        return items

    def _count_zst_lines(self, path: Path) -> int:
        try:
            raw = path.read_bytes()
            return sum(1 for ln in iter_segment_lines(path.name, raw) if ln.strip())
        except Exception:
            return 1

    def _evict_low_priority_for_quota_locked(
        self,
        *,
        needed_bytes: int,
        target_cap_bytes: int,
        ts_utc: datetime,
    ) -> int:
        """Evict ``audit_body`` then ``system_event`` spool files (NEVER evict ``llm_usage``)."""
        cur_bytes = self.current_spool_bytes()
        if cur_bytes + needed_bytes <= target_cap_bytes:
            return cur_bytes

        for evict_kind in _EVICTION_STREAM_ORDER:
            # 1. Evict oldest sealed segments of evict_kind first
            for _mtime, path, cid, sz in self._list_evictable_spool_files_locked(evict_kind):
                if cur_bytes + needed_bytes <= target_cap_bytes:
                    return cur_bytes
                before = cur_bytes
                rec_cnt = self._count_zst_lines(path)
                seg_name = path.name
                path.unlink(missing_ok=True)
                cur_bytes = self.current_spool_bytes()
                self._emit_drop_disclosure_locked(
                    company_id=cid,
                    dropped_stream_kind=evict_kind,
                    dropped_records=rec_cnt,
                    dropped_bytes=sz,
                    dropped_segments=(seg_name,),
                    spool_bytes_before=before,
                    spool_bytes_after=cur_bytes,
                    ts_utc=ts_utc,
                )

            if cur_bytes + needed_bytes <= target_cap_bytes:
                return cur_bytes

            # 2. If still over quota, evict open spool files of evict_kind
            open_handles = [h for h in self._open_handles.values() if h.stream_kind == evict_kind]
            open_handles.sort(key=lambda h: (h.opened_mono, h.seq))
            for handle in open_handles:
                if cur_bytes + needed_bytes <= target_cap_bytes:
                    return cur_bytes
                before = cur_bytes
                key = (handle.company_id, handle.stream_kind)
                self._open_handles.pop(key, None)
                sz = handle.path.stat().st_size if handle.path.is_file() else handle.byte_size
                rec_cnt = handle.record_count
                seg_name = handle.path.name
                handle.path.unlink(missing_ok=True)
                cur_bytes = self.current_spool_bytes()
                self._emit_drop_disclosure_locked(
                    company_id=handle.company_id,
                    dropped_stream_kind=evict_kind,
                    dropped_records=rec_cnt,
                    dropped_bytes=sz,
                    dropped_segments=(seg_name,),
                    spool_bytes_before=before,
                    spool_bytes_after=cur_bytes,
                    ts_utc=ts_utc,
                )
        return cur_bytes

    def append(
        self,
        *,
        company_id: UUID,
        stream_kind: LogStreamKind,
        record_type: str,
        payload: Mapping[str, Any],
        ts_utc: datetime | None = None,
    ) -> bool:
        """Append one record to local spool (zero network I/O).

        Returns ``True`` if persisted to spool, or ``False`` if dropped by the Spool disk
        circuit breaker (with a mandatory ``log_spool_drop`` disclosure recorded in
        ``llm_usage``). ``llm_usage`` records are NEVER dropped.
        """
        if stream_kind not in VALID_STREAM_KINDS:
            raise ValueError(f"Unsupported stream_kind={stream_kind!r}")
        if not record_type.strip():
            raise ValueError("record_type must be non-empty")
        eff_ts = ts_utc or self._wall_now()

        line = encode_jsonl_line(
            ts_utc=eff_ts,
            company_id=company_id,
            writer_id=self._writer_id,
            boot_stamp=self._boot_stamp,
            stream_kind=stream_kind,
            record_type=record_type,
            payload=payload,
        )
        line_len = len(line)

        with self._lock:
            if stream_kind == "llm_usage":
                self._evict_low_priority_for_quota_locked(
                    needed_bytes=line_len,
                    target_cap_bytes=self._cfg.spool_max_bytes,
                    ts_utc=eff_ts,
                )
                handle = self._get_or_open_handle_locked(company_id, "llm_usage")
                with handle.path.open("ab") as fh:
                    fh.write(line)
                    fh.flush()
                handle.record_count += 1
                handle.byte_size += line_len
                if (
                    handle.byte_size >= self._cfg.max_segment_bytes
                    or (self._clock() - handle.opened_mono) >= self._cfg.max_segment_age_seconds
                ):
                    self._seal_handle_locked(handle)
                return True

            body_cap = self._cfg.audit_body_budget_bytes
            cur_bytes = self._evict_low_priority_for_quota_locked(
                needed_bytes=line_len,
                target_cap_bytes=body_cap,
                ts_utc=eff_ts,
            )
            if cur_bytes + line_len > body_cap:
                acc = self._pending_drops.setdefault(
                    (company_id, stream_kind), _PendingDropAccumulator()
                )
                acc.dropped_records += 1
                acc.dropped_bytes += line_len
                if not acc.first_emitted or acc.dropped_records >= _DROP_COALESCE_FLUSH_COUNT:
                    acc.first_emitted = True
                    self._flush_pending_drops_locked(company_id, stream_kind)
                return False

            handle = self._get_or_open_handle_locked(company_id, stream_kind)
            with handle.path.open("ab") as fh:
                fh.write(line)
                fh.flush()
            handle.record_count += 1
            handle.byte_size += line_len
            if (
                handle.byte_size >= self._cfg.max_segment_bytes
                or (self._clock() - handle.opened_mono) >= self._cfg.max_segment_age_seconds
            ):
                self._seal_handle_locked(handle)
            return True

    def seal_open_segments(self, *, only_expired: bool = False) -> tuple[Path, ...]:
        """Seal open spool segments into atomic ``.jsonl.zst`` files ready for upload."""
        sealed: list[Path] = []
        with self._lock:
            if not only_expired:
                self._flush_pending_drops_locked()
            now_mono = self._clock()
            handles = list(self._open_handles.values())
            for handle in handles:
                expired = (now_mono - handle.opened_mono) >= self._cfg.max_segment_age_seconds
                oversize = handle.byte_size >= self._cfg.max_segment_bytes
                if only_expired and not (expired or oversize):
                    continue
                out = self._seal_handle_locked(handle)
                if out is not None:
                    sealed.append(out)
        return tuple(sealed)

    def recover_unsealed_spool(self) -> tuple[Path, ...]:
        """Recover leftover ``open-*.jsonl`` files from crashed prior boots (skipping torn EOF)."""
        recovered: list[Path] = []
        with self._lock:
            active_paths = {h.path.resolve() for h in self._open_handles.values()}
            for path in sorted(self._spool_dir.rglob("open-*.jsonl")):
                if not path.is_file() or path.resolve() in active_paths:
                    continue
                m = OPEN_SPOOL_FILE_RE.match(path.name)
                if m is None:
                    continue
                stream_kind_s, seq_s = m.group(1), m.group(2)
                valid_lines: list[bytes] = []
                for raw_line in path.read_bytes().splitlines():
                    if not raw_line.strip():
                        continue
                    try:
                        parsed = json.loads(raw_line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        # Torn trailing partial line from abrupt process crash — skip cleanly
                        continue
                    if isinstance(parsed, dict):
                        valid_lines.append(raw_line + b"\n")
                if not valid_lines:
                    path.unlink(missing_ok=True)
                    continue
                compressed = compress_zstd(b"".join(valid_lines), level=self._cfg.zstd_level)
                sealed_path = path.parent / f"sealed-{stream_kind_s}-{seq_s}.jsonl.zst"
                fd, tmp_name = tempfile.mkstemp(prefix=".rec-tmp-", dir=str(path.parent))
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(compressed)
                        fh.flush()
                        os.fsync(fh.fileno())
                    os.replace(tmp_path, sealed_path)
                finally:
                    tmp_path.unlink(missing_ok=True)
                path.unlink(missing_ok=True)
                recovered.append(sealed_path)
        return tuple(recovered)

    def _discover_sealed_spool_files_locked(self) -> list[tuple[int, Path, SegmentKey]]:
        """Discover all sealed local spool segments prioritizing ``llm_usage`` BEFORE bodies."""
        priority = {"llm_usage": 0, "system_event": 1, "audit_body": 2}
        items: list[tuple[int, Path, SegmentKey]] = []
        for path in sorted(self._spool_dir.rglob("sealed-*.jsonl.zst")):
            if not path.is_file():
                continue
            try:
                rel_parts = path.relative_to(self._spool_dir).parts
                if len(rel_parts) != 4:
                    continue
                cid = UUID(rel_parts[0])
                w_id, b_stamp, fname = rel_parts[1], rel_parts[2], rel_parts[3]
                m = SEALED_SPOOL_FILE_RE.match(fname)
                if m is None:
                    continue
                kind_s = m.group(1)
                sk: LogStreamKind = (
                    "llm_usage"
                    if kind_s == "llm_usage"
                    else ("audit_body" if kind_s == "audit_body" else "system_event")
                )
                seg_key = SegmentKey.build(
                    company_id=cid,
                    writer_id=w_id,
                    boot_stamp=b_stamp,
                    stream_kind=sk,
                    seq=int(m.group(2)),
                )
            except (ValueError, IndexError):
                continue
            items.append((priority[sk], path, seg_key))
        items.sort(key=lambda t: (t[0], t[2].rel_path))
        return items

    def upload_sealed_segments(self) -> UploadSummary:
        """Upload all sealed local spool segments idempotently and unlink on confirmation.

        Serialized by ``_upload_lock`` (separate from ``_lock``) so concurrent threads never
        double-upload or hit Windows ``STATUS_DELETE_PENDING`` while ``append()`` stays
        100% non-blocking on network I/O.
        """
        with self._upload_lock:
            with self._lock:
                self._flush_pending_drops_locked()
                # Seal any llm_usage handle holding newly flushed drop disclosures
                for key, handle in list(self._open_handles.items()):
                    if (
                        key[1] == "llm_usage"
                        and handle.record_count > 0
                        and (self._clock() - handle.opened_mono)
                        >= self._cfg.max_segment_age_seconds
                    ):
                        self._seal_handle_locked(handle)
                pending = self._discover_sealed_spool_files_locked()

            uploaded_new = 0
            uploaded_idem = 0
            failed = 0
            for _prio, local_path, seg_key in pending:
                try:
                    data = local_path.read_bytes()
                except (FileNotFoundError, PermissionError):
                    # Concurrently evicted by Spool disk circuit breaker; skip safely.
                    continue
                try:
                    created = self._object_store.put_if_absent(seg_key.rel_path, data)
                except SegmentConflictError:
                    raise
                except Exception as exc:
                    failed += 1
                    logger.debug(
                        "log_segment_upload_deferred path=%s err=%s",
                        seg_key.rel_path,
                        type(exc).__name__,
                    )
                    continue
                with contextlib.suppress(PermissionError):
                    local_path.unlink(missing_ok=True)
                if created:
                    uploaded_new += 1
                else:
                    uploaded_idem += 1
                logger.debug(
                    "log_segment_uploaded path=%s bytes=%d created=%s",
                    seg_key.rel_path,
                    len(data),
                    created,
                )

            with self._lock:
                remaining = len(self._discover_sealed_spool_files_locked())
            return UploadSummary(
                uploaded_new=uploaded_new,
                uploaded_idempotent=uploaded_idem,
                failed_count=failed,
                remaining_sealed=remaining,
            )

    async def aupload_sealed_segments(self) -> UploadSummary:
        """Async wrapper offloading sealed segment uploads onto a worker thread."""
        return await asyncio.to_thread(self.upload_sealed_segments)

    def flush(self) -> UploadSummary:
        """Flush pending drop disclosures, seal all open segments, and upload them."""
        self.seal_open_segments(only_expired=False)
        return self.upload_sealed_segments()

    async def aflush(self) -> UploadSummary:
        """Async flush sealing all open segments and uploading them off the event loop."""
        return await asyncio.to_thread(self.flush)

    def close(self) -> UploadSummary:
        """Seal and attempt final upload of all remaining open segments."""
        return self.flush()


__all__ = [
    "DEFAULT_MAX_SEGMENT_AGE_SECONDS",
    "DEFAULT_MAX_SEGMENT_BYTES",
    "DEFAULT_SPOOL_MAX_BYTES",
    "LocalLogObjectStore",
    "LogObjectStore",
    "LogRecord",
    "LogSegmentReader",
    "LogSegmentWriter",
    "LogStreamKind",
    "SegmentConflictError",
    "SegmentIntegrityError",
    "SegmentKey",
    "SpoolConfig",
    "UploadSummary",
    "ZeroBodyDiagnosticAuditError",
    "assert_zero_body_diagnostic_logs",
    "build_llm_audit_hook",
]
