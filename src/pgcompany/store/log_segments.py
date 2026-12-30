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
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from pgcompany.contracts.config import StorageConfig
from pgcompany.store._log_object_store import (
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
    validate_safe_segment_token,
)
from pgcompany.store._log_reader import (
    LogSegmentReader,
    SegmentLLMAuditHook,
    ZeroBodyDiagnosticAuditError,
    assert_zero_body_diagnostic_logs,
    build_llm_audit_hook,
)
from pgcompany.store._log_spool import (
    DEFAULT_MAX_SEGMENT_AGE_SECONDS,
    DEFAULT_MAX_SEGMENT_BYTES,
    DEFAULT_SPOOL_MAX_BYTES,
    EVICTION_STREAM_ORDER,
    SEAL_OVERHEAD_BYTES,
    OpenSpoolHandle,
    PendingDropAccumulator,
    SealedSpoolMeta,
    SpoolConfig,
    UploadSummary,
    allowed_evict_streams_for,
    atomic_write_sealed_zst,
    count_zst_lines,
    default_boot_stamp,
    default_wall_now,
    list_prioritized_sealed_segments,
    measure_physical_spool_bytes,
    recover_single_open_spool_file,
    scan_initial_spool_state,
)

logger = logging.getLogger("pgcompany.store.log_segments")

ClockFn = Callable[[], float]
WallNowFn = Callable[[], datetime]


class LogSegmentWriter:
    """Thread-safe local-spool segmented log writer with disk circuit breaker & zstd sealing."""

    def __init__(
        self,
        *,
        spool_dir: str | Path,
        object_store: LogObjectStore,
        writer_id: str,
        boot_stamp: str | None = None,
        resume_remote_seq: bool | None = None,
        config: SpoolConfig | None = None,
        clock: ClockFn = time.monotonic,
        wall_now: WallNowFn = default_wall_now,
        _on_seal_tmp_written: Callable[[Path], None] | None = None,
    ) -> None:
        self._spool_dir = Path(spool_dir).resolve()
        self._spool_dir.mkdir(parents=True, exist_ok=True)
        self._object_store = object_store
        self._writer_id = validate_safe_segment_token(writer_id, "writer_id")
        explicit_boot = boot_stamp is not None
        self._boot_stamp = validate_safe_segment_token(
            boot_stamp or default_boot_stamp(), "boot_stamp"
        )
        should_resume_remote = explicit_boot if resume_remote_seq is None else resume_remote_seq
        self._cfg = config or SpoolConfig()
        self._clock = clock
        self._wall_now = wall_now
        self._on_seal_tmp_written = _on_seal_tmp_written

        self._lock = threading.Lock()
        self._upload_lock = threading.Lock()
        self._open_handles: dict[tuple[UUID, LogStreamKind], OpenSpoolHandle] = {}
        self._in_flight_uploads: set[Path] = set()
        self._pending_drops: dict[tuple[UUID, LogStreamKind], PendingDropAccumulator] = {}
        self._last_auto_ts: dict[tuple[UUID, LogStreamKind], datetime] = {}

        # Cumulative metrics for verification & observability (updated immediately on drop)
        self.total_dropped_records: int = 0
        self.total_dropped_bytes: int = 0
        self.total_disclosure_events: int = 0

        (
            self._tracked_spool_bytes,
            self._sealed_index,
            self._next_seq_by_company,
            self._sealed_order_counter,
        ) = scan_initial_spool_state(
            spool_dir=self._spool_dir,
            object_store=self._object_store,
            writer_id=self._writer_id,
            boot_stamp=self._boot_stamp,
            resume_remote_seq=should_resume_remote,
        )

    @classmethod
    def from_storage_config(
        cls,
        storage_cfg: StorageConfig,
        *,
        object_store: LogObjectStore,
        writer_id: str,
        boot_stamp: str | None = None,
        resume_remote_seq: bool | None = None,
        max_segment_bytes: int = DEFAULT_MAX_SEGMENT_BYTES,
        max_segment_age_seconds: float = DEFAULT_MAX_SEGMENT_AGE_SECONDS,
        clock: ClockFn = time.monotonic,
        wall_now: WallNowFn = default_wall_now,
    ) -> LogSegmentWriter:
        """Construct a ``LogSegmentWriter`` directly from ``AppConfig.storage``."""
        return cls(
            spool_dir=storage_cfg.log_spool_dir,
            object_store=object_store,
            writer_id=writer_id,
            boot_stamp=boot_stamp,
            resume_remote_seq=resume_remote_seq,
            config=SpoolConfig(
                max_segment_bytes=max_segment_bytes,
                max_segment_age_seconds=max_segment_age_seconds,
                spool_max_bytes=storage_cfg.log_spool_max_bytes,
            ),
            clock=clock,
            wall_now=wall_now,
        )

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
        return measure_physical_spool_bytes(self._spool_dir)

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
    ) -> OpenSpoolHandle:
        key = (company_id, stream_kind)
        handle = self._open_handles.get(key)
        if handle is not None and handle.path.is_file():
            return handle
        seq = self._allocate_seq_locked(company_id)
        boot_dir = self._company_boot_dir(company_id)
        path = boot_dir / f"open-{stream_kind}-{seq:08d}.jsonl"
        path.touch(exist_ok=True)
        handle = OpenSpoolHandle(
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
        self._tracked_spool_bytes += len(line)

        age = self._clock() - handle.opened_mono
        if (
            handle.byte_size >= self._cfg.effective_max_segment_bytes
            or age >= self._cfg.max_segment_age_seconds
            or (
                stream_kind == "llm_usage"
                and self._tracked_spool_bytes >= (self._cfg.spool_max_bytes * 3) // 4
                and handle.byte_size >= 1_024
            )
        ):
            self._seal_handle_locked(handle)
        return len(line)

    def _seal_handle_locked(self, handle: OpenSpoolHandle) -> Path | None:
        key = (handle.company_id, handle.stream_kind)
        if self._open_handles.get(key) is handle:
            del self._open_handles[key]
        if not handle.path.is_file():
            return None
        raw_bytes = handle.path.read_bytes()
        raw_len = len(raw_bytes)
        if not raw_bytes:
            handle.path.unlink(missing_ok=True)
            return None

        compressed = compress_zstd(raw_bytes, level=self._cfg.zstd_level)
        comp_len = len(compressed)

        # Ensure transient peak (existing_spool + .seal-tmp-*) stays within spool_max_bytes!
        if self._tracked_spool_bytes + comp_len > self._cfg.spool_max_bytes:
            self._evict_low_priority_for_quota_locked(
                needed_bytes=comp_len,
                target_cap_bytes=self._cfg.spool_max_bytes,
                ts_utc=self._wall_now(),
                allowed_evict_streams=allowed_evict_streams_for(handle.stream_kind),
            )

        # If a non-usage segment still breaches quota after evicting all lower-priority data,
        # drop & disclose this open handle cleanly rather than overflowing spool_max_bytes.
        if (
            handle.stream_kind != "llm_usage"
            and self._tracked_spool_bytes + comp_len > self._cfg.spool_max_bytes
        ):
            before = self._tracked_spool_bytes
            handle.path.unlink(missing_ok=True)
            self._tracked_spool_bytes = max(0, self._tracked_spool_bytes - raw_len)
            self._emit_drop_disclosure_locked(
                company_id=handle.company_id,
                dropped_stream_kind=handle.stream_kind,
                dropped_records=handle.record_count,
                dropped_bytes=raw_len,
                dropped_segments=(handle.path.name,),
                spool_bytes_before=before,
                spool_bytes_after=self._tracked_spool_bytes,
                ts_utc=self._wall_now(),
            )
            return None

        sealed_path = (
            handle.path.parent / f"sealed-{handle.stream_kind}-{handle.seq:08d}.jsonl.zst"
        ).resolve()
        atomic_write_sealed_zst(
            parent_dir=handle.path.parent,
            sealed_path=sealed_path,
            compressed=compressed,
            on_tmp_written=self._on_seal_tmp_written,
        )
        handle.path.unlink(missing_ok=True)

        self._tracked_spool_bytes = max(0, self._tracked_spool_bytes - raw_len + comp_len)
        self._sealed_order_counter += 1
        self._sealed_index[sealed_path] = SealedSpoolMeta(
            path=sealed_path,
            company_id=handle.company_id,
            writer_id=self._writer_id,
            boot_stamp=self._boot_stamp,
            stream_kind=handle.stream_kind,
            seq=handle.seq,
            byte_size=comp_len,
            record_count=handle.record_count,
            sealed_order=self._sealed_order_counter,
        )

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
            raw_len,
            comp_len,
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
        already_counted: bool = False,
    ) -> None:
        if dropped_records <= 0 and dropped_bytes <= 0:
            return
        if not already_counted:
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
            cur_bytes = self._tracked_spool_bytes
            recs, nbytes = acc.dropped_records, acc.dropped_bytes
            acc.dropped_records = 0
            acc.dropped_bytes = 0
            acc.first_dropped_mono = 0.0
            self._emit_drop_disclosure_locked(
                company_id=cid,
                dropped_stream_kind=sk,
                dropped_records=recs,
                dropped_bytes=nbytes,
                dropped_segments=(),
                spool_bytes_before=cur_bytes,
                spool_bytes_after=cur_bytes,
                ts_utc=now_ts,
                already_counted=True,
            )

    def _list_evictable_sealed_locked(self, stream_kind: LogStreamKind) -> list[SealedSpoolMeta]:
        """Return O(K) oldest sealed spool entries of ``stream_kind`` skipping in-flight uploads."""
        items = [
            meta
            for path, meta in self._sealed_index.items()
            if meta.stream_kind == stream_kind and path not in self._in_flight_uploads
        ]
        items.sort(key=lambda m: (m.sealed_order, m.seq, str(m.path)))
        return items

    def _evict_low_priority_for_quota_locked(
        self,
        *,
        needed_bytes: int,
        target_cap_bytes: int,
        ts_utc: datetime,
        allowed_evict_streams: Sequence[LogStreamKind] = EVICTION_STREAM_ORDER,
    ) -> int:
        """Evict lower-priority spool files (NEVER evicting ``llm_usage`` or in-flight uploads)."""
        if self._tracked_spool_bytes + needed_bytes <= target_cap_bytes:
            return self._tracked_spool_bytes

        for evict_kind in allowed_evict_streams:
            for meta in self._list_evictable_sealed_locked(evict_kind):
                if self._tracked_spool_bytes + needed_bytes <= target_cap_bytes:
                    return self._tracked_spool_bytes
                if meta.path in self._in_flight_uploads or meta.path not in self._sealed_index:
                    continue
                before = self._tracked_spool_bytes
                rec_cnt = (
                    meta.record_count
                    if meta.record_count is not None
                    else count_zst_lines(meta.path)
                )
                seg_name = meta.path.name
                sz = meta.byte_size
                self._sealed_index.pop(meta.path, None)
                meta.path.unlink(missing_ok=True)
                self._tracked_spool_bytes = max(0, self._tracked_spool_bytes - sz)
                self._emit_drop_disclosure_locked(
                    company_id=meta.company_id,
                    dropped_stream_kind=evict_kind,
                    dropped_records=rec_cnt,
                    dropped_bytes=sz,
                    dropped_segments=(seg_name,),
                    spool_bytes_before=before,
                    spool_bytes_after=self._tracked_spool_bytes,
                    ts_utc=ts_utc,
                )

            if self._tracked_spool_bytes + needed_bytes <= target_cap_bytes:
                return self._tracked_spool_bytes

            open_handles = [h for h in self._open_handles.values() if h.stream_kind == evict_kind]
            open_handles.sort(key=lambda h: (h.opened_mono, h.seq))
            for handle in open_handles:
                if self._tracked_spool_bytes + needed_bytes <= target_cap_bytes:
                    return self._tracked_spool_bytes
                before = self._tracked_spool_bytes
                key = (handle.company_id, handle.stream_kind)
                self._open_handles.pop(key, None)
                sz = handle.byte_size
                rec_cnt = handle.record_count
                seg_name = handle.path.name
                handle.path.unlink(missing_ok=True)
                self._tracked_spool_bytes = max(0, self._tracked_spool_bytes - sz)
                self._emit_drop_disclosure_locked(
                    company_id=handle.company_id,
                    dropped_stream_kind=evict_kind,
                    dropped_records=rec_cnt,
                    dropped_bytes=sz,
                    dropped_segments=(seg_name,),
                    spool_bytes_before=before,
                    spool_bytes_after=self._tracked_spool_bytes,
                    ts_utc=ts_utc,
                )
        return self._tracked_spool_bytes

    def _monotonic_wall_ts_locked(self, company_id: UUID, stream_kind: LogStreamKind) -> datetime:
        """Assign a non-decreasing wall timestamp under ``_lock`` for per-channel seq order."""
        key = (company_id, stream_kind)
        now = self._wall_now()
        prev = self._last_auto_ts.get(key)
        if prev is not None and now < prev:
            now = prev
        self._last_auto_ts[key] = now
        return now

    def append(
        self,
        *,
        company_id: UUID,
        stream_kind: LogStreamKind,
        record_type: str,
        payload: Mapping[str, Any],
        ts_utc: datetime | None = None,
    ) -> bool:
        """Append one record to local spool (O(1) hot path, zero network I/O).

        Returns ``True`` if persisted to spool, or ``False`` if dropped by the Spool disk
        circuit breaker (with a mandatory ``log_spool_drop`` disclosure recorded in
        ``llm_usage``). ``llm_usage`` records are NEVER dropped.
        """
        if stream_kind not in VALID_STREAM_KINDS:
            raise ValueError(f"Unsupported stream_kind={stream_kind!r}")
        if not record_type.strip():
            raise ValueError("record_type must be non-empty")
        eff_max_seg = self._cfg.effective_max_segment_bytes
        allowed_evict = allowed_evict_streams_for(stream_kind)

        with self._lock:
            eff_ts = (
                ts_utc
                if ts_utc is not None
                else self._monotonic_wall_ts_locked(company_id, stream_kind)
            )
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
            now_mono = self._clock()
            if stream_kind == "llm_usage":
                self._evict_low_priority_for_quota_locked(
                    needed_bytes=line_len,
                    target_cap_bytes=self._cfg.spool_max_bytes,
                    ts_utc=eff_ts,
                    allowed_evict_streams=EVICTION_STREAM_ORDER,
                )
                handle = self._get_or_open_handle_locked(company_id, "llm_usage")
                with handle.path.open("ab") as fh:
                    fh.write(line)
                    fh.flush()
                handle.record_count += 1
                handle.byte_size += line_len
                self._tracked_spool_bytes += line_len
                under_pressure = self._tracked_spool_bytes >= (self._cfg.spool_max_bytes * 3) // 4
                if (
                    handle.byte_size >= eff_max_seg
                    or (now_mono - handle.opened_mono) >= self._cfg.max_segment_age_seconds
                    or (under_pressure and handle.byte_size >= 1_024)
                ):
                    self._seal_handle_locked(handle)
                return True

            body_cap = self._cfg.audit_body_budget_bytes
            existing = self._open_handles.get((company_id, stream_kind))
            existing_bytes = existing.byte_size if existing is not None else 0
            will_seal = (existing_bytes + line_len) >= eff_max_seg or (
                existing is not None
                and (now_mono - existing.opened_mono) >= self._cfg.max_segment_age_seconds
            )
            seal_headroom = (existing_bytes + line_len + SEAL_OVERHEAD_BYTES) if will_seal else 0

            self._evict_low_priority_for_quota_locked(
                needed_bytes=line_len,
                target_cap_bytes=body_cap,
                ts_utc=eff_ts,
                allowed_evict_streams=allowed_evict,
            )
            if seal_headroom > 0:
                self._evict_low_priority_for_quota_locked(
                    needed_bytes=line_len + seal_headroom,
                    target_cap_bytes=self._cfg.spool_max_bytes,
                    ts_utc=eff_ts,
                    allowed_evict_streams=allowed_evict,
                )

            existing_after = self._open_handles.get((company_id, stream_kind))
            existing_after_bytes = existing_after.byte_size if existing_after is not None else 0
            will_seal_after = (existing_after_bytes + line_len) >= eff_max_seg
            seal_headroom_after = (
                (existing_after_bytes + line_len + SEAL_OVERHEAD_BYTES) if will_seal_after else 0
            )

            if (
                self._tracked_spool_bytes + line_len > body_cap
                or self._tracked_spool_bytes + line_len + seal_headroom_after
                > self._cfg.spool_max_bytes
            ):
                acc = self._pending_drops.setdefault(
                    (company_id, stream_kind), PendingDropAccumulator()
                )
                if acc.dropped_records == 0:
                    acc.first_dropped_mono = now_mono
                acc.dropped_records += 1
                acc.dropped_bytes += line_len
                self.total_dropped_records += 1
                self.total_dropped_bytes += line_len
                age_exceeded = (
                    now_mono - acc.first_dropped_mono
                ) >= self._cfg.drop_coalesce_seconds
                if (
                    not acc.first_emitted
                    or acc.dropped_records >= self._cfg.drop_coalesce_count
                    or age_exceeded
                ):
                    acc.first_emitted = True
                    self._flush_pending_drops_locked(company_id, stream_kind)
                return False

            handle = self._get_or_open_handle_locked(company_id, stream_kind)
            with handle.path.open("ab") as fh:
                fh.write(line)
                fh.flush()
            handle.record_count += 1
            handle.byte_size += line_len
            self._tracked_spool_bytes += line_len
            if (
                handle.byte_size >= eff_max_seg
                or (now_mono - handle.opened_mono) >= self._cfg.max_segment_age_seconds
            ):
                self._seal_handle_locked(handle)
            return True

    def seal_open_segments(self, *, only_expired: bool = False) -> tuple[Path, ...]:
        """Seal open spool segments into atomic ``.jsonl.zst`` files ready for upload."""
        sealed: list[Path] = []
        eff_max_seg = self._cfg.effective_max_segment_bytes
        with self._lock:
            if not only_expired:
                self._flush_pending_drops_locked()
            now_mono = self._clock()
            handles = list(self._open_handles.values())
            for handle in handles:
                expired = (now_mono - handle.opened_mono) >= self._cfg.max_segment_age_seconds
                oversize = handle.byte_size >= eff_max_seg
                if only_expired and not (expired or oversize):
                    continue
                out = self._seal_handle_locked(handle)
                if out is not None:
                    sealed.append(out)
        return tuple(sealed)

    def recover_unsealed_spool(self) -> tuple[Path, ...]:
        """Recover leftover ``open-*.jsonl`` files from crashed prior boots."""
        recovered: list[Path] = []
        with self._lock:
            active_paths = {h.path.resolve() for h in self._open_handles.values()}
            for path in sorted(self._spool_dir.rglob("open-*.jsonl")):
                if not path.is_file() or path.resolve() in active_paths:
                    continue
                self._sealed_order_counter += 1
                meta = recover_single_open_spool_file(
                    path=path,
                    spool_dir=self._spool_dir,
                    zstd_level=self._cfg.zstd_level,
                    sealed_order=self._sealed_order_counter,
                )
                if meta is None:
                    continue
                self._sealed_index[meta.path] = meta
                if meta.writer_id == self._writer_id and meta.boot_stamp == self._boot_stamp:
                    self._next_seq_by_company[meta.company_id] = max(
                        self._next_seq_by_company.get(meta.company_id, 0), meta.seq
                    )
                recovered.append(meta.path)
            self._tracked_spool_bytes = measure_physical_spool_bytes(self._spool_dir)
        return tuple(recovered)

    def upload_sealed_segments(self) -> UploadSummary:
        """Upload all sealed local spool segments idempotently and unlink on confirmation.

        Serialized by ``_upload_lock`` (separate from ``_lock``) and pins each segment in
        ``_in_flight_uploads`` while uploading so concurrent Spool circuit-breaker eviction
        NEVER deletes and discloses a segment that succeeds on remote object storage.
        """
        with self._upload_lock:
            with self._lock:
                self._flush_pending_drops_locked()
                for key, handle in list(self._open_handles.items()):
                    if (
                        key[1] == "llm_usage"
                        and handle.record_count > 0
                        and (self._clock() - handle.opened_mono)
                        >= self._cfg.max_segment_age_seconds
                    ):
                        self._seal_handle_locked(handle)
                pending = list_prioritized_sealed_segments(self._sealed_index)

            uploaded_new = 0
            uploaded_idem = 0
            failed = 0
            for _prio, meta, seg_key in pending:
                local_path = meta.path
                # Atomically pin local_path in _in_flight_uploads under _lock before reading!
                with self._lock:
                    if local_path not in self._sealed_index or not local_path.is_file():
                        continue
                    self._in_flight_uploads.add(local_path)

                succeeded = False
                created = False
                data_len = 0
                try:
                    data = local_path.read_bytes()
                    data_len = len(data)
                    created = self._object_store.put_if_absent(seg_key.rel_path, data)
                    succeeded = True
                except SegmentConflictError:
                    raise
                except Exception as exc:
                    failed += 1
                    logger.debug(
                        "log_segment_upload_deferred path=%s err=%s",
                        seg_key.rel_path,
                        type(exc).__name__,
                    )
                finally:
                    with self._lock:
                        self._in_flight_uploads.discard(local_path)
                        if succeeded:
                            removed = self._sealed_index.pop(local_path, None)
                            with contextlib.suppress(PermissionError):
                                local_path.unlink(missing_ok=True)
                            sz = removed.byte_size if removed is not None else data_len
                            self._tracked_spool_bytes = max(0, self._tracked_spool_bytes - sz)

                if succeeded:
                    if created:
                        uploaded_new += 1
                    else:
                        uploaded_idem += 1
                    logger.debug(
                        "log_segment_uploaded path=%s bytes=%d created=%s",
                        seg_key.rel_path,
                        data_len,
                        created,
                    )

            with self._lock:
                remaining = len(self._sealed_index)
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
    "SegmentLLMAuditHook",
    "SpoolConfig",
    "UploadSummary",
    "ZeroBodyDiagnosticAuditError",
    "assert_zero_body_diagnostic_logs",
    "build_llm_audit_hook",
]
