"""True lazy streaming k-way merge reader, resilient LLM audit hook & zero-body guard (TC-13)."""

from __future__ import annotations

import heapq
import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from pgcompany.contracts.llm import LLMAuditRecord
from pgcompany.store._log_object_store import (
    OPEN_SPOOL_FILE_RE,
    SEALED_SPOOL_FILE_RE,
    VALID_STREAM_KINDS,
    LogObjectStore,
    LogRecord,
    LogStreamKind,
    SegmentIntegrityError,
    SegmentKey,
    iter_segment_lines,
    parse_jsonl_line,
)

if TYPE_CHECKING:
    from pgcompany.store.log_segments import LogSegmentWriter

logger = logging.getLogger("pgcompany.store.log_segments")

_ChannelKey = tuple[UUID, str, str, LogStreamKind]


@dataclass(frozen=True)
class _ChannelSegmentRef:
    seq: int
    is_local: bool
    is_open: bool
    rel_path: str | None
    local_path: Path | None
    seg_key: SegmentKey


class ZeroBodyDiagnosticAuditError(AssertionError):
    """Raised when diagnostic logs leak prompt/response bodies or credentials."""


class LogSegmentReader:
    """True lazy k-way streaming timeline merger over multi-writer, multi-boot log segments.

    Groups segments by continuous writer channel ``(company_id, writer_id, boot_stamp, stream)``
    in ascending ``seq`` order so ``heapq.merge`` fetches only ONE segment per active channel
    at a time (``O(active_channels * single_segment_size)`` instead of loading full history).
    """

    def __init__(
        self,
        object_store: LogObjectStore,
        *,
        spool_dir: str | Path | None = None,
    ) -> None:
        self._object_store = object_store
        self._spool_dir = Path(spool_dir).resolve() if spool_dir is not None else None

    def _iter_remote_segment(self, rel_path: str, seg_key: SegmentKey) -> Iterator[LogRecord]:
        raw_bytes = self._object_store.get_bytes(rel_path)
        records: list[LogRecord] = []
        for idx, line in enumerate(iter_segment_lines(rel_path, raw_bytes)):
            rec = parse_jsonl_line(
                line,
                fallback_company_id=seg_key.company_id,
                fallback_writer_id=seg_key.writer_id,
                fallback_boot_stamp=seg_key.boot_stamp,
                fallback_stream_kind=seg_key.stream_kind,
                segment_seq=seg_key.seq,
                line_index=idx,
            )
            if rec is not None:
                records.append(rec)
        records.sort(key=lambda r: r.sort_key())
        yield from records

    def _iter_local_spool_file(
        self,
        path: Path,
        *,
        seg_key: SegmentKey,
    ) -> Iterator[LogRecord]:
        try:
            raw_bytes = path.read_bytes()
        except (FileNotFoundError, PermissionError):
            return
        records: list[LogRecord] = []
        try:
            lines_iter = list(iter_segment_lines(path.name, raw_bytes))
        except SegmentIntegrityError:
            logger.warning(
                "log_spool_read_corrupt_segment file=%s company=%s",
                path.name,
                seg_key.company_id,
            )
            return
        for idx, line in enumerate(lines_iter):
            try:
                rec = parse_jsonl_line(
                    line,
                    fallback_company_id=seg_key.company_id,
                    fallback_writer_id=seg_key.writer_id,
                    fallback_boot_stamp=seg_key.boot_stamp,
                    fallback_stream_kind=seg_key.stream_kind,
                    segment_seq=seg_key.seq,
                    line_index=idx,
                )
            except SegmentIntegrityError:
                logger.warning(
                    "log_spool_read_corrupt_line file=%s line=%d",
                    path.name,
                    idx,
                )
                continue
            if rec is not None:
                records.append(rec)
        records.sort(key=lambda r: r.sort_key())
        yield from records

    def _iter_channel(self, refs: Sequence[_ChannelSegmentRef]) -> Iterator[LogRecord]:
        """Lazily stream segments of one channel sequentially (fetch seq+1 only after seq)."""
        for ref in refs:
            if not ref.is_local and ref.rel_path is not None:
                yield from self._iter_remote_segment(ref.rel_path, ref.seg_key)
            elif ref.local_path is not None:
                yield from self._iter_local_spool_file(ref.local_path, seg_key=ref.seg_key)

    def iter_records(
        self,
        *,
        company_id: UUID | None = None,
        stream_kinds: Sequence[LogStreamKind] | None = None,
        record_types: Sequence[str] | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        include_local_spool: bool = False,
    ) -> Iterator[LogRecord]:
        """Stream records merged strictly by ``(ts_utc, writer_id, boot_stamp, seq, line)``."""
        if since is not None and since.tzinfo is None:
            raise ValueError("since must be timezone-aware")
        if until is not None and until.tzinfo is None:
            raise ValueError("until must be timezone-aware")

        kind_tuple = tuple(stream_kinds) if stream_kinds is not None else None
        allowed_types = set(record_types) if record_types is not None else None

        channels: dict[_ChannelKey, list[_ChannelSegmentRef]] = {}
        seen_rel_paths: set[str] = set()

        for rel_path in self._object_store.list_segments(
            company_id=company_id, stream_kinds=kind_tuple
        ):
            seg_key = SegmentKey.parse(rel_path)
            if seg_key is None:
                continue
            seen_rel_paths.add(rel_path)
            ch_key: _ChannelKey = (
                seg_key.company_id,
                seg_key.writer_id,
                seg_key.boot_stamp,
                seg_key.stream_kind,
            )
            channels.setdefault(ch_key, []).append(
                _ChannelSegmentRef(
                    seq=seg_key.seq,
                    is_local=False,
                    is_open=False,
                    rel_path=rel_path,
                    local_path=None,
                    seg_key=seg_key,
                )
            )

        if include_local_spool and self._spool_dir is not None and self._spool_dir.is_dir():
            allowed_kinds = set(kind_tuple) if kind_tuple is not None else VALID_STREAM_KINDS
            seen_local_keys: set[str] = set()
            # Scan sealed files before open files so identical (seq) prefers sealed if both exist
            local_files = sorted(
                self._spool_dir.rglob("*"),
                key=lambda p: (0 if p.name.startswith("sealed-") else 1, str(p)),
            )
            for path in local_files:
                if not path.is_file():
                    continue
                m_open = OPEN_SPOOL_FILE_RE.match(path.name)
                m_sealed = SEALED_SPOOL_FILE_RE.match(path.name)
                m = m_open or m_sealed
                if m is None:
                    continue
                try:
                    rel_parts = path.relative_to(self._spool_dir).parts
                    cid = UUID(rel_parts[0])
                    w_id, b_stamp = rel_parts[1], rel_parts[2]
                except (ValueError, IndexError):
                    continue
                if company_id is not None and cid != company_id:
                    continue
                kind_s = m.group(1)
                if kind_s not in allowed_kinds:
                    continue
                sk: LogStreamKind = (
                    "llm_usage"
                    if kind_s == "llm_usage"
                    else ("audit_body" if kind_s == "audit_body" else "system_event")
                )
                seq = int(m.group(2))
                seg_key = SegmentKey.build(
                    company_id=cid,
                    writer_id=w_id,
                    boot_stamp=b_stamp,
                    stream_kind=sk,
                    seq=seq,
                )
                if seg_key.rel_path in seen_rel_paths or seg_key.rel_path in seen_local_keys:
                    continue
                seen_local_keys.add(seg_key.rel_path)
                ch_key = (cid, w_id, b_stamp, sk)
                channels.setdefault(ch_key, []).append(
                    _ChannelSegmentRef(
                        seq=seq,
                        is_local=True,
                        is_open=m_open is not None,
                        rel_path=None,
                        local_path=path,
                        seg_key=seg_key,
                    )
                )

        channel_streams: list[Iterator[LogRecord]] = []
        for ch_key in sorted(channels):
            refs = sorted(channels[ch_key], key=lambda r: (r.seq, r.is_open))
            channel_streams.append(self._iter_channel(refs))

        for rec in heapq.merge(*channel_streams, key=lambda r: r.sort_key()):
            if allowed_types is not None and rec.record_type not in allowed_types:
                continue
            if since is not None and rec.ts_utc < since:
                continue
            if until is not None and rec.ts_utc > until:
                continue
            yield rec


class SegmentLLMAuditHook:
    """Fault-isolated callable ``LLMAuditHook`` bridging ``TC-11`` into ``log_segments``.

    Catches local disk/spool I/O faults so a transient disk error NEVER discards an already-paid
    ``LLMResponse`` or crashes simulation inference.
    """

    def __init__(
        self,
        writer: LogSegmentWriter,
        *,
        default_company_id: UUID | None = None,
        allow_raw_body: bool = True,
        authorized_company_ids: Iterable[UUID] | None = None,
    ) -> None:
        self._writer = writer
        self._default_company_id = default_company_id
        self._allow_raw_body = allow_raw_body
        self._auth_set = (
            frozenset(authorized_company_ids) if authorized_company_ids is not None else None
        )
        self.failure_count: int = 0
        self.skipped_missing_company_count: int = 0

    def __call__(self, record: LLMAuditRecord) -> None:
        cid = record.company_id or self._default_company_id
        if cid is None:
            self.skipped_missing_company_count += 1
            logger.debug(
                "llm_audit_hook_skipped_missing_company_id profile=%s caller_family=%s",
                record.profile_id,
                record.caller_family,
            )
            return
        ts = datetime.now(UTC)
        body_authorized = self._allow_raw_body and (self._auth_set is None or cid in self._auth_set)

        # 1. Lightweight high-priority llm_usage summary (NEVER contains prompt/response text!)
        try:
            self._writer.append(
                company_id=cid,
                stream_kind="llm_usage",
                record_type="llm_usage_summary",
                ts_utc=ts,
                payload={
                    "caller_family": record.caller_family,
                    "provider_id": record.provider_id,
                    "profile_id": record.profile_id,
                    "dialect": record.dialect,
                    "requested_model": record.requested_model,
                    "served_model": record.served_model,
                    "latency_ms": round(record.latency_ms, 3),
                    "input_tokens": record.usage.input_tokens,
                    "cached_tokens": record.usage.cached_tokens,
                    "cache_write_tokens": record.usage.cache_write_tokens,
                    "output_tokens": record.usage.output_tokens,
                    "reasoning_tokens": record.usage.reasoning_tokens,
                    "estimated_cost_usd": record.usage.estimated_cost_usd,
                    "stop_reason": record.stop_reason,
                    "request_id": record.request_id,
                    "tool_call_count": len(record.tool_calls),
                    "error_type": record.error_type,
                    "raw_body_archived": body_authorized,
                },
            )
        except Exception as exc:
            self.failure_count += 1
            logger.warning(
                "llm_audit_hook_write_failed company=%s stream=llm_usage err=%s",
                cid,
                type(exc).__name__,
            )

        # 2. Authorized raw audit trajectory (Chapter 16 raw-answer baseline; evictable on outage)
        if body_authorized:
            try:
                self._writer.append(
                    company_id=cid,
                    stream_kind="audit_body",
                    record_type="llm_audit_body",
                    ts_utc=ts,
                    payload={
                        "caller_family": record.caller_family,
                        "provider_id": record.provider_id,
                        "profile_id": record.profile_id,
                        "dialect": record.dialect,
                        "requested_model": record.requested_model,
                        "served_model": record.served_model,
                        "stop_reason": record.stop_reason,
                        "request_id": record.request_id,
                        "error_type": record.error_type,
                        "raw_response_text": record.raw_response_text,
                        "tool_calls": [
                            {
                                "call_id": tc.call_id,
                                "name": tc.name,
                                "raw_arguments_json": tc.raw_arguments_json,
                                "parse_error": tc.parse_error,
                            }
                            for tc in record.tool_calls
                        ],
                    },
                )
            except Exception as exc:
                self.failure_count += 1
                logger.warning(
                    "llm_audit_hook_write_failed company=%s stream=audit_body err=%s",
                    cid,
                    type(exc).__name__,
                )


def build_llm_audit_hook(
    writer: LogSegmentWriter,
    *,
    default_company_id: UUID | None = None,
    allow_raw_body: bool = True,
    authorized_company_ids: Iterable[UUID] | None = None,
) -> SegmentLLMAuditHook:
    """Create a fault-isolated ``LLMAuditHook`` bridging ``TC-11`` into ``log_segments``."""
    return SegmentLLMAuditHook(
        writer,
        default_company_id=default_company_id,
        allow_raw_body=allow_raw_body,
        authorized_company_ids=authorized_company_ids,
    )


def assert_zero_body_diagnostic_logs(
    log_messages: Sequence[str],
    *,
    forbidden_markers: Sequence[str],
) -> None:
    """Assert that diagnostic log output contains ZERO forbidden bodies or credentials."""
    combined = "\n".join(log_messages)
    leaked = [marker for marker in forbidden_markers if marker and marker in combined]
    if leaked:
        raise ZeroBodyDiagnosticAuditError(
            f"Diagnostic logs leaked forbidden body/credential marker(s): {leaked!r}"
        )


__all__ = [
    "LogSegmentReader",
    "SegmentLLMAuditHook",
    "ZeroBodyDiagnosticAuditError",
    "assert_zero_body_diagnostic_logs",
    "build_llm_audit_hook",
]
