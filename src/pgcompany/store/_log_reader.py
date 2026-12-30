"""Streaming k-way merge reader, LLM audit hook & zero-body diagnostic guard (TC-13)."""

from __future__ import annotations

import heapq
import json
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

from pgcompany.contracts.llm import LLMAuditHook, LLMAuditRecord
from pgcompany.store._log_object_store import (
    OPEN_SPOOL_FILE_RE,
    SEALED_SPOOL_FILE_RE,
    VALID_STREAM_KINDS,
    LogObjectStore,
    LogRecord,
    LogStreamKind,
    SegmentKey,
    iter_segment_lines,
    parse_jsonl_line,
)

if TYPE_CHECKING:
    from pgcompany.store.log_segments import LogSegmentWriter


class ZeroBodyDiagnosticAuditError(AssertionError):
    """Raised when diagnostic logs leak prompt/response bodies or credentials."""


class LogSegmentReader:
    """True k-way streaming timeline merger over multi-writer, multi-boot log segments."""

    def __init__(
        self,
        object_store: LogObjectStore,
        *,
        spool_dir: str | Path | None = None,
    ) -> None:
        self._object_store = object_store
        self._spool_dir = Path(spool_dir).resolve() if spool_dir is not None else None

    def _iter_one_segment(self, rel_path: str, seg_key: SegmentKey) -> Iterator[LogRecord]:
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
        company_id: UUID,
        writer_id: str,
        boot_stamp: str,
        stream_kind: LogStreamKind,
        seq: int,
    ) -> Iterator[LogRecord]:
        if not path.is_file():
            return
        raw_bytes = path.read_bytes()
        records: list[LogRecord] = []
        for idx, line in enumerate(iter_segment_lines(path.name, raw_bytes)):
            try:
                rec = parse_jsonl_line(
                    line,
                    fallback_company_id=company_id,
                    fallback_writer_id=writer_id,
                    fallback_boot_stamp=boot_stamp,
                    fallback_stream_kind=stream_kind,
                    segment_seq=seq,
                    line_index=idx,
                )
            except json.JSONDecodeError:
                continue
            if rec is not None:
                records.append(rec)
        records.sort(key=lambda r: r.sort_key())
        yield from records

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

        streams: list[Iterator[LogRecord]] = []
        seen_rel_paths: set[str] = set()
        for rel_path in self._object_store.list_segments(
            company_id=company_id, stream_kinds=kind_tuple
        ):
            seg_key = SegmentKey.parse(rel_path)
            if seg_key is None:
                continue
            seen_rel_paths.add(rel_path)
            streams.append(self._iter_one_segment(rel_path, seg_key))

        if include_local_spool and self._spool_dir is not None and self._spool_dir.is_dir():
            allowed_kinds = set(kind_tuple) if kind_tuple is not None else VALID_STREAM_KINDS
            for path in sorted(self._spool_dir.rglob("*")):
                if not path.is_file():
                    continue
                m = OPEN_SPOOL_FILE_RE.match(path.name) or SEALED_SPOOL_FILE_RE.match(path.name)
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
                remote_key = SegmentKey.build(
                    company_id=cid,
                    writer_id=w_id,
                    boot_stamp=b_stamp,
                    stream_kind=sk,
                    seq=seq,
                ).rel_path
                if remote_key in seen_rel_paths:
                    continue
                streams.append(
                    self._iter_local_spool_file(
                        path,
                        company_id=cid,
                        writer_id=w_id,
                        boot_stamp=b_stamp,
                        stream_kind=sk,
                        seq=seq,
                    )
                )

        for rec in heapq.merge(*streams, key=lambda r: r.sort_key()):
            if allowed_types is not None and rec.record_type not in allowed_types:
                continue
            if since is not None and rec.ts_utc < since:
                continue
            if until is not None and rec.ts_utc > until:
                continue
            yield rec


def build_llm_audit_hook(
    writer: LogSegmentWriter,
    *,
    default_company_id: UUID | None = None,
    allow_raw_body: bool = True,
    authorized_company_ids: Iterable[UUID] | None = None,
) -> LLMAuditHook:
    """Bridge ``TC-11`` ``LLMAuditRecord`` events into separated ``llm_usage`` & ``audit_body``
    segments without ever leaking secrets or raw text into diagnostic logs.
    """
    auth_set = frozenset(authorized_company_ids) if authorized_company_ids is not None else None

    def _hook(record: LLMAuditRecord) -> None:
        cid = record.company_id or default_company_id
        if cid is None:
            return
        ts = datetime.now(UTC)
        body_authorized = allow_raw_body and (auth_set is None or cid in auth_set)

        # 1. Lightweight high-priority llm_usage summary (NEVER contains prompt/response text!)
        writer.append(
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

        # 2. Authorized raw audit trajectory (Chapter 16 raw-answer baseline; evictable on outage)
        if body_authorized:
            writer.append(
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

    return _hook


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
    "ZeroBodyDiagnosticAuditError",
    "assert_zero_body_diagnostic_logs",
    "build_llm_audit_hook",
]
