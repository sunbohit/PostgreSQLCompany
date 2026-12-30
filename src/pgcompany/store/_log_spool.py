"""Internal spool configuration, metadata, boot scanner, and crash recovery (TC-13).

Zero ``psycopg`` imports — pure filesystem & zstd helpers shared by ``log_segments.py``.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from pgcompany.store._log_object_store import (
    OPEN_SPOOL_FILE_RE,
    SEALED_SPOOL_FILE_RE,
    LogObjectStore,
    LogStreamKind,
    SegmentKey,
    compress_zstd,
    iter_segment_lines,
)

logger = logging.getLogger("pgcompany.store.log_segments")

DEFAULT_MAX_SEGMENT_BYTES: int = 4 * 1024 * 1024  # 4 MiB
DEFAULT_MAX_SEGMENT_AGE_SECONDS: float = 60.0
DEFAULT_SPOOL_MAX_BYTES: int = 256 * 1024 * 1024  # 256 MiB
EVICTION_STREAM_ORDER: tuple[LogStreamKind, ...] = ("audit_body", "system_event")
SEAL_OVERHEAD_BYTES: int = 256


def default_boot_stamp() -> str:
    now = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{now}-{uuid.uuid4().hex[:8]}"


def default_wall_now() -> datetime:
    return datetime.now(UTC)


def allowed_evict_streams_for(incoming_stream: LogStreamKind) -> tuple[LogStreamKind, ...]:
    """Strict 3-tier priority: ``llm_usage > system_event > audit_body``."""
    if incoming_stream == "audit_body":
        return ("audit_body",)
    return EVICTION_STREAM_ORDER


def count_zst_lines(path: Path) -> int:
    try:
        raw = path.read_bytes()
        return sum(1 for ln in iter_segment_lines(path.name, raw) if ln.strip())
    except Exception:
        return 1


def atomic_write_sealed_zst(
    *,
    parent_dir: Path,
    sealed_path: Path,
    compressed: bytes,
    prefix: str = ".seal-tmp-",
    on_tmp_written: Callable[[Path], None] | None = None,
) -> None:
    """Atomically write a compressed segment via temp file + fsync + ``os.replace``."""
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, dir=str(parent_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(compressed)
            fh.flush()
            os.fsync(fh.fileno())
        if on_tmp_written is not None:
            on_tmp_written(tmp_path)
        os.replace(tmp_path, sealed_path)
    finally:
        tmp_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class SpoolConfig:
    """Configuration controlling segment sealing thresholds and Spool disk quota."""

    max_segment_bytes: int = DEFAULT_MAX_SEGMENT_BYTES
    max_segment_age_seconds: float = DEFAULT_MAX_SEGMENT_AGE_SECONDS
    spool_max_bytes: int = DEFAULT_SPOOL_MAX_BYTES
    usage_reserve_bytes: int | None = None
    zstd_level: int = 3
    drop_coalesce_count: int = 8
    drop_coalesce_seconds: float = 5.0

    def __post_init__(self) -> None:
        if type(self.max_segment_bytes) is not int or self.max_segment_bytes < 256:
            raise ValueError("SpoolConfig.max_segment_bytes must be >= 256")
        if self.max_segment_age_seconds <= 0.0:
            raise ValueError("SpoolConfig.max_segment_age_seconds must be > 0.0")
        if type(self.spool_max_bytes) is not int or self.spool_max_bytes < 4_096:
            raise ValueError("SpoolConfig.spool_max_bytes must be >= 4096")
        if not (1 <= self.zstd_level <= 22):
            raise ValueError("SpoolConfig.zstd_level must be in [1, 22]")
        if type(self.drop_coalesce_count) is not int or self.drop_coalesce_count < 1:
            raise ValueError("SpoolConfig.drop_coalesce_count must be >= 1")
        if self.drop_coalesce_seconds <= 0.0:
            raise ValueError("SpoolConfig.drop_coalesce_seconds must be > 0.0")

    @property
    def effective_usage_reserve_bytes(self) -> int:
        if self.usage_reserve_bytes is not None:
            return max(2_048, min(self.usage_reserve_bytes, self.spool_max_bytes // 2))
        return max(4_096, min(64 * 1024, self.spool_max_bytes // 4))

    @property
    def audit_body_budget_bytes(self) -> int:
        return max(0, self.spool_max_bytes - self.effective_usage_reserve_bytes)

    @property
    def effective_max_segment_bytes(self) -> int:
        """Clamp open segment size so ``open + .seal-tmp-*`` never breaches ``spool_max_bytes``."""
        max_safe = max(
            256,
            min(self.audit_body_budget_bytes // 2, self.spool_max_bytes // 3),
        )
        return min(self.max_segment_bytes, max_safe)


@dataclass(frozen=True)
class UploadSummary:
    uploaded_new: int
    uploaded_idempotent: int
    failed_count: int
    remaining_sealed: int


@dataclass
class OpenSpoolHandle:
    company_id: UUID
    stream_kind: LogStreamKind
    seq: int
    path: Path
    opened_mono: float
    record_count: int = 0
    byte_size: int = 0


@dataclass
class SealedSpoolMeta:
    path: Path
    company_id: UUID
    writer_id: str
    boot_stamp: str
    stream_kind: LogStreamKind
    seq: int
    byte_size: int
    record_count: int | None
    sealed_order: int


@dataclass
class PendingDropAccumulator:
    dropped_records: int = 0
    dropped_bytes: int = 0
    first_emitted: bool = False
    first_dropped_mono: float = 0.0


def parse_stream_kind(kind_s: str) -> LogStreamKind:
    if kind_s == "llm_usage":
        return "llm_usage"
    if kind_s == "audit_body":
        return "audit_body"
    return "system_event"


def measure_physical_spool_bytes(spool_dir: Path) -> int:
    """Measure exact physical bytes currently occupied on disk under ``spool_dir``."""
    total = 0
    if not spool_dir.is_dir():
        return 0
    for p in spool_dir.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except FileNotFoundError:
                continue
    return total


def scan_initial_spool_state(
    *,
    spool_dir: Path,
    object_store: LogObjectStore,
    writer_id: str,
    boot_stamp: str,
    resume_remote_seq: bool = False,
) -> tuple[int, dict[Path, SealedSpoolMeta], dict[UUID, int], int]:
    """One-time boot scan for O(1) hot-path accounting and optional fixed-boot_stamp seq resume.

    By default (``resume_remote_seq=False``), strictly scans ONLY local ``spool_dir`` to honor
    ``store_map.py``'s ``download_on_boot=False`` invariant and avoid full-bucket remote
    ``ListObjectsV2`` on every worker boot with a fresh random ``boot_stamp``.
    """
    total = 0
    sealed_index: dict[Path, SealedSpoolMeta] = {}
    next_seq: dict[UUID, int] = {}
    order_counter = 0

    for path in sorted(spool_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            sz = path.stat().st_size
        except FileNotFoundError:
            continue
        total += sz
        try:
            rel_parts = path.relative_to(spool_dir).parts
            if len(rel_parts) != 4:
                continue
            cid = UUID(rel_parts[0])
            w_id, b_stamp, fname = rel_parts[1], rel_parts[2], rel_parts[3]
        except (ValueError, IndexError):
            continue

        m_open = OPEN_SPOOL_FILE_RE.match(fname)
        m_sealed = SEALED_SPOOL_FILE_RE.match(fname)
        if m_open is not None:
            seq = int(m_open.group(2))
            if w_id == writer_id and b_stamp == boot_stamp:
                next_seq[cid] = max(next_seq.get(cid, 0), seq)
        elif m_sealed is not None:
            sk = parse_stream_kind(m_sealed.group(1))
            seq = int(m_sealed.group(2))
            if w_id == writer_id and b_stamp == boot_stamp:
                next_seq[cid] = max(next_seq.get(cid, 0), seq)
            order_counter += 1
            resolved = path.resolve()
            sealed_index[resolved] = SealedSpoolMeta(
                path=resolved,
                company_id=cid,
                writer_id=w_id,
                boot_stamp=b_stamp,
                stream_kind=sk,
                seq=seq,
                byte_size=sz,
                record_count=None,
                sealed_order=order_counter,
            )

    # Optional best-effort remote seq resume ONLY when explicitly reusing a fixed boot_stamp
    if resume_remote_seq:
        try:
            remote_keys = object_store.list_segments()
        except Exception:
            remote_keys = ()
        for rel_path in remote_keys:
            parsed = SegmentKey.parse(rel_path)
            if (
                parsed is not None
                and parsed.writer_id == writer_id
                and parsed.boot_stamp == boot_stamp
            ):
                next_seq[parsed.company_id] = max(next_seq.get(parsed.company_id, 0), parsed.seq)

    return total, sealed_index, next_seq, order_counter


def recover_single_open_spool_file(
    *,
    path: Path,
    spool_dir: Path,
    zstd_level: int,
    sealed_order: int,
) -> SealedSpoolMeta | None:
    """Recover one crashed ``open-*.jsonl`` file into a sealed ``.jsonl.zst`` without clobbering.

    Returns ``SealedSpoolMeta`` if a new sealed file was produced, else ``None``.
    """
    m = OPEN_SPOOL_FILE_RE.match(path.name)
    if m is None:
        return None
    try:
        rel_parts = path.relative_to(spool_dir).parts
        if len(rel_parts) != 4:
            return None
        cid = UUID(rel_parts[0])
        w_id, b_stamp = rel_parts[1], rel_parts[2]
    except (ValueError, IndexError):
        return None

    stream_kind_s, seq_s = m.group(1), m.group(2)
    sk = parse_stream_kind(stream_kind_s)
    raw_lines = [ln for ln in path.read_bytes().splitlines() if ln.strip()]
    valid_lines: list[bytes] = []
    last_idx = len(raw_lines) - 1
    for idx, raw_line in enumerate(raw_lines):
        try:
            parsed = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if idx == last_idx:
                logger.warning("log_spool_recovery_truncated_eof file=%s line=%d", path.name, idx)
            else:
                logger.warning(
                    "log_spool_recovery_corrupt_mid_line file=%s line=%d", path.name, idx
                )
            continue
        if isinstance(parsed, dict):
            valid_lines.append(raw_line + b"\n")
        else:
            logger.warning("log_spool_recovery_non_object_line file=%s line=%d", path.name, idx)

    if not valid_lines:
        logger.warning("log_spool_recovery_empty_file file=%s", path.name)
        path.unlink(missing_ok=True)
        return None

    compressed = compress_zstd(b"".join(valid_lines), level=zstd_level)
    target_seq = int(seq_s)
    sealed_path = (path.parent / f"sealed-{stream_kind_s}-{target_seq:08d}.jsonl.zst").resolve()
    if sealed_path.is_file():
        if sealed_path.read_bytes() == compressed:
            path.unlink(missing_ok=True)
            return None
        max_dir_seq = target_seq
        for sibling in path.parent.iterdir():
            ms = SEALED_SPOOL_FILE_RE.match(sibling.name) or OPEN_SPOOL_FILE_RE.match(sibling.name)
            if ms is not None:
                max_dir_seq = max(max_dir_seq, int(ms.group(2)))
        target_seq = max_dir_seq + 1
        sealed_path = (path.parent / f"sealed-{stream_kind_s}-{target_seq:08d}.jsonl.zst").resolve()
        logger.warning(
            "log_spool_recovery_seq_reassigned old_file=%s new_file=%s",
            path.name,
            sealed_path.name,
        )

    atomic_write_sealed_zst(
        parent_dir=path.parent,
        sealed_path=sealed_path,
        compressed=compressed,
        prefix=".rec-tmp-",
    )
    path.unlink(missing_ok=True)

    return SealedSpoolMeta(
        path=sealed_path,
        company_id=cid,
        writer_id=w_id,
        boot_stamp=b_stamp,
        stream_kind=sk,
        seq=target_seq,
        byte_size=len(compressed),
        record_count=len(valid_lines),
        sealed_order=sealed_order,
    )


def list_prioritized_sealed_segments(
    sealed_index: dict[Path, SealedSpoolMeta],
) -> list[tuple[int, SealedSpoolMeta, SegmentKey]]:
    """Return O(K) indexed sealed segments prioritizing ``llm_usage`` BEFORE bodies."""
    priority = {"llm_usage": 0, "system_event": 1, "audit_body": 2}
    items: list[tuple[int, SealedSpoolMeta, SegmentKey]] = []
    for path, meta in list(sealed_index.items()):
        if not path.is_file():
            sealed_index.pop(path, None)
            continue
        seg_key = SegmentKey.build(
            company_id=meta.company_id,
            writer_id=meta.writer_id,
            boot_stamp=meta.boot_stamp,
            stream_kind=meta.stream_kind,
            seq=meta.seq,
        )
        items.append((priority[meta.stream_kind], meta, seg_key))
    items.sort(key=lambda t: (t[0], t[2].rel_path))
    return items
