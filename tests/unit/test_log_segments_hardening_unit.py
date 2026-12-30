"""Adversarial hardening unit tests for TC-13 segmented log pipeline (7 fault suites).

Covers all 5 P1 runtime failure modes + 5 P2 edge cases:
1. Concurrent upload vs Spool circuit-breaker eviction race -> strict conservation.
2. True lazy per-channel streaming in ``LogSegmentReader`` (``get_bytes == active_channels``).
3. Three-tier stream priority (``llm_usage > system_event > audit_body``) across multiple
   companies sharing one Spool with exact per-company ``log_spool_drop`` attribution.
4. Extreme Spool boundaries: default 4 MiB segment on 256 KiB spool, live ``.seal-tmp-*``
   physical disk peak <= ``spool_max_bytes``, single oversized record rejection, immediate
   ``total_dropped_records`` + time-based coalesced flush, and eager ``llm_usage`` zstd
   compression under outage pressure.
5. O(1) ``append()`` hot-path performance gate with 260 backlogged sealed segments.
6. ``LogSegmentReader`` completeness & corruption tolerance (``include_local_spool=True``
   dedupe, local torn JSONL + local corrupt ``.zst``, remote corrupt ``.zst`` & remote corrupt
   JSON both raising ``SegmentIntegrityError``), fixed ``boot_stamp`` seq resume, non-clobbering
   ``recover_unsealed_spool()`` with mid-line/empty warnings, and ``from_storage_config()``.
7. Fault isolation: ``audit_hook`` raising ``OSError(ENOSPC)`` never crashes paid ``LLMResponse``,
   plus HTTP ``400/429/500`` upstream error-echo zero-body ``DEBUG`` log audit.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from pgcompany.contracts.config import LLMConfig, StorageConfig
from pgcompany.contracts.llm import (
    LLMAuditRecord,
    LLMMessage,
    LLMProtocolCapabilityError,
    LLMRateLimitError,
    LLMRequest,
    LLMTransientServerError,
    LLMUsage,
)
from pgcompany.llm import LLMRegistry
from pgcompany.store._log_object_store import (
    compress_zstd,
    encode_jsonl_line,
)
from pgcompany.store.log_segments import (
    LocalLogObjectStore,
    LogSegmentReader,
    LogSegmentWriter,
    LogStreamKind,
    SegmentIntegrityError,
    SpoolConfig,
    assert_zero_body_diagnostic_logs,
    build_llm_audit_hook,
)


class _SuspendingLogObjectStore(LocalLogObjectStore):
    """Pauses on the first ``audit_body`` upload so a concurrent writer can trigger eviction."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.upload_entered = threading.Event()
        self.release_upload = threading.Event()
        self._suspended_once = False
        self._gate_lock = threading.Lock()
        self.suspended_rel_path: str | None = None

    def put_if_absent(self, rel_path: str, data: bytes) -> bool:
        should_suspend = False
        if "audit_body-" in rel_path:
            with self._gate_lock:
                if not self._suspended_once:
                    self._suspended_once = True
                    self.suspended_rel_path = rel_path
                    should_suspend = True
        if should_suspend:
            self.upload_entered.set()
            assert self.release_upload.wait(timeout=10.0), "Timed out waiting for test release"
        return super().put_if_absent(rel_path, data)


class _CountingLogObjectStore(LocalLogObjectStore):
    """Counts remote ``get_bytes`` calls to verify true lazy per-channel streaming."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.get_bytes_calls: int = 0

    def get_bytes(self, rel_path: str) -> bytes:
        self.get_bytes_calls += 1
        return super().get_bytes(rel_path)


class _OfflineLogObjectStore(LocalLogObjectStore):
    """Simulates a dead object store where every upload and list raises ``ConnectionError``."""

    def put_if_absent(self, rel_path: str, data: bytes) -> bool:
        raise ConnectionError(f"object store offline: {rel_path}")

    def list_segments(
        self,
        *,
        company_id: UUID | None = None,
        stream_kinds: tuple[LogStreamKind, ...] | None = None,
    ) -> tuple[str, ...]:
        raise ConnectionError(
            f"object store offline: company_id={company_id} stream_kinds={stream_kinds}"
        )


def _high_entropy_text(seed_idx: int, n_chars: int) -> str:
    """Generate poorly compressible ASCII payload (unique hex blocks) to stress disk quotas."""
    chunks: list[str] = []
    cur = 0
    step = 0
    while cur < n_chars:
        blk = uuid.uuid5(uuid.NAMESPACE_DNS, f"entropy-{seed_idx}-{step}").hex
        chunks.append(blk)
        cur += len(blk)
        step += 1
    return "".join(chunks)[:n_chars]


# ---------------------------------------------------------------------------
# Suite 1: Concurrent upload vs Spool eviction race -> strict conservation
# ---------------------------------------------------------------------------


def test_concurrent_upload_and_spool_eviction_preserves_exact_conservation(
    tmp_path: Path,
) -> None:
    store = _SuspendingLogObjectStore(tmp_path / "obj")
    company_id = uuid4()
    base_ts = datetime(2026, 4, 15, 10, 0, 0, tzinfo=UTC)

    writer = LogSegmentWriter(
        spool_dir=tmp_path / "spool",
        object_store=store,
        writer_id="worker-race",
        boot_stamp="boot-race-001",
        config=SpoolConfig(
            max_segment_bytes=4_096,
            max_segment_age_seconds=60.0,
            spool_max_bytes=24_576,
            usage_reserve_bytes=6_144,
            drop_coalesce_count=1,
        ),
    )

    attempted_ids: list[str] = []
    # Seed 4 initial sealed audit_body segments + 3 llm_usage records
    for i in range(4):
        rec_id = f"seed-{i}"
        ok = writer.append(
            company_id=company_id,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"id": rec_id, "body": _high_entropy_text(i, 3_600)},
            ts_utc=base_ts + timedelta(seconds=i),
        )
        assert ok is True
        attempted_ids.append(rec_id)
    for i in range(3):
        assert writer.append(
            company_id=company_id,
            stream_kind="llm_usage",
            record_type="llm_usage",
            payload={"idx": i, "tokens": 100},
            ts_utc=base_ts + timedelta(seconds=i),
        )
    writer.seal_open_segments()

    # Thread A starts uploading and suspends INSIDE put_if_absent on the 1st audit_body segment
    upload_errors: list[BaseException] = []

    def _run_upload() -> None:
        try:
            writer.upload_sealed_segments()
        except BaseException as exc:  # pragma: no cover - asserted empty below
            upload_errors.append(exc)

    t_upload = threading.Thread(target=_run_upload, daemon=True)
    t_upload.start()
    assert store.upload_entered.wait(timeout=5.0), "Upload thread never entered put_if_absent"

    # Thread B floods audit_body records while Segment 1 is mid-upload (forces heavy eviction!)
    for j in range(10):
        rec_id = f"flood-{j}"
        writer.append(
            company_id=company_id,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"id": rec_id, "body": _high_entropy_text(100 + j, 3_600)},
            ts_utc=base_ts + timedelta(seconds=20 + j),
        )
        attempted_ids.append(rec_id)

    # Release Thread A and complete final flush
    store.release_upload.set()
    t_upload.join(timeout=10.0)
    assert not upload_errors
    writer.flush()

    reader = LogSegmentReader(store)
    surviving_bodies = list(
        reader.iter_records(company_id=company_id, stream_kinds=("audit_body",))
    )
    usage_records = list(reader.iter_records(company_id=company_id, stream_kinds=("llm_usage",)))
    drop_disclosures = [r for r in usage_records if r.record_type == "log_spool_drop"]
    pure_usage = [r for r in usage_records if r.record_type == "llm_usage"]

    # The suspended segment MUST have survived in remote store and NOT been evicted!
    assert store.suspended_rel_path is not None
    assert store.exists(store.suspended_rel_path)

    surviving_ids = [r.payload["id"] for r in surviving_bodies]
    assert len(surviving_ids) == len(set(surviving_ids)), "Duplicate audit_body records detected!"

    disclosed_dropped = sum(int(r.payload["dropped_records"]) for r in drop_disclosures)
    assert disclosed_dropped > 0, "Expected Spool eviction/drops during flood"
    assert len(pure_usage) == 3, "llm_usage records must be 100% lossless"

    # EXACT CONSERVATION LAW: zero double-counting, zero silent loss!
    assert len(surviving_bodies) + disclosed_dropped == len(attempted_ids), (
        f"Conservation violated: surviving={len(surviving_bodies)} + "
        f"disclosed_dropped={disclosed_dropped} != attempted={len(attempted_ids)}"
    )


# ---------------------------------------------------------------------------
# Suite 2: True lazy per-channel streaming in LogSegmentReader
# ---------------------------------------------------------------------------


def test_reader_streams_lazily_per_channel_without_full_history_load(tmp_path: Path) -> None:
    store = _CountingLogObjectStore(tmp_path / "obj")
    company_single = uuid4()
    company_multi = uuid4()
    base_ts = datetime(2026, 4, 15, 11, 0, 0, tzinfo=UTC)

    # 1 active channel with 24 segments for company_single
    w_single = LogSegmentWriter(
        spool_dir=tmp_path / "spool_single",
        object_store=store,
        writer_id="worker-s1",
        boot_stamp="boot-s1",
        config=SpoolConfig(max_segment_bytes=512, spool_max_bytes=1024 * 1024),
    )
    for i in range(24):
        w_single.append(
            company_id=company_single,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"seq_i": i, "pad": "A" * 600},
            ts_utc=base_ts + timedelta(seconds=i),
        )
    w_single.flush()

    # 2 active channels (worker-m1: 20 segs, worker-m2: 12 segs -> 32 total) for company_multi
    for wid, bstamp, count, offset in (
        ("worker-m1", "boot-m1", 20, 0),
        ("worker-m2", "boot-m2", 12, 1),
    ):
        wm = LogSegmentWriter(
            spool_dir=tmp_path / f"spool_{wid}",
            object_store=store,
            writer_id=wid,
            boot_stamp=bstamp,
            config=SpoolConfig(max_segment_bytes=512, spool_max_bytes=1024 * 1024),
        )
        for i in range(count):
            wm.append(
                company_id=company_multi,
                stream_kind="audit_body",
                record_type="llm_audit_body",
                payload={"writer": wid, "i": i, "pad": "B" * 600},
                ts_utc=base_ts + timedelta(seconds=i * 2 + offset),
            )
        wm.flush()

    reader = LogSegmentReader(store)

    # Case A: 1 active channel -> fetching 1st record MUST only download 1 segment (NOT 24!)
    store.get_bytes_calls = 0
    it_single = reader.iter_records(company_id=company_single, stream_kinds=("audit_body",))
    first_single = next(it_single)
    assert first_single.payload["seq_i"] == 0
    assert store.get_bytes_calls == 1, (
        f"Expected lazy fetch of 1 segment for 1 channel, got {store.get_bytes_calls}"
    )

    # Case B: 2 active channels -> fetching 1st record MUST only download 2 segments (NOT 32!)
    store.get_bytes_calls = 0
    it_multi = reader.iter_records(company_id=company_multi, stream_kinds=("audit_body",))
    first_multi = next(it_multi)
    assert first_multi.ts_utc == base_ts
    assert store.get_bytes_calls == 2, (
        f"Expected lazy fetch of 2 segments for 2 channels, got {store.get_bytes_calls}"
    )

    # Exhausting iterator yields all 32 records in exact monotonic ts_utc order
    rest_multi = [first_multi, *list(it_multi)]
    assert len(rest_multi) == 32
    assert [r.ts_utc for r in rest_multi] == sorted(r.ts_utc for r in rest_multi)
    assert store.get_bytes_calls == 32


# ---------------------------------------------------------------------------
# Suite 3: Three-tier priority + multi-company drop attribution
# ---------------------------------------------------------------------------


def test_three_tier_stream_priority_and_multi_company_drop_attribution(tmp_path: Path) -> None:
    store = LocalLogObjectStore(tmp_path / "obj")
    company_a = uuid4()
    company_b = uuid4()
    base_ts = datetime(2026, 4, 15, 12, 0, 0, tzinfo=UTC)

    writer = LogSegmentWriter(
        spool_dir=tmp_path / "spool",
        object_store=store,
        writer_id="worker-shared",
        boot_stamp="boot-shared-001",
        config=SpoolConfig(
            max_segment_bytes=4_096,
            spool_max_bytes=24_576,
            usage_reserve_bytes=6_144,
            drop_coalesce_count=1,
        ),
    )

    attempted: dict[tuple[UUID, str], int] = {
        (company_a, "audit_body"): 0,
        (company_b, "audit_body"): 0,
        (company_a, "system_event"): 0,
        (company_b, "system_event"): 0,
        (company_a, "llm_usage"): 0,
        (company_b, "llm_usage"): 0,
    }

    # Phase 1: seed all 3 stream tiers for BOTH companies
    for idx, cid in enumerate((company_a, company_b)):
        for k in range(2):
            writer.append(
                company_id=cid,
                stream_kind="llm_usage",
                record_type="llm_usage",
                payload={"cid": str(cid), "k": k},
                ts_utc=base_ts + timedelta(seconds=idx * 10 + k),
            )
            attempted[(cid, "llm_usage")] += 1
        for k in range(2):
            assert writer.append(
                company_id=cid,
                stream_kind="system_event",
                record_type="tick_heartbeat",
                payload={"cid": str(cid), "k": k, "blob": _high_entropy_text(idx * 10 + k, 1_500)},
                ts_utc=base_ts + timedelta(seconds=idx * 10 + k),
            )
            attempted[(cid, "system_event")] += 1
        for k in range(2):
            writer.append(
                company_id=cid,
                stream_kind="audit_body",
                record_type="llm_audit_body",
                payload={
                    "cid": str(cid),
                    "k": k,
                    "blob": _high_entropy_text(50 + idx * 10 + k, 2_200),
                },
                ts_utc=base_ts + timedelta(seconds=idx * 10 + k),
            )
            attempted[(cid, "audit_body")] += 1
    writer.seal_open_segments()

    # Phase 2: flood ONLY audit_body -> must NEVER evict higher-priority system_event!
    for j in range(12):
        cid = company_a if j % 2 == 0 else company_b
        writer.append(
            company_id=cid,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"cid": str(cid), "flood": j, "blob": _high_entropy_text(200 + j, 3_000)},
            ts_utc=base_ts + timedelta(seconds=40 + j),
        )
        attempted[(cid, "audit_body")] += 1

    # Verify ZERO system_event drops happened during audit_body flood!
    local_reader = LogSegmentReader(store, spool_dir=tmp_path / "spool")
    phase2_drops = [
        r
        for r in local_reader.iter_records(stream_kinds=("llm_usage",), include_local_spool=True)
        if r.record_type == "log_spool_drop"
    ]
    assert phase2_drops, "Expected audit_body drops during Phase 2 flood"
    assert all(r.payload["dropped_stream_kind"] == "audit_body" for r in phase2_drops), (
        "Priority inversion! Incoming audit_body must NEVER evict system_event!"
    )

    # Phase 3: flood system_event -> remaining audit_body evicted FIRST, then older system_event,
    # while llm_usage stays 100% intact!
    for j in range(14):
        cid = company_a if j % 2 == 0 else company_b
        writer.append(
            company_id=cid,
            stream_kind="system_event",
            record_type="tick_heartbeat",
            payload={"cid": str(cid), "sys_flood": j, "blob": _high_entropy_text(400 + j, 2_800)},
            ts_utc=base_ts + timedelta(seconds=80 + j),
        )
        attempted[(cid, "system_event")] += 1

    writer.flush()
    reader = LogSegmentReader(store)

    # Check exact per-company AND per-stream conservation + non-mixed attribution
    for cid in (company_a, company_b):
        usage_rows = list(reader.iter_records(company_id=cid, stream_kinds=("llm_usage",)))
        pure_usage = [r for r in usage_rows if r.record_type == "llm_usage"]
        drops = [r for r in usage_rows if r.record_type == "log_spool_drop"]

        # 100% of llm_usage survives for each company
        assert len(pure_usage) == attempted[(cid, "llm_usage")]
        assert all(r.company_id == cid for r in drops)

        # Verify system_event drops also occurred under Phase 3 pressure
        dropped_sys = sum(
            int(r.payload["dropped_records"])
            for r in drops
            if r.payload["dropped_stream_kind"] == "system_event"
        )
        dropped_body = sum(
            int(r.payload["dropped_records"])
            for r in drops
            if r.payload["dropped_stream_kind"] == "audit_body"
        )
        assert dropped_body > 0
        assert dropped_sys > 0

        surviving_body = list(reader.iter_records(company_id=cid, stream_kinds=("audit_body",)))
        surviving_sys = list(reader.iter_records(company_id=cid, stream_kinds=("system_event",)))

        assert len(surviving_body) + dropped_body == attempted[(cid, "audit_body")]
        assert len(surviving_sys) + dropped_sys == attempted[(cid, "system_event")]


# ---------------------------------------------------------------------------
# Suite 4: Extreme Spool boundaries, seal-peak <= quota, eager usage zstd, coalescing
# ---------------------------------------------------------------------------


def test_spool_extreme_boundaries_seal_peak_eager_usage_and_drop_coalescing(
    tmp_path: Path,
) -> None:
    # 4a: Default 4 MiB max_segment_bytes paired with 256 KiB spool_max_bytes + live peak hook
    spool_cap = 256 * 1024
    peak_observations: list[int] = []
    writer_ref: list[LogSegmentWriter] = []

    def _observe_peak(_tmp_path: Path) -> None:
        peak_observations.append(writer_ref[0].current_spool_bytes())

    offline = _OfflineLogObjectStore(tmp_path / "obj_peak")
    cid = uuid4()
    w_peak = LogSegmentWriter(
        spool_dir=tmp_path / "spool_peak",
        object_store=offline,
        writer_id="worker-peak",
        boot_stamp="boot-peak",
        config=SpoolConfig(spool_max_bytes=spool_cap),  # default max_segment_bytes = 4 MiB!
        _on_seal_tmp_written=_observe_peak,
    )
    writer_ref.append(w_peak)

    for i in range(30):
        w_peak.append(
            company_id=cid,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"i": i, "blob": _high_entropy_text(700 + i, 12_000)},
        )
        assert w_peak.current_spool_bytes() <= spool_cap
    w_peak.seal_open_segments()

    assert len(peak_observations) >= 2, "Expected sealing to trigger under 256 KiB spool cap"
    assert max(peak_observations) <= spool_cap, (
        f"Transient seal peak {max(peak_observations)} exceeded spool_max_bytes={spool_cap}!"
    )

    # 4b + 4c: Single oversized record + immediate total_dropped_records + time-based flush
    fake_clock = [100.0]
    w_coal = LogSegmentWriter(
        spool_dir=tmp_path / "spool_coal",
        object_store=LocalLogObjectStore(tmp_path / "obj_coal"),
        writer_id="worker-coal",
        boot_stamp="boot-coal",
        config=SpoolConfig(
            spool_max_bytes=16_384,
            usage_reserve_bytes=4_096,
            drop_coalesce_count=8,
            drop_coalesce_seconds=5.0,
        ),
        clock=lambda: fake_clock[0],
    )
    # Single record larger than audit_body_budget_bytes (12 KiB)
    for k in range(5):
        accepted = w_coal.append(
            company_id=cid,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"k": k, "huge": _high_entropy_text(900 + k, 14_000)},
        )
        assert accepted is False
    # Counter MUST be updated synchronously (NOT stuck at 1 before flush!)
    assert w_coal.total_dropped_records == 5
    assert w_coal.total_disclosure_events == 1

    # Advancing monotonic clock past drop_coalesce_seconds (5.0s) flushes pending drops on next drop
    fake_clock[0] += 6.0
    assert (
        w_coal.append(
            company_id=cid,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"k": 5, "huge": _high_entropy_text(905, 14_000)},
        )
        is False
    )
    assert w_coal.total_dropped_records == 6
    assert w_coal.total_disclosure_events == 2
    w_coal.flush()
    coal_drops = [
        r
        for r in LogSegmentReader(LocalLogObjectStore(tmp_path / "obj_coal")).iter_records(
            company_id=cid, stream_kinds=("llm_usage",)
        )
        if r.record_type == "log_spool_drop"
    ]
    assert sum(int(r.payload["dropped_records"]) for r in coal_drops) == 6

    # 4d: Eager llm_usage zstd compression under sustained outage pressure
    w_usage = LogSegmentWriter(
        spool_dir=tmp_path / "spool_usage",
        object_store=_OfflineLogObjectStore(tmp_path / "obj_usage"),
        writer_id="worker-usage",
        boot_stamp="boot-usage",
        config=SpoolConfig(max_segment_bytes=4 * 1024 * 1024, spool_max_bytes=8_192),
    )
    raw_total = 0
    for i in range(40):
        payload = {
            "profile_id": "actor_main",
            "provider_id": "azure-eastus",
            "served_model": "gpt-6-luna",
            "input_tokens": 1200 + i,
            "cached_tokens": 900,
            "output_tokens": 180,
            "latency_ms": 412.5,
            "request_id": f"req-meridian-20260415-{i:04d}",
        }
        raw_total += len(json.dumps(payload).encode("utf-8"))
        assert w_usage.append(
            company_id=cid,
            stream_kind="llm_usage",
            record_type="llm_usage",
            payload=payload,
        )
    sealed_usage_files = list((tmp_path / "spool_usage").rglob("sealed-llm_usage-*.jsonl.zst"))
    assert len(sealed_usage_files) >= 1, (
        "Expected eager zstd sealing of llm_usage under spool pressure!"
    )
    assert w_usage.current_spool_bytes() < int(raw_total * 0.65), (
        f"Expected zstd compression under pressure: spool={w_usage.current_spool_bytes()} "
        f"vs raw={raw_total}"
    )


# ---------------------------------------------------------------------------
# Suite 5: O(1) append() hot-path performance gate with 260 backlogged segments
# ---------------------------------------------------------------------------


def test_append_hot_path_o1_performance_under_250_backlogged_segments(tmp_path: Path) -> None:
    spool_dir = tmp_path / "spool_backlog"
    cid = uuid4()
    boot_dir = spool_dir / str(cid) / "worker-perf" / "boot-perf-old"
    boot_dir.mkdir(parents=True, exist_ok=True)
    sample_zst = compress_zstd(
        encode_jsonl_line(
            ts_utc=datetime(2026, 4, 15, 13, 0, 0, tzinfo=UTC),
            company_id=cid,
            writer_id="worker-perf",
            boot_stamp="boot-perf-old",
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"k": "v"},
        )
    )
    for seq in range(1, 261):
        (boot_dir / f"sealed-audit_body-{seq:08d}.jsonl.zst").write_bytes(sample_zst)

    writer = LogSegmentWriter(
        spool_dir=spool_dir,
        object_store=_OfflineLogObjectStore(tmp_path / "obj_perf"),
        writer_id="worker-perf",
        boot_stamp="boot-perf-new",
        config=SpoolConfig(spool_max_bytes=64 * 1024 * 1024),
    )

    t0 = time.perf_counter()
    for i in range(100):
        assert writer.append(
            company_id=cid,
            stream_kind="audit_body" if i % 2 == 0 else "llm_usage",
            record_type="perf_rec",
            payload={"i": i},
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 500.0, (
        f"100 appends under 260 backlogged segments took {elapsed_ms:.1f}ms (expected O(1) < 500ms)"
    )
    assert writer._tracked_spool_bytes == writer.current_spool_bytes()


# ---------------------------------------------------------------------------
# Suite 6: Reader completeness, corruption tolerance, seq resume, recovery & StorageConfig
# ---------------------------------------------------------------------------


def test_reader_completeness_corruption_resume_recovery_and_storage_config(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = LocalLogObjectStore(tmp_path / "obj")
    spool_dir = tmp_path / "spool"
    cid = uuid4()
    base_ts = datetime(2026, 4, 15, 14, 0, 0, tzinfo=UTC)

    # 6c: Fixed boot_stamp restart seq resume (ZERO SegmentConflictError!)
    w1 = LogSegmentWriter(
        spool_dir=spool_dir,
        object_store=store,
        writer_id="worker-fixed",
        boot_stamp="fixed-boot-001",
    )
    w1.append(
        company_id=cid,
        stream_kind="llm_usage",
        record_type="llm_usage",
        payload={"boot": 1},
        ts_utc=base_ts,
    )
    w1.flush()

    w2 = LogSegmentWriter(
        spool_dir=spool_dir,
        object_store=store,
        writer_id="worker-fixed",
        boot_stamp="fixed-boot-001",
    )
    w2.append(
        company_id=cid,
        stream_kind="llm_usage",
        record_type="llm_usage",
        payload={"boot": 2},
        ts_utc=base_ts + timedelta(seconds=1),
    )
    summary2 = w2.flush()
    assert summary2.uploaded_new == 1
    assert summary2.failed_count == 0
    resumed_rows = list(LogSegmentReader(store).iter_records(company_id=cid))
    assert [r.payload["boot"] for r in resumed_rows] == [1, 2]

    # 6a: include_local_spool=True dedupe + local-only sealed/open + torn EOF + local corrupt .zst
    dup_dir = spool_dir / str(cid) / "worker-fixed" / "fixed-boot-001"
    dup_dir.mkdir(parents=True, exist_ok=True)
    # Re-materialize segment 1 locally to verify strict dedupe vs remote
    remote_seg1 = store.list_segments()[0]
    (dup_dir / "sealed-llm_usage-00000001.jsonl.zst").write_bytes(store.get_bytes(remote_seg1))
    # Add a local-only open segment with 1 valid line + 1 torn trailing partial line
    valid_local_open = encode_jsonl_line(
        ts_utc=base_ts + timedelta(seconds=2),
        company_id=cid,
        writer_id="worker-fixed",
        boot_stamp="fixed-boot-001",
        stream_kind="llm_usage",
        record_type="llm_usage",
        payload={"boot": 3},
    )
    (dup_dir / "open-llm_usage-00000003.jsonl").write_bytes(
        valid_local_open + b'{"ts_utc":"2026-04-15","truncated'
    )
    # Add a local corrupt .zst file -> reader must tolerate with warning, not crash
    (dup_dir / "sealed-llm_usage-00000004.jsonl.zst").write_bytes(b"NOT_A_ZSTD_FRAME")

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pgcompany.store.log_segments"):
        merged_rows = list(
            LogSegmentReader(store, spool_dir=spool_dir).iter_records(
                company_id=cid, include_local_spool=True
            )
        )
    assert [r.payload["boot"] for r in merged_rows] == [1, 2, 3], "Dedupe or local merge failed"
    assert any("log_spool_read_corrupt_segment" in rec.getMessage() for rec in caplog.records)

    # 6b: Remote corrupt .zst AND remote corrupt JSON both raise unified SegmentIntegrityError
    corrupt_store = LocalLogObjectStore(tmp_path / "obj_corrupt")
    cid_bad1 = uuid4()
    cid_bad2 = uuid4()
    corrupt_store.put_if_absent(
        f"logs/{cid_bad1}/w/b/llm_usage-00000001.jsonl.zst",
        b"CORRUPT_ZSTD_BYTES",
    )
    corrupt_store.put_if_absent(
        f"logs/{cid_bad2}/w/b/llm_usage-00000001.jsonl.zst",
        compress_zstd(b"{bad json line\n"),
    )
    bad_reader = LogSegmentReader(corrupt_store)
    with pytest.raises(SegmentIntegrityError):
        list(bad_reader.iter_records(company_id=cid_bad1))
    with pytest.raises(SegmentIntegrityError):
        list(bad_reader.iter_records(company_id=cid_bad2))

    # 6d: recover_unsealed_spool() no-clobber + corrupt mid-line / EOF / empty warnings
    rec_spool = tmp_path / "spool_rec"
    rec_cid = uuid4()
    rec_dir = rec_spool / str(rec_cid) / "worker-crash" / "boot-crash"
    rec_dir.mkdir(parents=True, exist_ok=True)

    orig_line = encode_jsonl_line(
        ts_utc=base_ts,
        company_id=rec_cid,
        writer_id="worker-crash",
        boot_stamp="boot-crash",
        stream_kind="audit_body",
        record_type="llm_audit_body",
        payload={"tag": "original_sealed"},
    )
    orig_sealed = rec_dir / "sealed-audit_body-00000001.jsonl.zst"
    orig_sealed_bytes = compress_zstd(orig_line)
    orig_sealed.write_bytes(orig_sealed_bytes)

    line0 = encode_jsonl_line(
        ts_utc=base_ts + timedelta(seconds=1),
        company_id=rec_cid,
        writer_id="worker-crash",
        boot_stamp="boot-crash",
        stream_kind="audit_body",
        record_type="llm_audit_body",
        payload={"tag": "recovered_0"},
    )
    line2 = encode_jsonl_line(
        ts_utc=base_ts + timedelta(seconds=2),
        company_id=rec_cid,
        writer_id="worker-crash",
        boot_stamp="boot-crash",
        stream_kind="audit_body",
        record_type="llm_audit_body",
        payload={"tag": "recovered_2"},
    )
    # Same seq=1 as existing sealed segment, PLUS corrupt mid-line & torn EOF!
    (rec_dir / "open-audit_body-00000001.jsonl").write_bytes(
        line0 + b"{corrupt_mid_line\n" + line2 + b'{"torn_eof'
    )
    # Empty/garbage open file
    (rec_dir / "open-audit_body-00000002.jsonl").write_bytes(b"{only_garbage\n")

    rec_store = LocalLogObjectStore(tmp_path / "obj_rec")
    w_rec = LogSegmentWriter(
        spool_dir=rec_spool,
        object_store=rec_store,
        writer_id="worker-crash",
        boot_stamp="boot-crash-next",
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="pgcompany.store.log_segments"):
        recovered_paths = w_rec.recover_unsealed_spool()

    assert orig_sealed.read_bytes() == orig_sealed_bytes, "Existing sealed segment was clobbered!"
    assert len(recovered_paths) == 1
    assert recovered_paths[0].name == "sealed-audit_body-00000003.jsonl.zst"
    warn_msgs = [rec.getMessage() for rec in caplog.records]
    assert any("log_spool_recovery_corrupt_mid_line" in m for m in warn_msgs)
    assert any("log_spool_recovery_truncated_eof" in m for m in warn_msgs)
    assert any("log_spool_recovery_seq_reassigned" in m for m in warn_msgs)
    assert any("log_spool_recovery_empty_file" in m for m in warn_msgs)

    w_rec.flush()
    rec_tags = [
        r.payload["tag"] for r in LogSegmentReader(rec_store).iter_records(company_id=rec_cid)
    ]
    assert rec_tags == ["original_sealed", "recovered_0", "recovered_2"]

    # 6e: from_storage_config() + company_id=None skip counter
    scfg = StorageConfig(
        log_spool_dir=str(tmp_path / "cfg_spool"),
        log_spool_max_bytes=131_072,
    )
    w_cfg = LogSegmentWriter.from_storage_config(
        scfg, object_store=LocalLogObjectStore(tmp_path / "obj_cfg"), writer_id="worker-cfg"
    )
    assert w_cfg.spool_dir == (tmp_path / "cfg_spool").resolve()
    assert w_cfg._cfg.spool_max_bytes == 131_072

    hook = build_llm_audit_hook(w_cfg)
    hook(
        LLMAuditRecord(
            company_id=None,
            caller_family="actor",
            provider_id="p",
            profile_id="prof",
            dialect="openai_chat",
            requested_model="m",
            served_model="m",
            latency_ms=10.0,
            usage=LLMUsage(),
            stop_reason="stop",
            request_id=None,
            raw_response_text="",
            tool_calls=(),
        )
    )
    assert hook.skipped_missing_company_count == 1


# ---------------------------------------------------------------------------
# Suite 7: ENOSPC fault isolation + HTTP 400/429/500 error-echo zero-body logs
# ---------------------------------------------------------------------------


def _build_mock_llm_config(env_var: str) -> LLMConfig:
    return LLMConfig.model_validate(
        {
            "providers": {
                "mock_p": {
                    "dialect": "openai_chat",
                    "base_url": "https://mock.llm.local/v1",
                    "max_retries": 0,
                    "timeout_seconds": 5.0,
                    "auth": {"kind": "env_api_key", "env_var": env_var},
                }
            },
            "profiles": {
                "actor_main": {
                    "provider": "mock_p",
                    "model": "mock-gpt",
                    "pricing_per_1m_usd": {"input": 1.0, "output": 4.0},
                }
            },
        }
    )


def test_audit_hook_enospc_fault_isolation_and_error_echo_zero_body_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def _run() -> None:
        env_var = f"PGC_TEST_LOG_HARDEN_{uuid.uuid4().hex[:8].upper()}"
        canary_secret = f"tok-mock-{uuid.uuid4().hex[:12]}"
        canary_prompt = "CONFIDENTIAL_PROMPT_ECHO_7741"
        canary_answer = "PAID_ANSWER_MUST_SURVIVE_ENOSPC_9912"
        monkeypatch.setenv(env_var, canary_secret)
        cfg = _build_mock_llm_config(env_var)
        cid = uuid4()

        # 7a-1: build_llm_audit_hook wrapping a writer that raises OSError(ENOSPC)
        store = LocalLogObjectStore(tmp_path / "obj_enospc")
        writer = LogSegmentWriter(
            spool_dir=tmp_path / "spool_enospc",
            object_store=store,
            writer_id="worker-enospc",
            boot_stamp="boot-enospc",
        )

        def _boom_append(**_kwargs: Any) -> bool:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

        monkeypatch.setattr(writer, "append", _boom_append)
        hook = build_llm_audit_hook(writer, default_company_id=cid)

        def _ok_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-enospc-1",
                    "model": "mock-gpt",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": canary_answer},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
            )

        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="pgcompany"):
            async with LLMRegistry(
                cfg,
                audit_hook=hook,
                transport=httpx.MockTransport(_ok_handler),
            ) as reg:
                resp = await reg.provider.complete(
                    LLMRequest(
                        profile_id="actor_main",
                        company_id=cid,
                        messages=(LLMMessage(role="user", content=canary_prompt),),
                    )
                )
        assert resp.text == canary_answer, "Paid LLMResponse was dropped on audit disk error!"
        assert hook.failure_count >= 1
        assert any("llm_audit_hook_write_failed" in r.getMessage() for r in caplog.records)
        assert_zero_body_diagnostic_logs(
            [r.getMessage() for r in caplog.records],
            forbidden_markers=(canary_secret, canary_prompt, canary_answer),
        )

        # 7a-2: Raw exploding audit_hook guarded by llm/_telemetry.py outer try/except
        def _raw_boom(_rec: LLMAuditRecord) -> None:
            raise OSError(errno.ENOSPC, "disk full")

        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="pgcompany"):
            async with LLMRegistry(
                cfg,
                audit_hook=_raw_boom,
                transport=httpx.MockTransport(_ok_handler),
            ) as reg2:
                resp2 = await reg2.provider.complete(
                    LLMRequest(
                        profile_id="actor_main",
                        company_id=cid,
                        messages=(LLMMessage(role="user", content=canary_prompt),),
                    )
                )
        assert resp2.text == canary_answer
        assert any("llm_audit_hook_failed" in r.getMessage() for r in caplog.records)

        # 7b: Upstream HTTP 400 / 429 / 500 error bodies echoing secret prompt & token -> ZERO leak!
        err_store = LocalLogObjectStore(tmp_path / "obj_err")
        err_writer = LogSegmentWriter(
            spool_dir=tmp_path / "spool_err",
            object_store=err_store,
            writer_id="worker-err",
            boot_stamp="boot-err",
        )
        err_hook = build_llm_audit_hook(err_writer, default_company_id=cid)

        cases: list[tuple[int, type[Exception]]] = [
            (400, LLMProtocolCapabilityError),
            (429, LLMRateLimitError),
            (500, LLMTransientServerError),
        ]
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="pgcompany"):
            for status_code, exc_cls in cases:
                echo_body = {
                    "error": {
                        "message": (
                            f"Upstream error {status_code}: echoed prompt={canary_prompt} "
                            f"auth=Bearer {canary_secret}"
                        )
                    }
                }

                def _err_handler(
                    _req: httpx.Request,
                    _sc: int = status_code,
                    _body: dict[str, Any] = echo_body,
                ) -> httpx.Response:
                    return httpx.Response(_sc, json=_body)

                async with LLMRegistry(
                    cfg,
                    audit_hook=err_hook,
                    transport=httpx.MockTransport(_err_handler),
                ) as reg_err:
                    with pytest.raises(exc_cls):
                        await reg_err.provider.complete(
                            LLMRequest(
                                profile_id="actor_main",
                                company_id=cid,
                                messages=(LLMMessage(role="user", content=canary_prompt),),
                            )
                        )

        # ZERO echoed prompt or secret token anywhere in DEBUG diagnostic logs!
        assert_zero_body_diagnostic_logs(
            [r.getMessage() for r in caplog.records],
            forbidden_markers=(canary_secret, canary_prompt),
        )

        # Verify llm_usage captured all 3 error types with ZERO echoed body/secret!
        err_writer.flush()
        usage_errs = list(
            LogSegmentReader(err_store).iter_records(company_id=cid, stream_kinds=("llm_usage",))
        )
        assert len(usage_errs) == 3
        assert [r.payload["error_type"] for r in usage_errs] == [
            "LLMProtocolCapabilityError",
            "LLMRateLimitError",
            "LLMTransientServerError",
        ]
        for r in usage_errs:
            serialized = json.dumps(r.payload)
            assert canary_secret not in serialized
            assert canary_prompt not in serialized

    asyncio.run(_run())
