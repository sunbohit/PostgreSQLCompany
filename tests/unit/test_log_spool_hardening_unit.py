"""Adversarial Spool writer & circuit-breaker hardening tests (TC-13 Suites 1, 3, 4, 5).

Covers:
1. Concurrent upload vs Spool circuit-breaker eviction race -> strict conservation.
3. Three-tier stream priority (``llm_usage > system_event > audit_body``) across multiple
   companies sharing one Spool with exact per-company ``log_spool_drop`` attribution.
4. Extreme Spool boundaries: default 4 MiB segment on 256 KiB spool, live ``.seal-tmp-*``
   physical disk peak <= ``spool_max_bytes``, single oversized record rejection, immediate
   ``total_dropped_records`` + time-based coalesced flush, and eager ``llm_usage`` zstd
   compression under outage pressure.
5. O(1) ``append()`` hot-path performance gate with 260 backlogged sealed segments +
   zero remote ``list_segments()`` scan on default fresh ``boot_stamp`` boot.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

from pgcompany.store._log_object_store import (
    compress_zstd,
    encode_jsonl_line,
)
from pgcompany.store.log_segments import (
    LocalLogObjectStore,
    LogSegmentReader,
    LogSegmentWriter,
    LogStreamKind,
    SpoolConfig,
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


class _OfflineLogObjectStore(LocalLogObjectStore):
    """Simulates a dead object store where every upload and list raises ``ConnectionError``."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.list_calls: int = 0

    def put_if_absent(self, rel_path: str, data: bytes) -> bool:
        raise ConnectionError(f"object store offline: {rel_path}")

    def list_segments(
        self,
        *,
        company_id: UUID | None = None,
        stream_kinds: tuple[LogStreamKind, ...] | None = None,
    ) -> tuple[str, ...]:
        self.list_calls += 1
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

    upload_errors: list[BaseException] = []

    def _run_upload() -> None:
        try:
            writer.upload_sealed_segments()
        except BaseException as exc:  # pragma: no cover - asserted empty below
            upload_errors.append(exc)

    t_upload = threading.Thread(target=_run_upload, daemon=True)
    t_upload.start()
    assert store.upload_entered.wait(timeout=5.0), "Upload thread never entered put_if_absent"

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

    assert store.suspended_rel_path is not None
    assert store.exists(store.suspended_rel_path)

    surviving_ids = [r.payload["id"] for r in surviving_bodies]
    assert len(surviving_ids) == len(set(surviving_ids)), "Duplicate audit_body records detected!"

    disclosed_dropped = sum(int(r.payload["dropped_records"]) for r in drop_disclosures)
    assert disclosed_dropped > 0, "Expected Spool eviction/drops during flood"
    assert len(pure_usage) == 3, "llm_usage records must be 100% lossless"

    assert len(surviving_bodies) + disclosed_dropped == len(attempted_ids), (
        f"Conservation violated: surviving={len(surviving_bodies)} + "
        f"disclosed_dropped={disclosed_dropped} != attempted={len(attempted_ids)}"
    )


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

    for cid in (company_a, company_b):
        usage_rows = list(reader.iter_records(company_id=cid, stream_kinds=("llm_usage",)))
        pure_usage = [r for r in usage_rows if r.record_type == "llm_usage"]
        drops = [r for r in usage_rows if r.record_type == "log_spool_drop"]

        assert len(pure_usage) == attempted[(cid, "llm_usage")]
        assert all(r.company_id == cid for r in drops)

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
        config=SpoolConfig(spool_max_bytes=spool_cap),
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
    for k in range(5):
        accepted = w_coal.append(
            company_id=cid,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            payload={"k": k, "huge": _high_entropy_text(900 + k, 14_000)},
        )
        assert accepted is False
    assert w_coal.total_dropped_records == 5
    assert w_coal.total_disclosure_events == 1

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
            "served_model": "example-reasoning-model",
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
# Suite 5: O(1) append() perf gate & zero remote bucket scan on fresh boot_stamp
# ---------------------------------------------------------------------------


def test_append_hot_path_o1_performance_and_zero_remote_scan_on_default_boot(
    tmp_path: Path,
) -> None:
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

    offline = _OfflineLogObjectStore(tmp_path / "obj_perf")
    # Default boot_stamp=None MUST NOT call object_store.list_segments() (download_on_boot=False!)
    writer = LogSegmentWriter(
        spool_dir=spool_dir,
        object_store=offline,
        writer_id="worker-perf",
        config=SpoolConfig(spool_max_bytes=64 * 1024 * 1024),
    )
    assert offline.list_calls == 0, (
        f"Default fresh boot_stamp must NOT trigger full-bucket list_segments(), "
        f"got {offline.list_calls}"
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
