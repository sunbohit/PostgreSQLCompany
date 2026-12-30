"""Adversarial offline unit tests for TC-13: log_segments, Spool circuit breaker & log audit."""

from __future__ import annotations

import ast
import asyncio
import base64
import json
import logging
import random
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from pgcompany.contracts.config import LLMConfig
from pgcompany.contracts.llm import LLMMessage, LLMRequest
from pgcompany.contracts.tools import ToolShellSpec
from pgcompany.llm import LLMRegistry
from pgcompany.store.log_segments import (
    LocalLogObjectStore,
    LogRecord,
    LogSegmentReader,
    LogSegmentWriter,
    LogStreamKind,
    SegmentConflictError,
    SegmentKey,
    SpoolConfig,
    ZeroBodyDiagnosticAuditError,
    assert_zero_body_diagnostic_logs,
    build_llm_audit_hook,
)
from pgcompany.store.store_map import classify_store_path, filter_snapshot_paths

REPO_ROOT = Path(__file__).resolve().parents[2]
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
T0 = datetime(2026, 9, 15, 10, 0, tzinfo=UTC)


class _ToggleableOutageStore:
    """Wrapper over LocalLogObjectStore simulating temporary outages & dropped ACKs."""

    def __init__(self, inner: LocalLogObjectStore) -> None:
        self.inner = inner
        self.outage = False
        self.drop_ack_once = False
        self.put_calls = 0

    def put_if_absent(self, rel_path: str, data: bytes) -> bool:
        self.put_calls += 1
        if self.outage:
            raise ConnectionError("Simulated object storage outage (HTTP 503)")
        created = self.inner.put_if_absent(rel_path, data)
        if self.drop_ack_once:
            self.drop_ack_once = False
            raise TimeoutError("Simulated dropped network ACK after remote commit")
        return created

    def list_segments(
        self,
        *,
        company_id: uuid.UUID | None = None,
        stream_kinds: tuple[LogStreamKind, ...] | None = None,
    ) -> tuple[str, ...]:
        return self.inner.list_segments(company_id=company_id, stream_kinds=stream_kinds)

    def get_bytes(self, rel_path: str) -> bytes:
        return self.inner.get_bytes(rel_path)

    def exists(self, rel_path: str) -> bool:
        return self.inner.exists(rel_path)


def test_acceptance_1_spool_256kb_circuit_breaker_preserves_usage_and_conservation(
    tmp_path: Path,
) -> None:
    """TC-13 Acceptance #1: Object storage outage + 256 KiB Spool cap ->
    1. Physical on-disk spool NEVER exceeds 256 KiB at any step;
    2. 100% of llm_usage summary records survive with ZERO loss;
    3. Explicit log_spool_drop disclosure records obey exact conservation:
       surviving_body_records + disclosed_dropped_records == total_body_records_attempted;
    4. Once storage recovers, flush uploads all segments & cleans local spool to 0 bytes."""
    spool_dir = tmp_path / "spool"
    obj_dir = tmp_path / "objects"
    local_store = LocalLogObjectStore(obj_dir)
    flaky_store = _ToggleableOutageStore(local_store)
    flaky_store.outage = True

    spool_cap = 256 * 1024  # 256 KiB exact TC-13 acceptance cap!
    writer = LogSegmentWriter(
        spool_dir=spool_dir,
        object_store=flaky_store,
        writer_id="worker-spool-1",
        boot_stamp="20260915T100000Z-boot1",
        config=SpoolConfig(
            max_segment_bytes=32 * 1024,
            max_segment_age_seconds=60.0,
            spool_max_bytes=spool_cap,
            usage_reserve_bytes=32 * 1024,
        ),
    )

    cid = uuid.uuid4()
    total_usage_written = 0
    total_body_attempted = 0
    # Deterministic high-entropy payloads so even zstd-compressed segments genuinely exceed 256 KiB!
    rng = random.Random(42)  # noqa: S311
    for i in range(60):
        ts = T0 + timedelta(seconds=i)
        ok_usage = writer.append(
            company_id=cid,
            stream_kind="llm_usage",
            record_type="llm_usage_summary",
            ts_utc=ts,
            payload={"seq_num": i, "input_tokens": 100 + i, "output_tokens": 20, "cost_usd": 0.001},
        )
        assert ok_usage is True
        total_usage_written += 1

        # ~16 KiB incompressible base64 per record (60 * 16 KiB ~= 960 KiB zstd >> 256 KiB cap!)
        body_blob = base64.b64encode(rng.randbytes(12_000)).decode("ascii")
        writer.append(
            company_id=cid,
            stream_kind="audit_body",
            record_type="llm_audit_body",
            ts_utc=ts,
            payload={"seq_num": i, "raw_response_text": body_blob},
        )
        total_body_attempted += 1

        # Physical on-disk measurement MUST NEVER blow past 256 KiB!
        assert writer.current_spool_bytes() <= spool_cap

    # Attempting upload during outage fails gracefully without deleting local spool
    outage_summary = writer.upload_sealed_segments()
    assert outage_summary.failed_count > 0
    assert outage_summary.remaining_sealed > 0
    assert writer.current_spool_bytes() <= spool_cap

    # Recover object storage -> flush uploads everything cleanly & cleans local spool to 0 bytes!
    flaky_store.outage = False
    ok_summary = writer.flush()
    assert ok_summary.failed_count == 0
    assert ok_summary.remaining_sealed == 0
    assert writer.current_spool_bytes() == 0

    # Verify every uploaded segment uses real Zstandard framing and obeys store_map!
    all_keys = local_store.list_segments(company_id=cid)
    assert len(all_keys) >= 2
    for key in all_keys:
        entry = classify_store_path(key)
        assert entry.kind == "audit_log"
        assert entry.include_in_snapshot is False
        assert entry.download_on_boot is False
        assert local_store.get_bytes(key)[:4] == ZSTD_MAGIC
    assert filter_snapshot_paths(all_keys) == []

    # Stream-read back and verify ZERO llm_usage loss + EXACT body conservation law!
    reader = LogSegmentReader(local_store)
    records = list(reader.iter_records(company_id=cid))

    usage_recs = [r for r in records if r.record_type == "llm_usage_summary"]
    drop_recs = [r for r in records if r.record_type == "log_spool_drop"]
    body_recs = [r for r in records if r.record_type == "llm_audit_body"]

    # 100% of llm_usage survived!
    assert len(usage_recs) == total_usage_written
    assert [r.payload["seq_num"] for r in usage_recs] == list(range(total_usage_written))

    # Explicit log_spool_drop disclosure present and obeys exact conservation law!
    assert len(drop_recs) >= 1
    disclosed_dropped = sum(int(r.payload["dropped_records"]) for r in drop_recs)
    disclosed_bytes = sum(int(r.payload["dropped_bytes"]) for r in drop_recs)
    assert disclosed_dropped > 0
    assert disclosed_bytes > 0
    assert all(r.payload["reason"] == "spool_quota_exceeded" for r in drop_recs)
    assert len(body_recs) + disclosed_dropped == total_body_attempted


def test_acceptance_2_concurrent_multi_writer_multi_boot_contention_and_streaming_merge(
    tmp_path: Path,
) -> None:
    """TC-13 Acceptance #2: Concurrent writers & multiple boot stamps targeting the SAME
    company_id produce ZERO filename collisions and stream-merge in exact timeline order with
    ZERO dropped or duplicated rows (also verifies shared-writer thread safety!)."""
    obj_store = LocalLogObjectStore(tmp_path / "objects")
    cid = uuid.uuid4()
    other_cid = uuid.uuid4()

    # Virtual wall clock for shared w1_boot1 so its 2 concurrent threads exercise real
    # lock-scoped monotonic timestamping (ts_utc=None) while densely interleaving with
    # w1_boot2 and w2_boot1 in [T0, T0 + 1s].
    shared_tick = [0]

    def _shared_wall_now() -> datetime:
        shared_tick[0] += 1
        return T0 + timedelta(milliseconds=shared_tick[0] * 5)

    w1_boot1 = LogSegmentWriter(
        spool_dir=tmp_path / "spool_w1_b1",
        object_store=obj_store,
        writer_id="sim-worker-1",
        boot_stamp="boot-001",
        config=SpoolConfig(max_segment_bytes=1_024, spool_max_bytes=4 * 1024 * 1024),
        wall_now=_shared_wall_now,
    )
    w1_boot2 = LogSegmentWriter(
        spool_dir=tmp_path / "spool_w1_b2",
        object_store=obj_store,
        writer_id="sim-worker-1",
        boot_stamp="boot-002",
        config=SpoolConfig(max_segment_bytes=1_024, spool_max_bytes=4 * 1024 * 1024),
    )
    w2_boot1 = LogSegmentWriter(
        spool_dir=tmp_path / "spool_w2_b1",
        object_store=obj_store,
        writer_id="sim-worker-2",
        boot_stamp="boot-001",
        config=SpoolConfig(max_segment_bytes=1_024, spool_max_bytes=4 * 1024 * 1024),
    )

    # 4 concurrent threads: 2 threads sharing w1_boot1 + 1 on w1_boot2 + 1 on w2_boot1
    barrier = threading.Barrier(4)
    expected_ids: set[str] = set()
    id_lock = threading.Lock()

    def _produce(writer: LogSegmentWriter, tag: str, offset_ms: int | None) -> None:
        barrier.wait()
        for i in range(100):
            rec_id = f"{tag}-{i:03d}"
            with id_lock:
                expected_ids.add(rec_id)
            ts = None if offset_ms is None else T0 + timedelta(milliseconds=(i * 10) + offset_ms)
            writer.append(
                company_id=cid,
                stream_kind="llm_usage" if i % 2 == 0 else "audit_body",
                record_type="event_item",
                ts_utc=ts,
                payload={"rec_id": rec_id, "tag": tag, "i": i},
            )
            if i % 25 == 0:
                writer.upload_sealed_segments()
        writer.flush()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(_produce, w1_boot1, "w1b1-tA", None),
            pool.submit(_produce, w1_boot1, "w1b1-tB", None),
            pool.submit(_produce, w1_boot2, "w1b2", 1),
            pool.submit(_produce, w2_boot1, "w2b1", 2),
        ]
        for fut in futs:
            fut.result()

    # Noise record in another company must NEVER bleed into cid's stream!
    w2_boot1.append(
        company_id=other_cid,
        stream_kind="llm_usage",
        record_type="event_item",
        ts_utc=T0,
        payload={"rec_id": "other-co"},
    )
    w2_boot1.flush()

    # Verify streaming merge across all writers & boot stamps: exact 400 rows, strict order!
    reader = LogSegmentReader(obj_store)
    merged: list[LogRecord] = list(reader.iter_records(company_id=cid))
    assert len(merged) == 400
    assert {r.payload["rec_id"] for r in merged} == expected_ids
    sort_keys = [r.sort_key() for r in merged]
    assert sort_keys == sorted(sort_keys)

    # Time-window & stream_kind filtering works accurately
    windowed = list(
        reader.iter_records(
            company_id=cid,
            stream_kinds=("llm_usage",),
            since=T0 + timedelta(milliseconds=100),
            until=T0 + timedelta(milliseconds=200),
        )
    )
    assert windowed
    assert all(r.stream_kind == "llm_usage" for r in windowed)
    assert all(
        T0 + timedelta(milliseconds=100) <= r.ts_utc <= T0 + timedelta(milliseconds=200)
        for r in windowed
    )


def test_acceptance_3_debug_diagnostic_logs_contain_zero_body_or_secret_while_audit_preserves_raw(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """TC-13 Acceptance #3 + Contract #3:
    At DEBUG level across all pgcompany loggers, diagnostic logs contain ZERO prompt text,
    ZERO response text, ZERO tool arguments, and ZERO API keys — while authorized audit_body
    segments preserve verbatim raw LLM responses & tool_calls for Chapter 16 review."""
    canary_key = "CANARY_SECRET_KEY_9981_DO_NOT_LOG"
    canary_prompt = "CANARY_PROMPT_BODY_7742_CONFIDENTIAL"
    canary_response = "CANARY_RESPONSE_BODY_6631_EXACT_ANSWER"
    canary_tool_arg = "CANARY_TOOL_ARG_5519_DOC_ID"

    obj_store = LocalLogObjectStore(tmp_path / "objects")
    writer = LogSegmentWriter(
        spool_dir=tmp_path / "spool",
        object_store=obj_store,
        writer_id="audit-worker",
        boot_stamp="boot-audit-1",
    )
    authorized_cid = uuid.uuid4()
    restricted_cid = uuid.uuid4()
    audit_hook = build_llm_audit_hook(writer, authorized_company_ids=(authorized_cid,))

    llm_cfg = LLMConfig.model_validate(
        {
            "providers": {
                "demo": {
                    "dialect": "openai_responses",
                    "base_url": "https://demo.example.com/v1",
                    "auth": {
                        "kind": "env_api_key",
                        "env_var": "TC13_CANARY_KEY",
                        "header": "Authorization",
                        "prefix": "Bearer ",
                    },
                }
            },
            "profiles": {
                "p1": {
                    "provider": "demo",
                    "model": "gpt-test",
                    "pricing_per_1m_usd": {"input": 1.0, "output": 2.0},
                }
            },
            "roles": {"actor_default": "p1"},
        }
    )

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "resp_tc13_1",
                "status": "completed",
                "model": "gpt-test-2026",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": canary_response}],
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_audit_1",
                        "name": "read_record",
                        "arguments": json.dumps({"entity_id": canary_tool_arg}),
                    },
                ],
                "usage": {"input_tokens": 120, "output_tokens": 45},
            },
        )

    read_tool = ToolShellSpec(
        canonical_name="read_record",
        exposed_name="read_record",
        description="Read record",
        parameters_schema={"type": "object", "properties": {"entity_id": {"type": "string"}}},
    )

    caplog.set_level(logging.DEBUG, logger="pgcompany")

    async def _run() -> None:
        async with LLMRegistry(
            llm_cfg,
            environ={"TC13_CANARY_KEY": canary_key},
            transport=httpx.MockTransport(_handler),
            audit_hook=audit_hook,
        ) as reg:
            await reg.provider.complete(
                LLMRequest(
                    profile_id="p1",
                    company_id=authorized_cid,
                    tools=(read_tool,),
                    messages=(LLMMessage(role="user", content=canary_prompt),),
                )
            )
            await reg.provider.complete(
                LLMRequest(
                    profile_id="p1",
                    company_id=restricted_cid,
                    messages=(LLMMessage(role="user", content=canary_prompt),),
                )
            )
        await writer.aflush()

    asyncio.run(_run())

    # 1. Standard diagnostic logs (including DEBUG!) MUST have ZERO canaries!
    diag_msgs = [rec.getMessage() for rec in caplog.records]
    assert any("llm_call_ok" in m for m in diag_msgs)
    assert any("log_segment_sealed" in m for m in diag_msgs)
    assert_zero_body_diagnostic_logs(
        diag_msgs,
        forbidden_markers=(canary_key, canary_prompt, canary_response, canary_tool_arg),
    )

    # Confirm the audit helper DOES fail when a leak is present!
    with pytest.raises(ZeroBodyDiagnosticAuditError):
        assert_zero_body_diagnostic_logs(
            [f"bad log {canary_response}"], forbidden_markers=(canary_response,)
        )

    # 2. Authorized company has BOTH llm_usage (no body) AND audit_body (exact raw answer!)
    reader = LogSegmentReader(obj_store)
    auth_usage = list(reader.iter_records(company_id=authorized_cid, stream_kinds=("llm_usage",)))
    auth_body = list(reader.iter_records(company_id=authorized_cid, stream_kinds=("audit_body",)))
    assert len(auth_usage) == 1
    assert auth_usage[0].payload["served_model"] == "gpt-test-2026"
    assert canary_response not in json.dumps(auth_usage[0].payload)
    assert canary_key not in json.dumps(auth_usage[0].payload)

    assert len(auth_body) == 1
    assert auth_body[0].payload["raw_response_text"] == canary_response
    assert canary_tool_arg in auth_body[0].payload["tool_calls"][0]["raw_arguments_json"]
    assert canary_key not in json.dumps(auth_body[0].payload)

    # 3. Restricted (non-authorized) company archived ONLY llm_usage, ZERO audit_body!
    restr_usage = list(reader.iter_records(company_id=restricted_cid, stream_kinds=("llm_usage",)))
    restr_body = list(reader.iter_records(company_id=restricted_cid, stream_kinds=("audit_body",)))
    assert len(restr_usage) == 1 and restr_usage[0].payload["raw_body_archived"] is False
    assert restr_body == []


def test_idempotent_if_none_match_conflict_age_seal_crash_recovery_and_zero_psycopg(
    tmp_path: Path,
) -> None:
    """Covers idempotent dropped-ACK retry, immutable SegmentConflictError, 60s age seal,
    torn-EOF crash recovery, path traversal fail-closed, and zero-psycopg STOP CONDITION."""
    obj_store = LocalLogObjectStore(tmp_path / "objects")
    flaky = _ToggleableOutageStore(obj_store)
    now_mono = [100.0]
    cid = uuid.uuid4()

    writer = LogSegmentWriter(
        spool_dir=tmp_path / "spool",
        object_store=flaky,
        writer_id="worker-rec",
        boot_stamp="boot-rec-1",
        config=SpoolConfig(max_segment_bytes=4 * 1024 * 1024, max_segment_age_seconds=60.0),
        clock=lambda: now_mono[0],
    )

    # 1. Age-based sealing (60s threshold via deterministic clock)
    writer.append(
        company_id=cid,
        stream_kind="llm_usage",
        record_type="tick_1",
        ts_utc=T0,
        payload={"n": 1},
    )
    assert writer.seal_open_segments(only_expired=True) == ()
    now_mono[0] += 61.0
    sealed = writer.seal_open_segments(only_expired=True)
    assert len(sealed) == 1

    # 2. Dropped ACK after remote commit -> retry hits If-None-Match idempotently & cleans spool!
    flaky.drop_ack_once = True
    first_try = writer.upload_sealed_segments()
    assert first_try.failed_count == 1
    assert first_try.remaining_sealed == 1

    second_try = writer.upload_sealed_segments()
    assert second_try.failed_count == 0
    assert second_try.uploaded_idempotent == 1
    assert second_try.remaining_sealed == 0
    assert writer.current_spool_bytes() == 0

    # 3. Attempting to overwrite an existing immutable segment with DIFFERENT bytes -> Conflict!
    existing_key = obj_store.list_segments(company_id=cid)[0]
    original_bytes = obj_store.get_bytes(existing_key)
    assert obj_store.put_if_absent(existing_key, original_bytes) is False  # identical -> idempotent
    with pytest.raises(SegmentConflictError):
        obj_store.put_if_absent(existing_key, b"tampered-different-bytes")
    assert obj_store.get_bytes(existing_key) == original_bytes

    # 4. Crash recovery: torn partial JSON line at EOF skipped cleanly while valid lines survive!
    crash_dir = tmp_path / "spool" / str(cid) / "worker-rec" / "boot-crashed-old"
    crash_dir.mkdir(parents=True, exist_ok=True)
    valid_line = (
        json.dumps(
            {
                "ts_utc": (T0 + timedelta(seconds=5)).isoformat(),
                "company_id": str(cid),
                "writer_id": "worker-rec",
                "boot_stamp": "boot-crashed-old",
                "stream_kind": "audit_body",
                "record_type": "survived_crash",
                "payload": {"ok": True},
            }
        )
        + "\n"
    )
    torn_eof = '{"ts_utc":"2026-09-15T10:00:06+00:00","payload":{"cut_off":'
    (crash_dir / "open-audit_body-00000001.jsonl").write_text(
        valid_line + valid_line + torn_eof, encoding="utf-8"
    )
    recovered = writer.recover_unsealed_spool()
    assert len(recovered) == 1
    up = writer.upload_sealed_segments()
    assert up.uploaded_new == 1
    rec_rows = list(
        LogSegmentReader(obj_store).iter_records(company_id=cid, record_types=("survived_crash",))
    )
    assert len(rec_rows) == 2

    # 5. Path traversal & invalid tokens rejected fail-closed
    for bad in ("../escape", "a/b", "bad:id", ""):
        with pytest.raises(ValueError):
            SegmentKey.build(
                company_id=cid,
                writer_id=bad,
                boot_stamp="boot-1",
                stream_kind="llm_usage",
                seq=1,
            )

    # 6. STOP CONDITION static check: log_segments modules NEVER import psycopg (zero PG writes!)
    for fname in ("log_segments.py", "_log_object_store.py", "_log_reader.py", "_log_spool.py"):
        tree = ast.parse((REPO_ROOT / "src" / "pgcompany" / "store" / fname).read_text("utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("psycopg") for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("psycopg")
