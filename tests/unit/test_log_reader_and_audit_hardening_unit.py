"""Adversarial Reader, crash-recovery & ENOSPC audit-isolation tests (TC-13 Suites 2, 6, 7).

Covers:
2. True lazy per-channel streaming in ``LogSegmentReader`` (``get_bytes == active_channels``).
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
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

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
    SegmentIntegrityError,
    SpoolConfig,
    assert_zero_body_diagnostic_logs,
    build_llm_audit_hook,
)


class _CountingLogObjectStore(LocalLogObjectStore):
    """Counts remote ``get_bytes`` calls to verify true lazy per-channel streaming."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.get_bytes_calls: int = 0

    def get_bytes(self, rel_path: str) -> bytes:
        self.get_bytes_calls += 1
        return super().get_bytes(rel_path)


# ---------------------------------------------------------------------------
# Suite 2: True lazy per-channel streaming in LogSegmentReader
# ---------------------------------------------------------------------------


def test_reader_streams_lazily_per_channel_without_full_history_load(tmp_path: Path) -> None:
    store = _CountingLogObjectStore(tmp_path / "obj")
    company_single = uuid4()
    company_multi = uuid4()
    base_ts = datetime(2026, 4, 15, 11, 0, 0, tzinfo=UTC)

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

    store.get_bytes_calls = 0
    it_single = reader.iter_records(company_id=company_single, stream_kinds=("audit_body",))
    first_single = next(it_single)
    assert first_single.payload["seq_i"] == 0
    assert store.get_bytes_calls == 1, (
        f"Expected lazy fetch of 1 segment for 1 channel, got {store.get_bytes_calls}"
    )

    store.get_bytes_calls = 0
    it_multi = reader.iter_records(company_id=company_multi, stream_kinds=("audit_body",))
    first_multi = next(it_multi)
    assert first_multi.ts_utc == base_ts
    assert store.get_bytes_calls == 2, (
        f"Expected lazy fetch of 2 segments for 2 channels, got {store.get_bytes_calls}"
    )

    rest_multi = [first_multi, *list(it_multi)]
    assert len(rest_multi) == 32
    assert [r.ts_utc for r in rest_multi] == sorted(r.ts_utc for r in rest_multi)
    assert store.get_bytes_calls == 32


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
    remote_seg1 = store.list_segments()[0]
    (dup_dir / "sealed-llm_usage-00000001.jsonl.zst").write_bytes(store.get_bytes(remote_seg1))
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
    (rec_dir / "open-audit_body-00000001.jsonl").write_bytes(
        line0 + b"{corrupt_mid_line\n" + line2 + b'{"torn_eof'
    )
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
                    with pytest.raises(exc_cls) as exc_info:
                        await reg_err.provider.complete(
                            LLMRequest(
                                profile_id="actor_main",
                                company_id=cid,
                                messages=(LLMMessage(role="user", content=canary_prompt),),
                            )
                        )
                    # Bearer secret must be redacted even inside LLMError message!
                    assert canary_secret not in str(exc_info.value)

        assert_zero_body_diagnostic_logs(
            [r.getMessage() for r in caplog.records],
            forbidden_markers=(canary_secret, canary_prompt),
        )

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
