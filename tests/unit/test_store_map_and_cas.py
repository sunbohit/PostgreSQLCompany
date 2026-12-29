"""Offline unit tests for TC-05 CAS object storage and declarative ``store_map``."""

from __future__ import annotations

from pathlib import Path

import pytest

from pgcompany.contracts.config import MAX_PG_INLINE_BINARY_BYTES
from pgcompany.store.cas import (
    CASIntegrityError,
    InlineBinaryLimitError,
    LocalCASStore,
    assert_inline_binary_allowed,
    compute_sha256,
)
from pgcompany.store.store_map import (
    STORE_MAP,
    UnregisteredStorePathError,
    assert_role_can_access,
    classify_store_path,
    filter_snapshot_paths,
)


def test_inline_binary_redline_allows_64kb_and_rejects_above() -> None:
    assert_inline_binary_allowed(b"x" * MAX_PG_INLINE_BINARY_BYTES)
    with pytest.raises(InlineBinaryLimitError):
        assert_inline_binary_allowed(b"x" * (MAX_PG_INLINE_BINARY_BYTES + 1))


def test_local_cas_deduplicates_100kb_payload_and_verifies_hash(tmp_path: Path) -> None:
    cas = LocalCASStore(tmp_path / "cas")
    payload = b"Meridian-PDF-Byte-" * 5_800  # > 100 KB
    assert len(payload) > 100_000

    digest1, path1, existed1 = cas.put_bytes_local(payload)
    digest2, path2, existed2 = cas.put_bytes_local(payload)

    assert digest1 == digest2 == compute_sha256(payload)
    assert path1 == path2
    assert existed1 is False
    assert existed2 is True
    assert cas.count_physical_blobs() == 1
    assert cas.get_bytes(digest1) == payload

    # Tampering with stored file must trigger integrity failure on read
    path1.write_bytes(b"corrupted")
    with pytest.raises(CASIntegrityError, match="hash mismatch"):
        cas.get_bytes(digest1)


def test_store_map_snapshot_whitelist_excludes_logs_artifacts_and_local() -> None:
    candidates = [
        "blobs/ab/cd/abcdef",
        "snapshots/company-1/seq-10.json",
        "logs/company-1/worker-a/boot-1/0001.jsonl.zst",
        "exports/job-123/bundle.zip",
        "_local/spool/open.jsonl",
    ]
    kept = filter_snapshot_paths(candidates)
    assert kept == [
        "blobs/ab/cd/abcdef",
        "snapshots/company-1/seq-10.json",
    ]
    assert all(entry.download_on_boot is False for entry in STORE_MAP)


@pytest.mark.parametrize(
    "bad_path",
    [
        "unknown/file.bin",
        "../escape.txt",
        "blobs/../../etc/passwd",
        "/abs/path/file.bin",
        "C:/Windows/win.ini",
        "",
    ],
)
def test_store_map_rejects_unregistered_and_unsafe_paths(bad_path: str) -> None:
    with pytest.raises(UnregisteredStorePathError):
        classify_store_path(bad_path)


def test_store_map_role_authorization() -> None:
    entry = assert_role_can_access("logs/w1/seg.zst", "log_segments", mode="write")
    assert entry.kind == "audit_log"
    with pytest.raises(PermissionError):
        assert_role_can_access("logs/w1/seg.zst", "kernel", mode="write")
    with pytest.raises(PermissionError):
        assert_role_can_access("blobs/aa/bb/cc", "log_spool", mode="read")
