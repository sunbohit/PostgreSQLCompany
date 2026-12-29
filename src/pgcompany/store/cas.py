"""Local Content-Addressed Storage (CAS) with PostgreSQL ``blob_objects`` deduplication (TC-05).

Enforces ADR-0001 storage redline 1:
- Binaries larger than ``MAX_PG_INLINE_BINARY_BYTES`` (64 KiB) must never be stored inline
  inside PostgreSQL table columns; they are persisted immutably by SHA-256 in CAS.
- Duplicate content writes reuse the exact single physical blob file and atomically increment
  ``blob_objects.ref_count``.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg

from pgcompany.contracts.config import MAX_PG_INLINE_BINARY_BYTES


class InlineBinaryLimitError(ValueError):
    """Raised when attempting to place a binary exceeding the 64 KiB inline PG redline."""


class CASIntegrityError(RuntimeError):
    """Raised when a stored CAS blob fails SHA-256 integrity verification or is missing."""


@dataclass(frozen=True)
class StoredBlob:
    binary_sha256: str
    byte_size: int
    mime_type: str
    storage_uri: str
    ref_count: int
    existed_on_disk: bool


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def assert_inline_binary_allowed(
    data: bytes,
    *,
    max_inline_bytes: int = MAX_PG_INLINE_BINARY_BYTES,
) -> None:
    """Enforce the 64 KiB redline preventing large binaries from entering PG table columns."""
    if len(data) > max_inline_bytes:
        raise InlineBinaryLimitError(
            f"Binary size {len(data)} bytes exceeds PostgreSQL inline limit "
            f"({max_inline_bytes} bytes); persist in CAS object storage instead."
        )


def _validate_sha256_hex(digest: str) -> str:
    cleaned = digest.strip().lower()
    if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
        raise ValueError(f"Invalid SHA-256 hex digest: {digest!r}")
    return cleaned


class LocalCASStore:
    """Content-addressed local directory store rooted at ``<root>/blobs/aa/bb/<sha256>``."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).resolve()
        self._blobs_dir = self._root / "blobs"
        self._blobs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def relative_blob_path(self, binary_sha256: str) -> str:
        digest = _validate_sha256_hex(binary_sha256)
        return f"blobs/{digest[:2]}/{digest[2:4]}/{digest}"

    def physical_path(self, binary_sha256: str) -> Path:
        digest = _validate_sha256_hex(binary_sha256)
        return self._blobs_dir / digest[:2] / digest[2:4] / digest

    def put_bytes_local(self, data: bytes) -> tuple[str, Path, bool]:
        """Write immutable bytes atomically by SHA-256. Returns (sha256, path, already_existed)."""
        digest = compute_sha256(data)
        target = self.physical_path(digest)
        if target.is_file():
            return digest, target, True

        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".cas-tmp-", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except PermissionError:
            # On Windows, concurrent writers to the exact same immutable SHA-256 can hit
            # PermissionError if another process just finalized or opened the target file.
            tmp_path.unlink(missing_ok=True)
            if target.is_file():
                return digest, target, True
            raise
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return digest, target, False

    def put_bytes(
        self,
        conn: psycopg.Connection[Any],
        data: bytes,
        *,
        mime_type: str = "application/octet-stream",
    ) -> StoredBlob:
        """Persist bytes in local CAS and atomically upsert ``blob_objects`` ref_count in PG."""
        digest, _, existed = self.put_bytes_local(data)
        storage_uri = f"cas://{self.relative_blob_path(digest)}"
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO blob_objects (
                    binary_sha256, byte_size, mime_type, storage_uri, ref_count
                )
                VALUES (%s, %s, %s, %s, 1)
                ON CONFLICT (binary_sha256)
                DO UPDATE SET ref_count = blob_objects.ref_count + 1
                RETURNING byte_size, mime_type, storage_uri, ref_count
                """,
                (digest, len(data), mime_type, storage_uri),
            )
            row = cur.fetchone()
        if row is None:
            raise CASIntegrityError(f"Failed to upsert blob_objects metadata for {digest}")
        return StoredBlob(
            binary_sha256=digest,
            byte_size=int(row[0]),
            mime_type=str(row[1]),
            storage_uri=str(row[2]),
            ref_count=int(row[3]),
            existed_on_disk=existed,
        )

    def get_bytes(self, binary_sha256: str, *, verify_hash: bool = True) -> bytes:
        """Read immutable blob bytes and verify SHA-256 integrity."""
        digest = _validate_sha256_hex(binary_sha256)
        target = self.physical_path(digest)
        if not target.is_file():
            raise CASIntegrityError(f"CAS blob not found on disk: {digest}")
        payload = target.read_bytes()
        if verify_hash and compute_sha256(payload) != digest:
            raise CASIntegrityError(f"CAS blob hash mismatch for {digest}")
        return payload

    def count_physical_blobs(self) -> int:
        return sum(
            1 for p in self._blobs_dir.rglob("*") if p.is_file() and not p.name.startswith(".")
        )
