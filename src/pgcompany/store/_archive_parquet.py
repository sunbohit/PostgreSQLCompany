"""Lazy-loaded ``zstd`` Apache Parquet streaming I/O for ``Plan 13`` Enterprise Archives (TC-25).

Strict core packaging boundary:
- ``pyarrow`` is imported lazily inside functions ONLY so ``pgcompany[core]`` installs never
  fail when importing ``pgcompany.store.archive_importer`` or ``pgcompany.store.bulk_copy``.
- All reads stream via ``pq.ParquetFile.iter_batches()`` so large 500-actor / 150k-entity
  companies never buffer entire tables in memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

import psycopg
from psycopg import sql
from psycopg.types.range import TimestamptzRange

from pgcompany.contracts.archive import (
    ARCHIVE_FORMAT_VERSION,
    ARCHIVE_TABLE_COLUMNS,
    ARCHIVE_TABLE_COPY_TYPES,
    ARCHIVE_TABLE_ORDER_BY,
    AUTHORITATIVE_ARCHIVE_TABLES,
    ArchiveFileEntry,
    ArchiveIntegrityError,
    ArchiveProvenance,
    ArchiveSecurityError,
    CasPackMeta,
    EmbeddingSidecarMeta,
    EnterpriseArchiveManifest,
    default_pgcompany_version,
    validate_company_slug,
)
from pgcompany.contracts.verification import SplitTag

_HASH_BUF_BYTES: int = 1024 * 1024


@runtime_checkable
class CASReadSource(Protocol):
    """Read-only CAS source satisfied by ``LocalCASStore`` without importing write paths."""

    @property
    def root(self) -> Path: ...

    def physical_path(self, binary_sha256: str) -> Path: ...


def resolve_cas_blob_path_readonly(
    cas_source: CASReadSource | Path | str,
    binary_sha256: str,
) -> Path:
    """Resolve a CAS blob path strictly inside its root, checking symlinks BEFORE ``resolve()``."""
    digest = binary_sha256.strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"Invalid SHA-256 hex digest: {binary_sha256!r}")
    if isinstance(cas_source, CASReadSource):
        raw_root = cas_source.root
        candidate = cas_source.physical_path(digest)
    else:
        raw_root = Path(cas_source)
        candidate = raw_root / "blobs" / digest[:2] / digest[2:4] / digest

    # Check symlink on raw_root and EVERY intermediate CAS directory BEFORE calling .resolve()!
    if raw_root.is_symlink():
        raise ArchiveSecurityError(f"CAS root must not be a symlink: {raw_root}")
    p_blobs = raw_root / "blobs"
    p_d1 = p_blobs / digest[:2]
    p_d2 = p_d1 / digest[2:4]
    p_file = p_d2 / digest
    for seg in (p_blobs, p_d1, p_d2, p_file, candidate):
        if seg.is_symlink():
            raise ArchiveSecurityError(f"CAS path component must not be a symlink: {seg}")

    resolved_root = raw_root.resolve()
    resolved = candidate.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ArchiveSecurityError(f"CAS blob escapes CAS root: {candidate}")
    if not resolved.is_file():
        raise ArchiveIntegrityError(f"CAS blob missing on disk: {digest}")
    return resolved


def assert_export_dir_ready(target_dir: Path, *, overwrite: bool) -> Path:
    """Fail-closed preflight check on a directory export destination (blocks symlinks & dirty)."""
    if target_dir.is_symlink():
        raise ArchiveSecurityError(f"Export directory must not be a symlink: {target_dir}")
    if target_dir.exists():
        if not target_dir.is_dir():
            raise ArchiveIntegrityError(
                f"Export directory path exists and is not a directory: {target_dir}"
            )
        if not overwrite and any(target_dir.iterdir()):
            raise ArchiveIntegrityError(
                f"Refusing to export into non-empty directory {target_dir}; "
                "clean the directory first or pass overwrite=True to replace atomically"
            )
    return target_dir


def create_staging_export_dir(target_dir: Path) -> Path:
    """Create a sibling temporary staging directory under ``target_dir.parent``."""
    parent = target_dir.parent
    if parent.is_symlink():
        raise ArchiveSecurityError(f"Export parent directory must not be a symlink: {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=".pgc-export-stage-", dir=str(parent)))


def commit_staged_export_dir(
    stage_dir: Path,
    target_dir: Path,
    *,
    overwrite: bool,
) -> Path:
    """Replace ``target_dir`` cleanly with ``stage_dir`` (rollback-safe, zero stale files)."""
    assert_export_dir_ready(target_dir, overwrite=overwrite)
    if not target_dir.exists():
        stage_dir.rename(target_dir)
        return target_dir.resolve()

    backup_dir = target_dir.parent / f".pgc-export-old-{uuid.uuid4().hex[:10]}"
    target_dir.rename(backup_dir)
    try:
        stage_dir.rename(target_dir)
    except BaseException:
        if not target_dir.exists() and backup_dir.exists():
            backup_dir.rename(target_dir)
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)
    return target_dir.resolve()


def stream_copy_and_verify_file(
    src_path: Path,
    dst_path: Path,
    *,
    expected_sha256: str,
) -> int:
    """Stream-copy ``src_path`` -> ``dst_path`` in 1 MiB chunks while verifying SHA-256."""
    if src_path.is_symlink():
        raise ArchiveSecurityError(f"Refusing to stream symlink file: {src_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cas-copy-", dir=str(dst_path.parent))
    tmp_path = Path(tmp_name)
    h = hashlib.sha256()
    total = 0
    try:
        with src_path.open("rb") as src_fh, os.fdopen(fd, "wb") as dst_fh:
            while True:
                chunk = src_fh.read(_HASH_BUF_BYTES)
                if not chunk:
                    break
                h.update(chunk)
                dst_fh.write(chunk)
                total += len(chunk)
        actual = h.hexdigest()
        if actual != expected_sha256.strip().lower():
            raise ArchiveIntegrityError(
                f"CAS blob SHA-256 mismatch during streaming copy: "
                f"actual={actual} != expected={expected_sha256}"
            )
        os.replace(tmp_path, dst_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return total


def _require_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Plan 13 Parquet Enterprise Archive I/O requires optional dependency 'pyarrow'. "
            "Install it with: pip install 'pgcompany[env]'"
        ) from exc
    return pa, pq


def compute_file_sha256_and_size(path: Path) -> tuple[str, int]:
    """Stream-hash a file in 1 MiB chunks returning ``(sha256_hex, byte_size)``."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_BUF_BYTES)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _arrow_type_for_pg_wire(pa: Any, pg_type: str) -> Any:
    if pg_type in ("uuid", "text", "jsonb", "tstzrange"):
        return pa.string()
    if pg_type == "int2":
        return pa.int16()
    if pg_type == "int4":
        return pa.int32()
    if pg_type == "int8":
        return pa.int64()
    if pg_type == "float4":
        return pa.float32()
    if pg_type == "bool":
        return pa.bool_()
    if pg_type == "timestamptz":
        return pa.timestamp("us", tz="UTC")
    if pg_type == "int4[]":
        return pa.list_(pa.int32())
    if pg_type == "text[]":
        return pa.list_(pa.string())
    if pg_type == "halfvec":
        return pa.list_(pa.float32())
    raise ValueError(f"Unsupported Parquet Arrow mapping for PG type {pg_type!r}")


def _build_arrow_schema(pa: Any, table_name: str) -> Any:
    cols = ARCHIVE_TABLE_COLUMNS[table_name]
    types = ARCHIVE_TABLE_COPY_TYPES[table_name]
    return pa.schema(
        [(col, _arrow_type_for_pg_wire(pa, pg_t)) for col, pg_t in zip(cols, types, strict=True)]
    )


def _encode_value_for_parquet(pg_type: str, val: Any) -> Any:
    if val is None:
        return None
    if pg_type == "uuid":
        return str(val)
    if pg_type == "text":
        return str(val)
    if pg_type in ("int2", "int4", "int8"):
        return int(val)
    if pg_type == "float4":
        return float(val)
    if pg_type == "bool":
        return bool(val)
    if pg_type == "timestamptz":
        if isinstance(val, datetime):
            return val.astimezone(UTC) if val.tzinfo is not None else val.replace(tzinfo=UTC)
        return datetime.fromisoformat(str(val).replace("Z", "+00:00")).astimezone(UTC)
    if pg_type == "jsonb":
        if isinstance(val, str):
            return val
        return json.dumps(val, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    if pg_type == "int4[]":
        return [int(x) for x in val]
    if pg_type == "text[]":
        return [str(x) for x in val]
    if pg_type == "tstzrange":
        if isinstance(val, TimestamptzRange):
            lo = val.lower.astimezone(UTC).isoformat() if val.lower is not None else ""
            hi = val.upper.astimezone(UTC).isoformat() if val.upper is not None else ""
            lb = "[" if val.lower_inc else "("
            ub = "]" if val.upper_inc else ")"
            return f"{lb}{lo},{hi}{ub}"
        return str(val)
    if pg_type == "halfvec":
        if isinstance(val, str):
            stripped = val.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                inner = stripped[1:-1].strip()
                return [float(tok) for tok in inner.split(",")] if inner else []
        return [float(x) for x in val]
    raise ValueError(f"Unsupported Parquet encoding for PG type {pg_type!r}")


def write_parquet_table(
    path: Path,
    table_name: str,
    rows: Iterable[Sequence[Any]],
    *,
    batch_size: int = 8_192,
) -> tuple[int, int, str]:
    """Stream rows to an atomic ``zstd`` Parquet file, returning ``(row_count, bytes, sha256)``."""
    if table_name not in ARCHIVE_TABLE_COLUMNS:
        raise ValueError(f"Unknown archive table {table_name!r}")
    pa, pq = _require_pyarrow()
    cols = ARCHIVE_TABLE_COLUMNS[table_name]
    types = ARCHIVE_TABLE_COPY_TYPES[table_name]
    schema = _build_arrow_schema(pa, table_name)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".pq-tmp-", suffix=".parquet", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)

    total_rows = 0
    buf: list[list[Any]] = [[] for _ in cols]

    def _flush(writer: Any) -> None:
        if not buf[0]:
            return
        arrays = [
            pa.array(col_vals, type=schema.field(idx).type) for idx, col_vals in enumerate(buf)
        ]
        writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=schema))
        for col_vals in buf:
            col_vals.clear()

    try:
        with pq.ParquetWriter(str(tmp_path), schema, compression="zstd") as writer:
            for row in rows:
                if len(row) != len(cols):
                    raise ValueError(
                        f"Table {table_name!r} row expects {len(cols)} columns, got {len(row)}"
                    )
                for idx, (pg_t, val) in enumerate(zip(types, row, strict=True)):
                    buf[idx].append(_encode_value_for_parquet(pg_t, val))
                total_rows += 1
                if len(buf[0]) >= batch_size:
                    _flush(writer)
            _flush(writer)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    digest, size = compute_file_sha256_and_size(path)
    return total_rows, size, digest


def iter_parquet_table_rows(
    path: Path,
    table_name: str,
    *,
    batch_size: int = 4_096,
) -> Iterator[tuple[Any, ...]]:
    """Stream validated rows from a ``Plan 13`` Parquet file without loading the full table."""
    if table_name not in ARCHIVE_TABLE_COLUMNS:
        raise ValueError(f"Unknown archive table {table_name!r}")
    _pa, pq = _require_pyarrow()
    expected_cols = ARCHIVE_TABLE_COLUMNS[table_name]
    try:
        pf = pq.ParquetFile(str(path))
    except Exception as exc:
        raise ArchiveIntegrityError(f"Corrupt or unreadable Parquet file {path}: {exc}") from exc

    actual_cols = tuple(pf.schema_arrow.names)
    if actual_cols != expected_cols:
        raise ArchiveIntegrityError(
            f"Parquet schema mismatch for table {table_name!r}: "
            f"expected columns {expected_cols}, got {actual_cols}"
        )

    for batch in pf.iter_batches(batch_size=batch_size):
        col_lists = [batch.column(i).to_pylist() for i in range(len(expected_cols))]
        n_rows = batch.num_rows
        for r_idx in range(n_rows):
            yield tuple(col_lists[c_idx][r_idx] for c_idx in range(len(expected_cols)))


def _iter_cursor_batches(
    cur: psycopg.Cursor[Any],
    *,
    batch_size: int = 4_096,
) -> Iterator[tuple[Any, ...]]:
    """Stream rows from a psycopg cursor in ``O(batch_size)`` RAM via ``fetchmany``."""
    while True:
        chunk = cur.fetchmany(batch_size)
        if not chunk:
            break
        yield from chunk


def dump_company_to_archive_dir(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    output_dir: str | Path,
    company_slug: str,
    split_tag: SplitTag | None = None,
    pgcompany_version: str | None = None,
    include_embeddings: bool = True,
    embedding_model_id: str | None = None,
    cas_store: CASReadSource | Path | str | None = None,
    pack_manifest_sha256: str | None = None,
    generation_mode: str = "simulation",
    models_used: Sequence[str] = (),
    allow_non_terminal_lifecycle: bool = False,
    stream_batch_size: int = 4_096,
    overwrite: bool = False,
) -> EnterpriseArchiveManifest:
    """Stream one company from PG 17 into a verified ``Plan 13`` Enterprise Archive directory.

    Runs strictly inside a ``SET LOCAL TRANSACTION READ ONLY`` snapshot using ``O(batch)``
    ``fetchmany()`` streaming into a sibling staging directory before atomic commit, writing
    the 17 authoritative tables in canonical ``COLLATE "C"`` order (zero ``control_interventions``,
    zero ``action_ledger``, zero ``task_cases``), optional ``embeddings/`` sidecar, optional
    deduplicated ``cas/`` blobs, and signed ``manifest.json``. Refuses non-terminal companies
    unless ``allow_non_terminal_lifecycle=True``, and refuses non-empty target directories
    unless ``overwrite=True``.
    """
    validate_company_slug(company_slug)
    eff_pgcompany_version = (
        pgcompany_version if pgcompany_version is not None else default_pgcompany_version()
    )
    target_dir = assert_export_dir_ready(Path(output_dir), overwrite=overwrite)
    stage_dir = create_staging_export_dir(target_dir)
    tables_dir = stage_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    file_entries: list[ArchiveFileEntry] = []
    referenced_blobs: list[str] = []

    try:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL TRANSACTION READ ONLY")
            cur.execute("SELECT version_num FROM alembic_version LIMIT 1")
            al_row = cur.fetchone()
            if al_row is None:
                raise ArchiveIntegrityError("Target database has no alembic_version row")
            alembic_rev = str(al_row[0])

            cur.execute(
                """
                SELECT org_name, domain_pack, domain_pack_ver, policy_version,
                       lifecycle_state, current_commit_seq, sim_clock, config_json
                  FROM companies
                 WHERE company_id = %s
                """,
                (company_id,),
            )
            hdr = cur.fetchone()
            if hdr is None:
                raise ValueError(f"Company {company_id} does not exist")
            org_name, domain_pack, domain_pack_ver, policy_ver = (
                str(hdr[0]),
                str(hdr[1]),
                str(hdr[2]),
                str(hdr[3]),
            )
            lifecycle_raw = str(hdr[4])
            final_seq = int(hdr[5])
            sim_clock: datetime = hdr[6]
            cfg_json: dict[str, Any] = dict(hdr[7]) if isinstance(hdr[7], dict) else {}
            eff_split: SplitTag = split_tag or (
                "train"
                if cfg_json.get("split_tag") == "train"
                else ("val" if cfg_json.get("split_tag") == "val" else "eval_holdout")
            )
            eff_lifecycle: Literal["finished", "stopped", "archived"]
            if lifecycle_raw == "finished":
                eff_lifecycle = "finished"
            elif lifecycle_raw == "stopped":
                eff_lifecycle = "stopped"
            elif lifecycle_raw == "archived":
                eff_lifecycle = "archived"
            elif allow_non_terminal_lifecycle:
                eff_lifecycle = "finished"
            else:
                raise ArchiveIntegrityError(
                    f"Refusing to archive non-terminal company {company_id} in "
                    f"lifecycle_state={lifecycle_raw!r}; freeze/finish the company first or pass "
                    "allow_non_terminal_lifecycle=True explicitly"
                )

            cur.execute(
                """
                SELECT actor_kind, COUNT(*)::int
                  FROM actors
                 WHERE company_id = %s
                   AND actor_kind IN ('internal', 'external')
                 GROUP BY actor_kind
                """,
                (company_id,),
            )
            actor_counts: dict[str, int] = {"internal": 0, "external": 0}
            for ak, cnt in cur.fetchall():
                actor_counts[str(ak)] = int(cnt)

            ev_count = 0
            for tbl in AUTHORITATIVE_ARCHIVE_TABLES:
                cols = ARCHIVE_TABLE_COLUMNS[tbl]
                col_sql = sql.SQL(", ").join(sql.Identifier(c) for c in cols)
                order_sql = sql.SQL(ARCHIVE_TABLE_ORDER_BY[tbl])  # static allow-listed literal
                if tbl == "blob_objects":
                    cur.execute(
                        """
                        SELECT b.binary_sha256,
                               b.byte_size,
                               b.mime_type,
                               b.storage_uri,
                               COUNT(ev.entity_id)::bigint AS ref_count,
                               b.created_at
                          FROM blob_objects b
                          JOIN entity_versions ev
                            ON ev.binary_sha256 = b.binary_sha256
                           AND ev.company_id = %s
                         GROUP BY b.binary_sha256, b.byte_size, b.mime_type,
                                  b.storage_uri, b.created_at
                         ORDER BY b.binary_sha256 COLLATE "C" ASC
                        """,
                        (company_id,),
                    )
                else:
                    cur.execute(
                        sql.SQL("SELECT {} FROM {} WHERE company_id = %s ORDER BY {}").format(
                            col_sql, sql.Identifier(tbl), order_sql
                        ),
                        (company_id,),
                    )

                rel = f"tables/{tbl}.parquet"
                if tbl == "companies":
                    comp_rows: list[tuple[Any, ...]] = []
                    for crow in _iter_cursor_batches(cur, batch_size=stream_batch_size):
                        c_list = list(crow)
                        c_list[4] = eff_lifecycle
                        comp_rows.append(tuple(c_list))
                    n_rows, n_bytes, sha = write_parquet_table(
                        stage_dir / rel, tbl, comp_rows, batch_size=stream_batch_size
                    )
                elif tbl == "blob_objects":

                    def _stream_blobs() -> Iterator[tuple[Any, ...]]:
                        for brow in _iter_cursor_batches(cur, batch_size=stream_batch_size):
                            referenced_blobs.append(str(brow[0]).strip())
                            yield brow

                    n_rows, n_bytes, sha = write_parquet_table(
                        stage_dir / rel, tbl, _stream_blobs(), batch_size=stream_batch_size
                    )
                else:
                    n_rows, n_bytes, sha = write_parquet_table(
                        stage_dir / rel,
                        tbl,
                        _iter_cursor_batches(cur, batch_size=stream_batch_size),
                        batch_size=stream_batch_size,
                    )
                    if tbl == "entity_versions":
                        ev_count = n_rows

                file_entries.append(
                    ArchiveFileEntry(path=rel, sha256=sha, bytes=n_bytes, rows=n_rows)
                )

            # Optional embeddings sidecar (true O(batch) streaming!)
            emb_meta = EmbeddingSidecarMeta(included=False)
            if include_embeddings:
                emb_dir = stage_dir / "embeddings"
                emb_dir.mkdir(parents=True, exist_ok=True)
                cur.execute(
                    """
                    SELECT company_id, entity_id, version, chunk_ordinal, entity_type,
                           parent_entity_id, parent_title, owner_actor_id, commit_seq,
                           available_at, superseded_seq, superseded_available_at, acl_tokens,
                           char_start, char_end, title_text, chunk_text, embedding::text
                      FROM search_chunks
                     WHERE company_id = %s
                     ORDER BY entity_id COLLATE "C" ASC, version ASC, chunk_ordinal ASC
                    """,
                    (company_id,),
                )
                rel_sc = "embeddings/search_chunks_384d.parquet"
                n_sc, b_sc, s_sc = write_parquet_table(
                    stage_dir / rel_sc,
                    "search_chunks",
                    _iter_cursor_batches(cur, batch_size=stream_batch_size),
                    batch_size=stream_batch_size,
                )
                file_entries.append(
                    ArchiveFileEntry(path=rel_sc, sha256=s_sc, bytes=b_sc, rows=n_sc)
                )

                cur.execute(
                    """
                    SELECT company_id, bm25_seq, embed_seq, updated_at
                      FROM company_index_watermarks
                     WHERE company_id = %s
                    """,
                    (company_id,),
                )
                rel_wm = "embeddings/company_index_watermarks.parquet"
                n_wm, b_wm, s_wm = write_parquet_table(
                    stage_dir / rel_wm,
                    "company_index_watermarks",
                    _iter_cursor_batches(cur, batch_size=stream_batch_size),
                    batch_size=stream_batch_size,
                )
                file_entries.append(
                    ArchiveFileEntry(path=rel_wm, sha256=s_wm, bytes=b_wm, rows=n_wm)
                )
                emb_meta = EmbeddingSidecarMeta(
                    included=True,
                    model_id=embedding_model_id,
                    dimensions=384,
                    chunk_count=n_sc,
                )

        # Optional CAS blob pack outside DB transaction (true 1 MiB streaming copy + SHA-256 check)
        cas_meta = CasPackMeta(included=False)
        if cas_store is not None and referenced_blobs:
            total_cas_bytes = 0
            for sha_hex in sorted(set(referenced_blobs)):
                src_blob = resolve_cas_blob_path_readonly(cas_store, sha_hex)
                rel_blob = f"cas/blobs/{sha_hex[:2]}/{sha_hex[2:4]}/{sha_hex}"
                dst = stage_dir / rel_blob
                n_blob_bytes = stream_copy_and_verify_file(src_blob, dst, expected_sha256=sha_hex)
                file_entries.append(
                    ArchiveFileEntry(path=rel_blob, sha256=sha_hex, bytes=n_blob_bytes, rows=None)
                )
                total_cas_bytes += n_blob_bytes
            cas_meta = CasPackMeta(
                included=True,
                blob_count=len(set(referenced_blobs)),
                total_bytes=total_cas_bytes,
            )

        manifest = EnterpriseArchiveManifest(
            archive_format_version=ARCHIVE_FORMAT_VERSION,
            pgcompany_version=eff_pgcompany_version,
            alembic_revision=alembic_rev,
            company_id=company_id,
            company_slug=company_slug,
            org_name=org_name,
            domain_pack=domain_pack,
            domain_pack_ver=domain_pack_ver,
            pack_manifest_sha256=pack_manifest_sha256,
            policy_version=policy_ver,
            lifecycle_state=eff_lifecycle,
            split_tag=eff_split,
            final_snapshot_seq=final_seq,
            sim_clock_utc=sim_clock.astimezone(UTC),
            actor_counts=actor_counts,
            entity_version_count=ev_count,
            embedding_sidecar=emb_meta,
            cas_pack=cas_meta,
            provenance=ArchiveProvenance(
                generation_mode=generation_mode,
                models_used=tuple(models_used),
                license="Apache-2.0",
            ),
            files=tuple(sorted(file_entries, key=lambda e: e.path)),
        ).with_computed_sha256()

        manifest_path = stage_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                manifest.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        commit_staged_export_dir(stage_dir, target_dir, overwrite=overwrite)
        return manifest
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


__all__ = [
    "CASReadSource",
    "assert_export_dir_ready",
    "commit_staged_export_dir",
    "compute_file_sha256_and_size",
    "create_staging_export_dir",
    "dump_company_to_archive_dir",
    "iter_parquet_table_rows",
    "resolve_cas_blob_path_readonly",
    "stream_copy_and_verify_file",
    "write_parquet_table",
]
