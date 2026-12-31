"""Two-pass conflict-free downstream adapter planner, streaming writer & final validator (TC-26).

Strictly obeys ``R4-OPS-VIA-KERNEL`` and ``R11-DIRECTOR-NO-EVAL-SECRETS``:
- Imports ONLY pure ``contracts/`` and whitelisted read-only ``store/`` modules.
- ZERO direct or transitive imports of ``evaluation/`` or ``task_cases_repo``.
- Pass 2 streams CAS blobs in 1 MiB chunks and PG text bodies via ``fetchmany()``, writing
  directories or disk-backed ZIP archives without ever buffering a full ZIP in RAM.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.archive import (
    FORBIDDEN_ARCHIVE_TABLES,
    ArchiveIntegrityError,
    ArchiveSecurityError,
    validate_safe_relative_path,
)
from pgcompany.contracts.export import (
    DOWNSTREAM_PACKAGE_FORMAT_VERSION,
    DownstreamOutputFormat,
    ExportAddedItem,
    ExportExcludedNonBusinessItem,
    ExportLossReport,
    ExportOmittedItem,
    PlannedContainerAlias,
    PlannedDownstreamFile,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.verification import SplitTag
from pgcompany.operations._exporter_validate import (
    check_file_directory_prefix_collisions as check_file_directory_prefix_collisions,
)
from pgcompany.operations._exporter_validate import (
    collect_ancestor_dir_prefixes,
)
from pgcompany.operations._exporter_validate import (
    validate_downstream_package as validate_downstream_package,
)
from pgcompany.operations._exporter_validate import (
    validate_zip_members_safe as validate_zip_members_safe,
)
from pgcompany.store._archive_parquet import (
    CASReadSource,
    assert_export_dir_ready,
    commit_staged_export_dir,
    create_staging_export_dir,
    resolve_cas_blob_path_readonly,
    stream_copy_and_verify_file,
)
from pgcompany.store.export_queries import (
    DownstreamPlanSnapshot,
    stream_downstream_entity_bodies,
)

_STREAM_CHUNK_BYTES: int = 1024 * 1024

_FORBIDDEN_OS_ROOT_SEGMENTS: frozenset[str] = frozenset(
    {
        "bin",
        "boot",
        "dev",
        "etc",
        "home",
        "mnt",
        "opt",
        "proc",
        "root",
        "sbin",
        "srv",
        "sys",
        "system32",
        "tmp",
        "users",
        "usr",
        "var",
        "windows",
    }
)


def _validate_downstream_raw_path(
    raw_path: str,
    path_source: str,
    *,
    allow_workspace_root_slash: bool,
) -> str:
    """Validate an entity's export path fail-closed before planning or copying any byte."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ArchiveSecurityError(f"Empty downstream export path rejected: {raw_path!r}")
    if "\x00" in raw_path:
        raise ArchiveSecurityError(f"NUL byte in downstream path rejected: {raw_path!r}")
    if raw_path.startswith("\\"):
        raise ArchiveSecurityError(f"Backslash-rooted absolute path rejected: {raw_path!r}")

    candidate = raw_path
    if path_source == "path" and allow_workspace_root_slash:
        norm_slashes = raw_path.replace("\\", "/")
        if norm_slashes.startswith("/") and not norm_slashes.startswith("//"):
            stripped = norm_slashes[1:]
            first_seg = stripped.split("/", 1)[0].lower() if stripped else ""
            if first_seg and first_seg not in _FORBIDDEN_OS_ROOT_SEGMENTS:
                candidate = stripped
    return validate_safe_relative_path(candidate, forbid_scripts=True)


def _append_disambiguation_suffix(rel_path: str, suffix_num: int) -> str:
    posix = PurePosixPath(rel_path)
    new_name = f"{posix.stem}__{suffix_num}{posix.suffix}"
    if str(posix.parent) in ("", "."):
        return new_name
    return f"{posix.parent.as_posix()}/{new_name}"


def build_conflict_free_plan(
    snapshot: DownstreamPlanSnapshot,
    *,
    allow_workspace_root_slash: bool = True,
) -> tuple[tuple[PlannedContainerAlias, ...], tuple[PlannedDownstreamFile, ...], ExportLossReport]:
    """Pass 1: Turn SQL window-annotated rows into globally conflict-free container & file plans."""
    # 1a. Global container alias reservation (case-insensitive)
    reserved_containers: set[str] = set()
    for c in snapshot.containers:
        base_name = c.display_name.strip() or c.group_id
        if c.alias_rank == 1:
            reserved_containers.add(base_name.lower())

    planned_containers: list[PlannedContainerAlias] = []
    container_name_by_id: dict[str, str] = {}
    renamed_containers: list[dict[str, str]] = []
    added_items: list[ExportAddedItem] = [
        ExportAddedItem("manifest", "export_manifest.json", "Signed downstream package manifest"),
        ExportAddedItem(
            "metadata", "metadata/containers.jsonl", "Planned container/group alias mapping"
        ),
        ExportAddedItem(
            "metadata", "metadata/records.jsonl", "Per-file metadata & verified SHA-256 index"
        ),
        ExportAddedItem(
            "metadata", "metadata/loss_report.json", "Three-list honest export accounting report"
        ),
    ]

    for c in snapshot.containers:
        base_name = c.display_name.strip() or c.group_id
        if c.alias_rank == 1:
            final_name = base_name
            renamed = False
            reason: str | None = None
        else:
            n = max(2, c.alias_rank)
            final_name = f"{base_name}__{n}"
            while final_name.lower() in reserved_containers:
                n += 1
                final_name = f"{base_name}__{n}"
            reserved_containers.add(final_name.lower())
            renamed = True
            reason = f"case_insensitive_container_alias_collision(group_size={c.alias_group_size})"
            renamed_containers.append(
                {"group_id": c.group_id, "original_name": base_name, "planned_name": final_name}
            )
            added_items.append(
                ExportAddedItem("container_rename", final_name, f"{base_name} -> {final_name}")
            )
        container_name_by_id[c.group_id] = final_name
        planned_containers.append(
            PlannedContainerAlias(
                group_id=c.group_id,
                group_kind=c.group_kind,
                original_name=base_name,
                planned_name=final_name,
                renamed=renamed,
                rename_reason=reason,
            )
        )

    # 1b. Validate EVERY raw path fail-closed BEFORE assigning suffixes or writing any byte
    validated_paths: list[str] = [
        _validate_downstream_raw_path(
            ent.raw_rel_path,
            ent.path_source,
            allow_workspace_root_slash=allow_workspace_root_slash,
        )
        for ent in snapshot.entities
    ]

    # Collect all case-insensitive strict ancestor directory prefixes so files like "/reports"
    # NEVER collide with nested paths like "/reports/plan.docx" (unextractable in dir & ZIP).
    reserved_dir_prefixes: set[str] = collect_ancestor_dir_prefixes(validated_paths)

    # Reserve all non-colliding / rank-1 lowercased file paths that do NOT collide with a dir
    reserved_paths: set[str] = set()
    for ent, norm_path in zip(snapshot.entities, validated_paths, strict=True):
        low = norm_path.lower()
        if ent.path_rank == 1 and low not in reserved_dir_prefixes:
            reserved_paths.add(low)

    planned_files: list[PlannedDownstreamFile] = []
    renamed_files: list[dict[str, str]] = []
    shadowed_body_count = 0
    for ent, norm_path in zip(snapshot.entities, validated_paths, strict=True):
        low = norm_path.lower()
        hits_dir_prefix = low in reserved_dir_prefixes
        if ent.path_rank == 1 and not hits_dir_prefix:
            final_rel = norm_path
            path_renamed = False
            rename_reason: str | None = None
        else:
            n = max(2, ent.path_rank)
            final_rel = _append_disambiguation_suffix(norm_path, n)
            while final_rel.lower() in reserved_paths or final_rel.lower() in reserved_dir_prefixes:
                n += 1
                final_rel = _append_disambiguation_suffix(norm_path, n)
            reserved_paths.add(final_rel.lower())
            path_renamed = True
            rename_reason = (
                "file_vs_directory_prefix_collision"
                if hits_dir_prefix
                else f"case_insensitive_path_collision(group_size={ent.path_group_size})"
            )
            renamed_files.append(
                {
                    "entity_id": ent.entity_id,
                    "original_rel_path": norm_path,
                    "planned_rel_path": final_rel,
                }
            )
            added_items.append(
                ExportAddedItem(
                    "path_disambiguation",
                    f"files/{final_rel}",
                    f"{norm_path} -> {final_rel} ({rename_reason})",
                )
            )

        has_nonempty_body = (
            ent.has_nonempty_body_text
            if ent.has_nonempty_body_text is not None
            else (ent.body_byte_size > 0)
        )
        if ent.binary_sha256 is not None and has_nonempty_body:
            shadowed_body_count += 1

        byte_size = (
            ent.blob_byte_size
            if ent.binary_sha256 is not None and ent.blob_byte_size is not None
            else ent.body_byte_size
        )
        mime_type = ent.blob_mime_type or "text/plain; charset=utf-8"
        planned_files.append(
            PlannedDownstreamFile(
                entity_id=ent.entity_id,
                version=ent.version,
                entity_type=ent.entity_type,
                title=ent.title,
                original_rel_path=norm_path,
                planned_rel_path=final_rel,
                path_renamed=path_renamed,
                rename_reason=rename_reason,
                parent_entity_id=ent.parent_entity_id,
                planned_container_name=(
                    container_name_by_id.get(ent.parent_entity_id)
                    if ent.parent_entity_id is not None
                    else None
                ),
                binary_sha256=ent.binary_sha256,
                content_sha256=ent.content_sha256,
                byte_size=byte_size,
                mime_type=mime_type,
                actor_id=ent.actor_id,
                occurred_at=ent.occurred_at,
                available_at=ent.available_at,
                acl_tokens=ent.acl_tokens,
                metadata=ent.metadata,
            )
        )

    # 1c. Honest 3-list loss/change accounting
    omitted_items: list[ExportOmittedItem] = [
        ExportOmittedItem(
            "internal_field",
            "entity_versions.origin_kind",
            "Internal simulation provenance field stripped from downstream business export",
            count=len(planned_files),
        )
    ]
    if shadowed_body_count > 0:
        omitted_items.append(
            ExportOmittedItem(
                "entity_field",
                "entity_versions.body_text_shadowed_by_binary_blob",
                "Non-empty entity_versions.body_text omitted because CAS binary attachment bytes "
                "were exported for the record",
                count=shadowed_body_count,
            )
        )
    for k, reason_txt in (
        ("deleted_entity_heads", "Logically deleted entities excluded from live downstream export"),
        (
            "non_exported_entity_versions",
            "Superseded/future historical entity_versions not materialized in head view",
        ),
        ("actor_memories", "Subjective Layer-3 memories excluded from business file export"),
        ("sim_event_queue", "Simulation event queue excluded from business file export"),
        ("command_receipts", "Kernel command receipts excluded from business file export"),
        ("visibility_receipts", "Internal visibility audit receipts excluded from export"),
    ):
        cnt = int(snapshot.omitted_counts.get(k, 0))
        if cnt > 0:
            omitted_items.append(ExportOmittedItem("business_table", k, reason_txt, count=cnt))

    excluded_items = [
        ExportExcludedNonBusinessItem(
            tbl, "Physically excluded per Plan 13 §3.3 & R11 (control/eval/runtime table)"
        )
        for tbl in sorted(FORBIDDEN_ARCHIVE_TABLES)
    ]
    excluded_items.append(
        ExportExcludedNonBusinessItem(
            "log_segments/",
            "Raw LLM/audit log segments permanently excluded per store_map.py",
        )
    )

    loss_report = ExportLossReport(
        omitted_items=tuple(omitted_items),
        added_items=tuple(added_items),
        excluded_non_business_items=tuple(excluded_items),
        renamed_files=tuple(renamed_files),
        renamed_containers=tuple(renamed_containers),
    )
    return tuple(planned_containers), tuple(planned_files), loss_report


def stream_directory_to_zip(src_dir: Path, zip_path: Path) -> Path:
    """Stream all non-symlink files from ``src_dir`` into a disk-backed atomic ZIP archive."""
    if src_dir.is_symlink() or not src_dir.is_dir():
        raise ArchiveSecurityError(f"ZIP source must be a real directory: {src_dir}")
    if zip_path.exists() and zip_path.is_symlink():
        raise ArchiveSecurityError(f"ZIP destination must not be a symlink: {zip_path}")
    resolved_src = src_dir.resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".pgc-zip-", suffix=".zip", dir=str(zip_path.parent))
    os.close(fd)
    tmp_zip = Path(tmp_name)

    rel_files: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(resolved_src, followlinks=False):
        dirnames.sort()
        cur_dir = Path(dirpath)
        for dname in dirnames:
            if (cur_dir / dname).is_symlink():
                raise ArchiveSecurityError(f"Symlink directory rejected in ZIP source: {dname}")
        for fname in sorted(filenames):
            fpath = cur_dir / fname
            if fpath.is_symlink():
                raise ArchiveSecurityError(f"Symlink file rejected in ZIP source: {fpath}")
            resolved_f = fpath.resolve()
            if not resolved_f.is_relative_to(resolved_src):
                raise ArchiveSecurityError(f"Path escape rejected in ZIP source: {fpath}")
            arcname = validate_safe_relative_path(
                resolved_f.relative_to(resolved_src).as_posix(), forbid_scripts=True
            )
            rel_files.append((arcname, resolved_f))

    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, fpath in rel_files:
                with fpath.open("rb") as src_fh, zf.open(arcname, mode="w") as dst_fh:
                    while True:
                        chunk = src_fh.read(_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        dst_fh.write(chunk)
        os.replace(tmp_zip, zip_path)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise
    return zip_path


def _write_json_bytes_to_zip(zf: zipfile.ZipFile, arcname: str, payload: bytes) -> tuple[str, int]:
    digest = hashlib.sha256(payload).hexdigest()
    with zf.open(arcname, mode="w") as fh:
        fh.write(payload)
    return digest, len(payload)


def _stream_file_into_zip(
    zf: zipfile.ZipFile,
    *,
    src_path: Path,
    arcname: str,
    expected_sha256: str,
) -> tuple[str, int]:
    if src_path.is_symlink():
        raise ArchiveSecurityError(f"Refusing to stream symlink into ZIP: {src_path}")
    h = hashlib.sha256()
    total = 0
    with src_path.open("rb") as src_fh, zf.open(arcname, mode="w") as dst_fh:
        while True:
            chunk = src_fh.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
            dst_fh.write(chunk)
            total += len(chunk)
    actual = h.hexdigest()
    if actual != expected_sha256.strip().lower():
        raise ArchiveIntegrityError(
            f"CAS blob SHA-256 mismatch for {arcname!r}: actual={actual} != {expected_sha256}"
        )
    return actual, total


def _build_downstream_manifest(
    *,
    company_id: UUID,
    split_tag: SplitTag,
    snapshot_seq: int,
    as_of: datetime,
    file_entries: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    sorted_files = sorted(file_entries, key=lambda e: str(e["path"]))
    payload: dict[str, Any] = {
        "package_format_version": DOWNSTREAM_PACKAGE_FORMAT_VERSION,
        "company_id": str(company_id),
        "split_tag": split_tag,
        "snapshot_seq": snapshot_seq,
        "as_of_utc": as_of.astimezone(UTC).isoformat(),
        "file_count": len(sorted_files),
        "files": sorted_files,
    }
    manifest_sha = canonical_sha256(payload)
    payload["manifest_sha256"] = manifest_sha
    return payload, manifest_sha


def write_downstream_package_streaming(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    split_tag: SplitTag,
    snapshot_seq: int,
    as_of: datetime,
    output_path: Path,
    output_format: DownstreamOutputFormat,
    planned_containers: tuple[PlannedContainerAlias, ...],
    planned_files: tuple[PlannedDownstreamFile, ...],
    loss_report: ExportLossReport,
    cas_root: CASReadSource | Path | str | None,
    batch_size: int = 512,
    overwrite: bool = False,
) -> tuple[dict[str, str], str]:
    """Pass 2: Stream CAS binaries & PG text bodies into directory or disk-backed ZIP."""
    if output_path.is_symlink():
        raise ArchiveSecurityError(f"Export output_path must not be a symlink: {output_path}")

    binary_items = [p for p in planned_files if p.binary_sha256 is not None]
    text_items = [p for p in planned_files if p.binary_sha256 is None]
    if binary_items and cas_root is None:
        raise ArchiveIntegrityError(
            "Downstream export contains CAS binary attachments; provide cas_root/cas_store"
        )
    text_by_key = {(p.entity_id, p.version): p for p in text_items}
    text_pairs = [(p.entity_id, p.version) for p in text_items]

    written_hashes: dict[str, str] = {}
    manifest_entries: list[dict[str, Any]] = []
    record_lines: list[str] = []

    containers_bytes = (
        "\n".join(
            json.dumps(c.to_dict(), sort_keys=True, ensure_ascii=False) for c in planned_containers
        )
        + ("\n" if planned_containers else "")
    ).encode("utf-8")
    loss_bytes = json.dumps(
        loss_report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False
    ).encode("utf-8")

    if output_format == "directory":
        target_dir = assert_export_dir_ready(output_path, overwrite=overwrite)
        stage_dir = create_staging_export_dir(target_dir)
        try:
            for p in binary_items:
                if p.binary_sha256 is None or cas_root is None:
                    raise ArchiveIntegrityError("Missing CAS reference during directory export")
                src_blob = resolve_cas_blob_path_readonly(cas_root, p.binary_sha256)
                arcname = f"files/{p.planned_rel_path}"
                n_bytes = stream_copy_and_verify_file(
                    src_blob, stage_dir / arcname, expected_sha256=p.binary_sha256
                )
                written_hashes[p.planned_rel_path] = p.binary_sha256
                manifest_entries.append(
                    {"path": arcname, "sha256": p.binary_sha256, "bytes": n_bytes}
                )
                record_lines.append(
                    json.dumps(
                        p.to_metadata_dict(written_sha256=p.binary_sha256, written_bytes=n_bytes),
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                )
            for eid, ver, body_text in stream_downstream_entity_bodies(
                conn, company_id=company_id, entity_version_pairs=text_pairs, batch_size=batch_size
            ):
                p = text_by_key[(eid, ver)]
                arcname = f"files/{p.planned_rel_path}"
                dst = stage_dir / arcname
                dst.parent.mkdir(parents=True, exist_ok=True)
                data = body_text.encode("utf-8")
                sha = hashlib.sha256(data).hexdigest()
                dst.write_bytes(data)
                written_hashes[p.planned_rel_path] = sha
                manifest_entries.append({"path": arcname, "sha256": sha, "bytes": len(data)})
                record_lines.append(
                    json.dumps(
                        p.to_metadata_dict(written_sha256=sha, written_bytes=len(data)),
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                )

            if len(written_hashes) != len(planned_files):
                raise ArchiveIntegrityError(
                    f"Downstream Pass-2 completeness mismatch: wrote {len(written_hashes)} "
                    f"files != {len(planned_files)} planned files"
                )

            records_bytes = (
                "\n".join(sorted(record_lines)) + ("\n" if record_lines else "")
            ).encode("utf-8")
            for meta_rel, payload in (
                ("metadata/containers.jsonl", containers_bytes),
                ("metadata/records.jsonl", records_bytes),
                ("metadata/loss_report.json", loss_bytes),
            ):
                dst_meta = stage_dir / meta_rel
                dst_meta.parent.mkdir(parents=True, exist_ok=True)
                dst_meta.write_bytes(payload)
                manifest_entries.append(
                    {
                        "path": meta_rel,
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                    }
                )
            manifest_obj, manifest_sha = _build_downstream_manifest(
                company_id=company_id,
                split_tag=split_tag,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                file_entries=manifest_entries,
            )
            (stage_dir / "export_manifest.json").write_text(
                json.dumps(manifest_obj, indent=2, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )
            commit_staged_export_dir(stage_dir, target_dir, overwrite=overwrite)
            return written_hashes, manifest_sha
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    # output_format == "zip": disk-backed tempfile ZIP (ZERO full-archive in-memory BytesIO)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".pgc-ds-", suffix=".zip", dir=str(output_path.parent))
    os.close(fd)
    tmp_zip = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in binary_items:
                if p.binary_sha256 is None or cas_root is None:
                    raise ArchiveIntegrityError("Missing CAS reference during ZIP export")
                src_blob = resolve_cas_blob_path_readonly(cas_root, p.binary_sha256)
                arcname = f"files/{p.planned_rel_path}"
                sha, n_bytes = _stream_file_into_zip(
                    zf, src_path=src_blob, arcname=arcname, expected_sha256=p.binary_sha256
                )
                written_hashes[p.planned_rel_path] = sha
                manifest_entries.append({"path": arcname, "sha256": sha, "bytes": n_bytes})
                record_lines.append(
                    json.dumps(
                        p.to_metadata_dict(written_sha256=sha, written_bytes=n_bytes),
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                )
            for eid, ver, body_text in stream_downstream_entity_bodies(
                conn,
                company_id=company_id,
                entity_version_pairs=text_pairs,
                batch_size=batch_size,
            ):
                p = text_by_key[(eid, ver)]
                arcname = f"files/{p.planned_rel_path}"
                data = body_text.encode("utf-8")
                sha, n_bytes = _write_json_bytes_to_zip(zf, arcname, data)
                written_hashes[p.planned_rel_path] = sha
                manifest_entries.append({"path": arcname, "sha256": sha, "bytes": n_bytes})
                record_lines.append(
                    json.dumps(
                        p.to_metadata_dict(written_sha256=sha, written_bytes=n_bytes),
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                )

            if len(written_hashes) != len(planned_files):
                raise ArchiveIntegrityError(
                    f"Downstream Pass-2 completeness mismatch: wrote {len(written_hashes)} "
                    f"files != {len(planned_files)} planned files"
                )

            records_bytes = (
                "\n".join(sorted(record_lines)) + ("\n" if record_lines else "")
            ).encode("utf-8")
            for meta_rel, payload in (
                ("metadata/containers.jsonl", containers_bytes),
                ("metadata/records.jsonl", records_bytes),
                ("metadata/loss_report.json", loss_bytes),
            ):
                sha, n_bytes = _write_json_bytes_to_zip(zf, meta_rel, payload)
                manifest_entries.append({"path": meta_rel, "sha256": sha, "bytes": n_bytes})

            manifest_obj, manifest_sha = _build_downstream_manifest(
                company_id=company_id,
                split_tag=split_tag,
                snapshot_seq=snapshot_seq,
                as_of=as_of,
                file_entries=manifest_entries,
            )
            _write_json_bytes_to_zip(
                zf,
                "export_manifest.json",
                json.dumps(manifest_obj, indent=2, sort_keys=True, ensure_ascii=False).encode(
                    "utf-8"
                ),
            )
        os.replace(tmp_zip, output_path)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise
    return written_hashes, manifest_sha


__all__ = [
    "build_conflict_free_plan",
    "check_file_directory_prefix_collisions",
    "stream_directory_to_zip",
    "validate_downstream_package",
    "validate_zip_members_safe",
    "write_downstream_package_streaming",
]
