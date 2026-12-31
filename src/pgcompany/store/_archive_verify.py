"""Verification, compatibility-gate, and row-remapping helpers for ``archive_importer.py``."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.archive import (
    ARCHIVE_TABLE_COLUMNS,
    AUTHORITATIVE_ARCHIVE_TABLES,
    BUILTIN_DOMAIN_PACK_VERSIONS,
    KNOWN_ALEMBIC_REVISIONS,
    MINIMUM_ARCHIVE_ALEMBIC_REVISION,
    ArchiveCompatibilityError,
    ArchiveIntegrityError,
    ArchiveSecurityError,
    DomainPackCatalog,
    EnterpriseArchiveManifest,
    validate_archive_member_path,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.store._archive_parquet import (
    compute_file_sha256_and_size,
    iter_parquet_table_rows,
)


def _reject_non_finite(token: str) -> Any:
    raise ArchiveIntegrityError(f"Non-finite JSON constant in manifest.json: {token!r}")


def scan_archive_directory_fail_closed(archive_root: Path) -> set[str]:
    """Walk ``archive_root`` without following symlinks and whitelist every physical file."""
    if not archive_root.exists():
        raise ArchiveIntegrityError(f"Archive directory does not exist: {archive_root}")
    if archive_root.is_symlink() or not archive_root.is_dir():
        raise ArchiveSecurityError(
            f"Archive root must be a real directory (symlinks forbidden): {archive_root}"
        )
    resolved_root = archive_root.resolve()
    found_files: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        cur_dir = Path(dirpath)
        for dname in dirnames:
            dpath = cur_dir / dname
            if dpath.is_symlink():
                raise ArchiveSecurityError(f"Symlink directory rejected in archive: {dpath}")
        for fname in filenames:
            fpath = cur_dir / fname
            if fpath.is_symlink():
                raise ArchiveSecurityError(f"Symlink file rejected in archive: {fpath}")
            resolved_f = fpath.resolve()
            if not resolved_f.is_relative_to(resolved_root):
                raise ArchiveSecurityError(f"Path escape outside archive root rejected: {fpath}")
            rel_posix = resolved_f.relative_to(resolved_root).as_posix()
            found_files.add(validate_archive_member_path(rel_posix))

    return found_files


def verify_enterprise_archive(
    archive_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> EnterpriseArchiveManifest:
    """Steps 0–1: Fail-closed directory scan, ``manifest_sha256``, and per-file SHA-256 check."""
    root = Path(archive_dir)
    disk_files = scan_archive_directory_fail_closed(root)
    if "manifest.json" not in disk_files:
        raise ArchiveIntegrityError(f"Archive missing required manifest.json: {root}")

    manifest_path = root.resolve() / "manifest.json"
    try:
        raw_obj = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
    except ArchiveIntegrityError:
        raise
    except Exception as exc:
        raise ArchiveIntegrityError(f"Failed to parse manifest.json: {exc}") from exc

    if not isinstance(raw_obj, dict):
        raise ArchiveIntegrityError("manifest.json top-level payload must be a JSON object")

    raw_files = raw_obj.get("files")
    if isinstance(raw_files, list):
        for item in raw_files:
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                validate_archive_member_path(item["path"])

    try:
        manifest = EnterpriseArchiveManifest.model_validate(raw_obj)
    except ArchiveSecurityError:
        raise
    except Exception as exc:
        raise ArchiveIntegrityError(f"Invalid manifest.json schema: {exc}") from exc

    manifest.verify_manifest_sha256(expected_sha256=expected_manifest_sha256)

    declared_paths = {e.path for e in manifest.files}
    disk_non_manifest = disk_files - {"manifest.json"}
    extra_on_disk = sorted(disk_non_manifest - declared_paths)
    if extra_on_disk:
        raise ArchiveSecurityError(
            f"Undeclared files found inside archive directory: {extra_on_disk}"
        )
    missing_on_disk = sorted(declared_paths - disk_non_manifest)
    if missing_on_disk:
        raise ArchiveIntegrityError(
            f"Manifest declares files missing from archive directory: {missing_on_disk}"
        )

    for tbl in AUTHORITATIVE_ARCHIVE_TABLES:
        expected_rel = f"tables/{tbl}.parquet"
        if expected_rel not in declared_paths:
            raise ArchiveIntegrityError(
                f"Archive missing mandatory authoritative table file: {expected_rel!r}"
            )

    resolved_root = root.resolve()
    for entry in manifest.files:
        fpath = resolved_root / entry.path
        actual_sha, actual_size = compute_file_sha256_and_size(fpath)
        if actual_size != entry.bytes:
            raise ArchiveIntegrityError(
                f"File byte size mismatch for {entry.path!r}: "
                f"declared={entry.bytes} != actual={actual_size}"
            )
        if actual_sha != entry.sha256:
            raise ArchiveIntegrityError(
                f"SHA-256 tamper detected for {entry.path!r}: "
                f"declared={entry.sha256} != actual={actual_sha}"
            )

    return manifest


def check_alembic_compatibility(
    cur: psycopg.Cursor[Any],
    *,
    archive_revision: str,
) -> None:
    cur.execute("SELECT version_num FROM alembic_version LIMIT 1")
    row = cur.fetchone()
    if row is None:
        raise ArchiveCompatibilityError("Target database has no alembic_version row")
    db_rev = str(row[0])

    if archive_revision not in KNOWN_ALEMBIC_REVISIONS:
        raise ArchiveCompatibilityError(
            f"Archive alembic_revision={archive_revision!r} is unknown to this pgcompany version"
        )
    if db_rev not in KNOWN_ALEMBIC_REVISIONS:
        raise ArchiveCompatibilityError(
            f"Target DB alembic_version={db_rev!r} is not in KNOWN_ALEMBIC_REVISIONS"
        )
    min_idx = KNOWN_ALEMBIC_REVISIONS.index(MINIMUM_ARCHIVE_ALEMBIC_REVISION)
    arch_idx = KNOWN_ALEMBIC_REVISIONS.index(archive_revision)
    db_idx = KNOWN_ALEMBIC_REVISIONS.index(db_rev)
    if arch_idx < min_idx:
        raise ArchiveCompatibilityError(
            f"Archive revision {archive_revision!r} predates minimum supported "
            f"{MINIMUM_ARCHIVE_ALEMBIC_REVISION!r}"
        )
    if arch_idx > db_idx:
        raise ArchiveCompatibilityError(
            f"Archive revision {archive_revision!r} is newer than target DB {db_rev!r}; "
            "run pgcompany-db-upgrade first"
        )


def resolve_installed_pack_versions(
    *,
    registry: DomainPackCatalog | None,
    installed_pack_versions: Mapping[str, str] | None,
) -> dict[str, str]:
    if registry is not None:
        return {pid: str(registry.get(pid).pack_version) for pid in registry.list_packs()}
    if installed_pack_versions is not None:
        return {str(k): str(v) for k, v in installed_pack_versions.items()}
    return dict(BUILTIN_DOMAIN_PACK_VERSIONS)


def check_domain_pack_compatibility(
    manifest: EnterpriseArchiveManifest,
    *,
    pack_versions: Mapping[str, str],
    expected_pack_manifest_sha256: str | None = None,
    allow_minor_pack_version_drift: bool = False,
) -> None:
    if manifest.domain_pack not in pack_versions:
        raise ArchiveCompatibilityError(
            f"Archive domain_pack={manifest.domain_pack!r} is not registered "
            f"(available: {sorted(pack_versions)})"
        )
    installed_ver = pack_versions[manifest.domain_pack]
    if installed_ver != manifest.domain_pack_ver:
        if allow_minor_pack_version_drift:
            m_maj = manifest.domain_pack_ver.split(".", 1)[0]
            p_maj = installed_ver.split(".", 1)[0]
            if m_maj != p_maj:
                raise ArchiveCompatibilityError(
                    f"Major domain_pack_ver mismatch for {manifest.domain_pack!r}: "
                    f"archive={manifest.domain_pack_ver!r} vs installed={installed_ver!r}"
                )
        else:
            raise ArchiveCompatibilityError(
                f"domain_pack_ver mismatch for {manifest.domain_pack!r}: "
                f"archive={manifest.domain_pack_ver!r} vs installed={installed_ver!r}"
            )
    if expected_pack_manifest_sha256 is not None:
        exp = expected_pack_manifest_sha256.strip().lower()
        if manifest.pack_manifest_sha256 != exp:
            raise ArchiveCompatibilityError(
                f"pack_manifest_sha256 mismatch: archive={manifest.pack_manifest_sha256!r} "
                f"!= expected={exp!r}"
            )


def _remap_reservation_refs_in_dict(
    raw_json: Any,
    res_id_map: Mapping[str, str],
) -> tuple[dict[str, Any] | None, bool]:
    if not res_id_map or raw_json is None:
        return None, False
    obj: dict[str, Any]
    if isinstance(raw_json, str):
        parsed = json.loads(raw_json)
        if not isinstance(parsed, dict):
            return None, False
        obj = parsed
    elif isinstance(raw_json, Mapping):
        obj = dict(raw_json)
    else:
        return None, False

    changed = False
    raw_ids = obj.get("reservation_ids")
    if isinstance(raw_ids, list):
        new_ids = [res_id_map.get(str(item), str(item)) for item in raw_ids]
        if new_ids != raw_ids:
            obj["reservation_ids"] = new_ids
            changed = True
    raw_single = obj.get("reservation_id")
    if isinstance(raw_single, str) and raw_single in res_id_map:
        obj["reservation_id"] = res_id_map[raw_single]
        changed = True
    return (obj, True) if changed else (None, False)


def build_reservation_id_map(
    archive_root: Path,
    *,
    source_company_id: UUID,
    target_company_id: UUID,
) -> dict[str, str]:
    res_map: dict[str, str] = {}
    for row in iter_parquet_table_rows(
        archive_root / "tables/resource_reservations.parquet", "resource_reservations"
    ):
        row_cid = row[1] if isinstance(row[1], UUID) else UUID(str(row[1]))
        if row_cid != source_company_id:
            raise ArchiveIntegrityError(
                f"Cross-company row smuggling detected in table 'resource_reservations': "
                f"row company_id={row_cid} != manifest.company_id={source_company_id}"
            )
        old_rid = str(row[0])
        res_map[old_rid] = str(uuid.uuid5(target_company_id, f"res:{old_rid}"))
    return res_map


def remap_company_row(
    row: Sequence[Any],
    *,
    target_company_id: UUID,
    manifest: EnterpriseArchiveManifest,
    parent_exists: bool,
) -> tuple[Any, ...]:
    vals = list(row)
    vals[0] = target_company_id
    vals[4] = "initializing"
    vals[6] = None
    vals[7] = None
    cfg_raw = vals[17]
    cfg: dict[str, Any] = (
        json.loads(cfg_raw)
        if isinstance(cfg_raw, str)
        else (dict(cfg_raw) if isinstance(cfg_raw, Mapping) else {})
    )
    cfg.setdefault("split_tag", manifest.split_tag)
    if target_company_id != manifest.company_id:
        cfg["archive_source_company_id"] = str(manifest.company_id)
    old_parent = vals[13]
    if old_parent is not None and not parent_exists:
        cfg["archive_original_parent_company_id"] = str(old_parent)
        vals[13] = None
    vals[17] = cfg
    return tuple(vals)


def iter_remapped_rows(
    table_name: str,
    rows: Iterable[tuple[Any, ...]],
    *,
    source_company_id: UUID,
    target_company_id: UUID,
    remapped: bool,
    res_id_map: Mapping[str, str] | None = None,
) -> Iterator[tuple[Any, ...]]:
    cols = ARCHIVE_TABLE_COLUMNS[table_name]
    cid_idx = cols.index("company_id") if "company_id" in cols else -1
    eff_res_map = res_id_map or {}
    for row in rows:
        if cid_idx >= 0:
            raw_cid = row[cid_idx]
            row_cid = raw_cid if isinstance(raw_cid, UUID) else UUID(str(raw_cid))
            if row_cid != source_company_id:
                raise ArchiveIntegrityError(
                    f"Cross-company row smuggling detected in table {table_name!r}: "
                    f"row company_id={row_cid} != manifest.company_id={source_company_id}"
                )
        if not remapped:
            yield row
            continue
        vals = list(row)
        if cid_idx >= 0:
            vals[cid_idx] = target_company_id
        if table_name == "resource_reservations":
            old_rid = str(vals[0])
            vals[0] = (
                UUID(eff_res_map[old_rid])
                if old_rid in eff_res_map
                else uuid.uuid5(target_company_id, f"res:{old_rid}")
            )
        elif table_name == "company_snapshots":
            vals[0] = uuid.uuid5(target_company_id, f"snap:{vals[0]}")
        elif table_name == "entity_versions" and eff_res_map:
            new_meta, changed = _remap_reservation_refs_in_dict(vals[17], eff_res_map)
            if changed and new_meta is not None:
                vals[17] = new_meta
                bin_sha = str(vals[18]).strip() if vals[18] is not None else None
                vals[19] = canonical_sha256(
                    {
                        "entity_type": str(vals[3]),
                        "parent_entity_id": str(vals[4]) if vals[4] is not None else None,
                        "title": str(vals[15]),
                        "body_text": str(vals[16]),
                        "metadata": new_meta,
                        "binary_sha256": bin_sha,
                        "is_deleted": bool(vals[21]),
                    }
                )
        elif table_name == "sim_event_queue" and eff_res_map:
            new_payload, changed = _remap_reservation_refs_in_dict(vals[7], eff_res_map)
            if changed and new_payload is not None:
                vals[7] = new_payload
        yield tuple(vals)


__all__ = [
    "build_reservation_id_map",
    "check_alembic_compatibility",
    "check_domain_pack_compatibility",
    "iter_remapped_rows",
    "remap_company_row",
    "resolve_installed_pack_versions",
    "scan_archive_directory_fail_closed",
    "verify_enterprise_archive",
]
