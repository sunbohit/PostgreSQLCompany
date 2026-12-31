"""Fail-closed whole-package validators for native ``Plan 13`` & downstream exports (TC-26).

Split from ``operations/_exporter_downstream.py`` to keep all modules cleanly under ``R8``
headroom. Covered by ``R11-DIRECTOR-NO-EVAL-SECRETS`` (zero ``evaluation/`` or ``task_cases``).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import zipfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from pgcompany.contracts.archive import (
    FORBIDDEN_ARCHIVE_TABLES,
    ArchiveIntegrityError,
    ArchiveSecurityError,
    validate_safe_relative_path,
)
from pgcompany.contracts.export import (
    DownstreamOutputFormat,
    DownstreamValidatorVerdict,
    contains_forbidden_key_recursive,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.store._archive_parquet import compute_file_sha256_and_size
from pgcompany.store._archive_verify import verify_enterprise_archive

_STREAM_CHUNK_BYTES: int = 1024 * 1024


def _reject_non_finite(token: str) -> Any:
    raise ArchiveIntegrityError(f"Non-finite JSON constant in export manifest: {token!r}")


def collect_ancestor_dir_prefixes(rel_paths: Iterable[str]) -> set[str]:
    """Return all lowercase strict ancestor directory prefixes across ``rel_paths``."""
    prefixes: set[str] = set()
    for rel in rel_paths:
        parts = PurePosixPath(rel).parts
        for depth in range(1, len(parts)):
            prefixes.add("/".join(parts[:depth]).lower())
    return prefixes


def check_file_directory_prefix_collisions(rel_paths: Iterable[str]) -> list[str]:
    """Detect any file path that collides case-insensitively with an ancestor directory prefix."""
    norm_list = list(rel_paths)
    file_lows = {p.lower() for p in norm_list}
    dir_lows = collect_ancestor_dir_prefixes(norm_list)
    overlaps = sorted(file_lows & dir_lows)
    return [
        f"File/directory prefix collision (unextractable archive path): {col!r}" for col in overlaps
    ]


def validate_zip_members_safe(zip_path: Path) -> tuple[list[str], list[str]]:
    """Inspect every ZIP member for symlinks, Zip Slip, ADS, scripts, CI dups & dir collisions."""
    errors: list[str] = []
    members: list[str] = []
    seen_lower: set[str] = set()
    if zip_path.is_symlink() or not zip_path.is_file():
        return [], [f"ZIP file missing or is a symlink: {zip_path}"]
    try:
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                unix_mode = info.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    errors.append(f"Symlink ZIP entry rejected: {info.filename!r}")
                    continue
                try:
                    norm = validate_safe_relative_path(info.filename, forbid_scripts=True)
                except ArchiveSecurityError as exc:
                    errors.append(str(exc))
                    continue
                low = norm.lower()
                if low in seen_lower:
                    errors.append(f"Case-insensitive duplicate ZIP member: {norm!r}")
                    continue
                seen_lower.add(low)
                members.append(norm)
    except Exception as exc:
        errors.append(f"Unreadable ZIP archive {zip_path}: {exc}")
        return members, errors

    errors.extend(check_file_directory_prefix_collisions(members))
    return members, errors


def _stream_zip_member_sha_and_size(zf: zipfile.ZipFile, rel: str) -> tuple[str, int]:
    h = hashlib.sha256()
    sz = 0
    with zf.open(rel, mode="r") as fh:
        while True:
            chunk = fh.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
            sz += len(chunk)
    return h.hexdigest(), sz


def _verify_downstream_manifest_and_records(
    *,
    raw_manifest_text: str,
    actual_non_manifest_files: set[str],
    hash_and_size_fn: Callable[[str], tuple[str, int]],
    records_jsonl_text: str | None,
    errors: list[str],
) -> None:
    try:
        manifest = json.loads(raw_manifest_text, parse_constant=_reject_non_finite)
    except Exception as exc:
        errors.append(f"Corrupt export_manifest.json: {exc}")
        return
    declared_sha = str(manifest.get("manifest_sha256", ""))
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if canonical_sha256(body) != declared_sha:
        errors.append("export_manifest.json manifest_sha256 mismatch")

    declared_entries = manifest.get("files", [])
    declared_paths = {str(e["path"]) for e in declared_entries if isinstance(e, Mapping)}
    if actual_non_manifest_files != declared_paths:
        errors.append("Package members do not match export_manifest.json files[]")
    for entry in declared_entries:
        rel = str(entry["path"])
        if rel not in actual_non_manifest_files:
            errors.append(f"Missing declared file: {rel}")
            continue
        sha, sz = hash_and_size_fn(rel)
        if sha != entry["sha256"] or sz != entry["bytes"]:
            errors.append(f"Integrity mismatch for {rel!r}")
    if records_jsonl_text is not None:
        for ln in records_jsonl_text.splitlines():
            if not ln.strip():
                continue
            try:
                rec_obj = json.loads(ln, parse_constant=_reject_non_finite)
            except Exception as exc:
                errors.append(f"Corrupt JSON line in metadata/records.jsonl: {exc}")
                break
            if contains_forbidden_key_recursive(rec_obj):
                errors.append("Internal field 'origin_kind' leaked into metadata/records.jsonl")
                break


def validate_downstream_package(
    package_path: Path,
    *,
    output_format: DownstreamOutputFormat,
) -> DownstreamValidatorVerdict:
    """Built-in fail-closed structural, security, and SHA-256 final check for downstream packs."""
    errors: list[str] = []
    if output_format == "directory":
        if package_path.is_symlink() or not package_path.is_dir():
            return DownstreamValidatorVerdict(
                is_valid=False,
                errors=(f"Downstream package directory invalid or symlink: {package_path}",),
                message="Invalid downstream package directory",
                validator_name="builtin_downstream",
            )
        resolved_root = package_path.resolve()
        disk_files: set[str] = set()
        seen_lower: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
            cur = Path(dirpath)
            for dn in dirnames:
                if (cur / dn).is_symlink():
                    errors.append(f"Symlink directory rejected: {cur / dn}")
            for fn in filenames:
                fp = cur / fn
                if fp.is_symlink():
                    errors.append(f"Symlink file rejected: {fp}")
                    continue
                rfp = fp.resolve()
                if not rfp.is_relative_to(resolved_root):
                    errors.append(f"Path escape rejected: {fp}")
                    continue
                try:
                    norm = validate_safe_relative_path(
                        rfp.relative_to(resolved_root).as_posix(), forbid_scripts=True
                    )
                except ArchiveSecurityError as exc:
                    errors.append(str(exc))
                    continue
                if norm.lower() in seen_lower:
                    errors.append(f"Case-insensitive duplicate path: {norm!r}")
                seen_lower.add(norm.lower())
                disk_files.add(norm)

        errors.extend(check_file_directory_prefix_collisions(disk_files))
        if "export_manifest.json" not in disk_files:
            errors.append("Missing export_manifest.json")
        else:
            rec_path = resolved_root / "metadata/records.jsonl"
            _verify_downstream_manifest_and_records(
                raw_manifest_text=(resolved_root / "export_manifest.json").read_text(
                    encoding="utf-8"
                ),
                actual_non_manifest_files=disk_files - {"export_manifest.json"},
                hash_and_size_fn=lambda rel: compute_file_sha256_and_size(resolved_root / rel),
                records_jsonl_text=rec_path.read_text(encoding="utf-8")
                if rec_path.is_file()
                else None,
                errors=errors,
            )
        return DownstreamValidatorVerdict(
            is_valid=not errors,
            errors=tuple(errors),
            message="OK" if not errors else "; ".join(errors),
            validator_name="builtin_downstream",
        )

    members, zip_errors = validate_zip_members_safe(package_path)
    errors.extend(zip_errors)
    member_set = set(members)
    if "export_manifest.json" not in member_set:
        errors.append("ZIP missing export_manifest.json")
    else:
        with zipfile.ZipFile(package_path, mode="r") as zf:
            _verify_downstream_manifest_and_records(
                raw_manifest_text=zf.read("export_manifest.json").decode("utf-8"),
                actual_non_manifest_files=member_set - {"export_manifest.json"},
                hash_and_size_fn=lambda rel: _stream_zip_member_sha_and_size(zf, rel),
                records_jsonl_text=(
                    zf.read("metadata/records.jsonl").decode("utf-8")
                    if "metadata/records.jsonl" in member_set
                    else None
                ),
                errors=errors,
            )
    return DownstreamValidatorVerdict(
        is_valid=not errors,
        errors=tuple(errors),
        message="OK" if not errors else "; ".join(errors),
        validator_name="builtin_downstream_zip",
    )


def validate_native_archive_dir_and_zip(
    archive_dir: Path,
    *,
    zip_path: Path | None,
) -> DownstreamValidatorVerdict:
    """Verify native ``Plan 13`` archive directory AND full streaming ZIP member/SHA parity."""
    errors: list[str] = []
    manifest = None
    try:
        manifest = verify_enterprise_archive(archive_dir)
        for entry in manifest.files:
            if entry.path.startswith("tables/") and entry.path.endswith(".parquet"):
                stem = entry.path[len("tables/") : -len(".parquet")]
                if stem in FORBIDDEN_ARCHIVE_TABLES:
                    errors.append(f"Forbidden table leaked into Enterprise Archive: {stem!r}")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

    if zip_path is not None:
        members, zip_errs = validate_zip_members_safe(zip_path)
        errors.extend(zip_errs)
        member_set = set(members)
        if "manifest.json" not in member_set:
            errors.append("Native archive ZIP missing manifest.json")
        for m in members:
            if m.startswith("tables/") and m.endswith(".parquet"):
                stem = m[len("tables/") : -len(".parquet")]
                if stem in FORBIDDEN_ARCHIVE_TABLES:
                    errors.append(f"Forbidden table leaked into archive ZIP: {stem!r}")
        if manifest is not None and not zip_errs and "manifest.json" in member_set:
            expected_members = {e.path for e in manifest.files} | {"manifest.json"}
            missing_in_zip = sorted(expected_members - member_set)
            extra_in_zip = sorted(member_set - expected_members)
            if missing_in_zip:
                errors.append(f"Native archive ZIP missing declared files: {missing_in_zip}")
            if extra_in_zip:
                errors.append(f"Native archive ZIP contains undeclared files: {extra_in_zip}")
            dir_manifest_sha, dir_manifest_size = compute_file_sha256_and_size(
                archive_dir.resolve() / "manifest.json"
            )
            with zipfile.ZipFile(zip_path, mode="r") as zf:
                z_m_sha, z_m_sz = _stream_zip_member_sha_and_size(zf, "manifest.json")
                if z_m_sha != dir_manifest_sha or z_m_sz != dir_manifest_size:
                    errors.append(
                        "Native archive ZIP manifest.json differs from directory manifest.json"
                    )
                for entry in manifest.files:
                    if entry.path not in member_set:
                        continue
                    z_sha, z_sz = _stream_zip_member_sha_and_size(zf, entry.path)
                    if z_sha != entry.sha256 or z_sz != entry.bytes:
                        errors.append(
                            f"Native archive ZIP integrity mismatch for {entry.path!r}: "
                            f"got ({z_sha[:12]}, {z_sz}) != expected ({entry.sha256[:12]}, "
                            f"{entry.bytes})"
                        )

    return DownstreamValidatorVerdict(
        is_valid=not errors,
        errors=tuple(errors),
        message="OK" if not errors else "; ".join(errors),
        validator_name="builtin_native_archive",
    )


__all__ = [
    "check_file_directory_prefix_collisions",
    "collect_ancestor_dir_prefixes",
    "validate_downstream_package",
    "validate_native_archive_dir_and_zip",
    "validate_zip_members_safe",
]
