"""Safe business exporters for ``Plan 13`` Enterprise Archives & two-pass downstream packs (TC-26).

Architecture & Security Redlines:
- **``R11-DIRECTOR-NO-EVAL-SECRETS`` physical layering**: this module exclusively handles
  business Enterprise Archives and downstream adapter packages. It physically excludes
  ``control_interventions``, ``action_ledger``, ``task_cases``, and all 6 runtime/cache tables,
  and has ZERO direct or transitive references to ``evaluation/`` or ``task_cases``.
  Evaluation task package export & ``approval_sha256`` live strictly in
  ``pgcompany.evaluation.release_approval``.
- **``split_tag`` anti-contamination wall**: never mixes ``train``, ``val``, and
  ``eval_holdout`` inside a single archive or multi-company batch, and refuses to re-label a
  company's declared ``split_tag``.
- **Whole-package ``is_valid`` final gate**: blocks ``{is_valid: False, errors: []}`` as well
  as skipped/exceptioning validators; never reports ``Ready`` unless ``verdict.ready is True``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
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
    ArchiveBatchCompanySpec,
    DownstreamExportResult,
    DownstreamOutputFormat,
    DownstreamPackageValidator,
    DownstreamValidatorVerdict,
    ExportReadinessStatus,
    ExportSplitMismatchError,
    ExportValidationBlockedError,
    MultiCompanyArchiveExportResult,
    NativeArchiveExportResult,
    combine_validator_verdicts,
    normalize_validator_verdict,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.verification import SplitTag
from pgcompany.operations._exporter_downstream import (
    build_conflict_free_plan,
    stream_directory_to_zip,
    validate_downstream_package,
    validate_zip_members_safe,
    write_downstream_package_streaming,
)
from pgcompany.store._archive_parquet import CASReadSource, dump_company_to_archive_dir
from pgcompany.store._archive_verify import verify_enterprise_archive
from pgcompany.store.export_queries import (
    CompanyExportHeader,
    fetch_company_export_headers,
    plan_downstream_export_sql,
)


def run_final_validation_gate(
    package_path: Path,
    *,
    builtin_validator: Callable[[Path], DownstreamValidatorVerdict],
    external_validator: DownstreamPackageValidator | None = None,
    skip_validation: bool = False,
) -> DownstreamValidatorVerdict:
    """Execute built-in + optional external whole-package validation strictly fail-closed."""
    if skip_validation:
        return DownstreamValidatorVerdict(
            is_valid=False,
            errors=(),
            message="Validation explicitly skipped (never marked Ready)",
            validator_name="skipped",
            skipped=True,
        )

    verdicts: list[DownstreamValidatorVerdict] = []
    try:
        verdicts.append(builtin_validator(package_path))
    except Exception as exc:
        verdicts.append(
            DownstreamValidatorVerdict(
                is_valid=False,
                errors=(f"builtin_validator_exception: {type(exc).__name__}: {exc}",),
                message=str(exc),
                validator_name="builtin",
            )
        )

    if external_validator is not None:
        try:
            raw_ext = external_validator(package_path)
            verdicts.append(normalize_validator_verdict(raw_ext, default_validator_name="external"))
        except Exception as exc:
            verdicts.append(
                DownstreamValidatorVerdict(
                    is_valid=False,
                    errors=(f"external_validator_exception: {type(exc).__name__}: {exc}",),
                    message=str(exc),
                    validator_name="external",
                )
            )

    return combine_validator_verdicts(tuple(verdicts))


def _resolve_verified_company_split(
    header: CompanyExportHeader,
    *,
    expected_split_tag: SplitTag | None,
) -> SplitTag:
    if expected_split_tag is not None and header.split_tag != expected_split_tag:
        raise ExportSplitMismatchError(
            f"Company {header.company_id} has split_tag={header.split_tag!r}, "
            f"cannot export under expected_split_tag={expected_split_tag!r}"
        )
    return header.split_tag


def _validate_native_archive_dir_and_zip(
    archive_dir: Path,
    *,
    zip_path: Path | None,
) -> DownstreamValidatorVerdict:
    errors: list[str] = []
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
        if "manifest.json" not in set(members):
            errors.append("Native archive ZIP missing manifest.json")
        for m in members:
            if m.startswith("tables/") and m.endswith(".parquet"):
                stem = m[len("tables/") : -len(".parquet")]
                if stem in FORBIDDEN_ARCHIVE_TABLES:
                    errors.append(f"Forbidden table leaked into archive ZIP: {stem!r}")

    return DownstreamValidatorVerdict(
        is_valid=not errors,
        errors=tuple(errors),
        message="OK" if not errors else "; ".join(errors),
        validator_name="builtin_native_archive",
    )


def export_enterprise_archive(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    output_dir: str | Path,
    company_slug: str,
    expected_split_tag: SplitTag | None = None,
    pgcompany_version: str = "0.2.0",
    include_embeddings: bool = True,
    embedding_model_id: str | None = None,
    cas_store: CASReadSource | Path | str | None = None,
    pack_manifest_sha256: str | None = None,
    generation_mode: str = "simulation",
    models_used: Sequence[str] = (),
    allow_non_terminal_lifecycle: bool = False,
    stream_batch_size: int = 4_096,
    zip_output_path: str | Path | None = None,
    validator: DownstreamPackageValidator | None = None,
    skip_validation: bool = False,
    raise_on_blocked: bool = True,
) -> NativeArchiveExportResult:
    """Export one company into a verified, split-isolated ``Plan 13`` Enterprise Archive."""
    t0 = time.monotonic()
    validate_safe_relative_path(f"{company_slug}/manifest.json", forbid_scripts=True)
    out_dir = Path(output_dir)
    if out_dir.exists() and out_dir.is_symlink():
        raise ArchiveSecurityError(f"Export output_dir must not be a symlink: {out_dir}")
    zip_dst = Path(zip_output_path) if zip_output_path is not None else None
    if zip_dst is not None and zip_dst.exists() and zip_dst.is_symlink():
        raise ArchiveSecurityError(f"Export zip_output_path must not be a symlink: {zip_dst}")

    headers = fetch_company_export_headers(conn, [company_id])
    header = headers.get(company_id)
    if header is None:
        raise ValueError(f"Company {company_id} does not exist")
    eff_split = _resolve_verified_company_split(header, expected_split_tag=expected_split_tag)

    manifest = dump_company_to_archive_dir(
        conn,
        company_id=company_id,
        output_dir=out_dir,
        company_slug=company_slug,
        split_tag=eff_split,
        pgcompany_version=pgcompany_version,
        include_embeddings=include_embeddings,
        embedding_model_id=embedding_model_id,
        cas_store=cas_store,
        pack_manifest_sha256=pack_manifest_sha256,
        generation_mode=generation_mode,
        models_used=models_used,
        allow_non_terminal_lifecycle=allow_non_terminal_lifecycle,
        stream_batch_size=stream_batch_size,
    )

    if zip_dst is not None:
        stream_directory_to_zip(out_dir.resolve(), zip_dst)

    validation_target = zip_dst if zip_dst is not None else out_dir.resolve()
    verdict = run_final_validation_gate(
        validation_target,
        builtin_validator=lambda _p: _validate_native_archive_dir_and_zip(
            out_dir.resolve(), zip_path=zip_dst
        ),
        external_validator=validator,
        skip_validation=skip_validation,
    )
    result = NativeArchiveExportResult(
        company_id=company_id,
        company_slug=company_slug,
        split_tag=eff_split,
        output_dir=out_dir.resolve(),
        zip_path=zip_dst.resolve() if zip_dst is not None else None,
        manifest=manifest,
        readiness_status=verdict.readiness_status,
        verdict=verdict,
        excluded_tables=tuple(sorted(FORBIDDEN_ARCHIVE_TABLES)),
        elapsed_seconds=round(time.monotonic() - t0, 4),
    )
    if result.readiness_status == "Blocked" and raise_on_blocked:
        raise ExportValidationBlockedError(
            f"Native Enterprise Archive validation blocked for {company_slug!r}: "
            f"{verdict.message or verdict.errors}",
            verdict=verdict,
            result=result,
        )
    return result


def export_enterprise_archive_batch(
    conn: psycopg.Connection[Any],
    *,
    companies: Sequence[ArchiveBatchCompanySpec],
    output_root: str | Path,
    expected_split_tag: SplitTag | None = None,
    pgcompany_version: str = "0.2.0",
    include_embeddings: bool = True,
    embedding_model_id: str | None = None,
    cas_store: CASReadSource | Path | str | None = None,
    allow_non_terminal_lifecycle: bool = False,
    validator: DownstreamPackageValidator | None = None,
    skip_validation: bool = False,
    raise_on_blocked: bool = True,
) -> MultiCompanyArchiveExportResult:
    """Export multiple companies strictly partitioned by ``split_tag`` (blocks mixed splits)."""
    t0 = time.monotonic()
    if not companies:
        raise ValueError("export_enterprise_archive_batch requires at least one company")

    seen_slugs: set[str] = set()
    for spec in companies:
        validate_safe_relative_path(f"{spec.company_slug}/manifest.json", forbid_scripts=True)
        low_slug = spec.company_slug.lower()
        if low_slug in seen_slugs:
            raise ValueError(f"Duplicate company_slug in archive batch: {spec.company_slug!r}")
        seen_slugs.add(low_slug)

    # Pre-flight split_tag anti-contamination wall BEFORE writing a single byte to disk
    headers = fetch_company_export_headers(conn, [s.company_id for s in companies])
    missing = [str(s.company_id) for s in companies if s.company_id not in headers]
    if missing:
        raise ValueError(f"Company ID(s) not found for batch export: {missing}")

    splits_found = {headers[s.company_id].split_tag for s in companies}
    if len(splits_found) > 1:
        detail = {str(s.company_id): headers[s.company_id].split_tag for s in companies}
        raise ExportSplitMismatchError(
            f"Refusing to mix multiple split_tag values in one archive batch: {detail}"
        )
    batch_split = next(iter(splits_found))
    if expected_split_tag is not None and batch_split != expected_split_tag:
        raise ExportSplitMismatchError(
            f"Batch split_tag={batch_split!r} does not match "
            f"expected_split_tag={expected_split_tag!r}"
        )

    root_dir = Path(output_root)
    if root_dir.exists() and root_dir.is_symlink():
        raise ArchiveSecurityError(f"Batch output_root must not be a symlink: {root_dir}")
    split_dir = root_dir.resolve() / batch_split
    split_dir.mkdir(parents=True, exist_ok=True)

    results: list[NativeArchiveExportResult] = []
    for spec in companies:
        res = export_enterprise_archive(
            conn,
            company_id=spec.company_id,
            output_dir=split_dir / spec.company_slug,
            company_slug=spec.company_slug,
            expected_split_tag=batch_split,
            pgcompany_version=pgcompany_version,
            include_embeddings=include_embeddings,
            embedding_model_id=embedding_model_id,
            cas_store=cas_store,
            pack_manifest_sha256=spec.pack_manifest_sha256,
            generation_mode=spec.generation_mode,
            models_used=spec.models_used,
            allow_non_terminal_lifecycle=allow_non_terminal_lifecycle,
            validator=validator,
            skip_validation=skip_validation,
            raise_on_blocked=raise_on_blocked,
        )
        results.append(res)

    batch_payload: dict[str, Any] = {
        "split_tag": batch_split,
        "company_count": len(results),
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "companies": [
            {
                "company_id": str(r.company_id),
                "company_slug": r.company_slug,
                "manifest_path": f"{r.company_slug}/manifest.json",
                "manifest_sha256": r.manifest.manifest_sha256,
                "readiness_status": r.readiness_status,
            }
            for r in results
        ],
    }
    batch_payload["batch_manifest_sha256"] = canonical_sha256(batch_payload)
    batch_manifest_path = split_dir / "batch_manifest.json"
    batch_manifest_path.write_text(
        json.dumps(batch_payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )

    overall_status: ExportReadinessStatus
    if any(r.readiness_status == "Blocked" for r in results):
        overall_status = "Blocked"
    elif any(r.readiness_status == "Unvalidated" for r in results):
        overall_status = "Unvalidated"
    else:
        overall_status = "Ready"

    return MultiCompanyArchiveExportResult(
        split_tag=batch_split,
        output_root=split_dir,
        batch_manifest_path=batch_manifest_path,
        company_results=tuple(results),
        readiness_status=overall_status,
        elapsed_seconds=round(time.monotonic() - t0, 4),
    )


def export_downstream_adapter_package(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    output_path: str | Path,
    output_format: DownstreamOutputFormat = "directory",
    cas_root: CASReadSource | Path | str | None = None,
    snapshot_seq: int | None = None,
    as_of: datetime | None = None,
    expected_split_tag: SplitTag | None = None,
    allow_workspace_root_slash: bool = True,
    allow_non_terminal_lifecycle: bool = False,
    batch_size: int = 512,
    validator: DownstreamPackageValidator | None = None,
    skip_validation: bool = False,
    raise_on_blocked: bool = True,
) -> DownstreamExportResult:
    """Two-pass conflict-free downstream adapter exporter (streaming dir or disk-backed ZIP)."""
    t0 = time.monotonic()
    if output_format not in ("directory", "zip"):
        raise ValueError(f"Unsupported output_format={output_format!r}")
    out_path = Path(output_path)
    if out_path.exists() and out_path.is_symlink():
        raise ArchiveSecurityError(f"Downstream output_path must not be a symlink: {out_path}")

    # Pass 1: Read-only PG window-function collision planning
    snapshot = plan_downstream_export_sql(
        conn, company_id=company_id, snapshot_seq=snapshot_seq, as_of=as_of
    )
    if (
        snapshot.header.lifecycle_state not in ("finished", "stopped", "archived")
        and not allow_non_terminal_lifecycle
    ):
        raise ArchiveIntegrityError(
            f"Refusing downstream export of non-terminal company {company_id} "
            f"(lifecycle_state={snapshot.header.lifecycle_state!r}); finish/freeze first or "
            "pass allow_non_terminal_lifecycle=True"
        )
    eff_split = _resolve_verified_company_split(
        snapshot.header, expected_split_tag=expected_split_tag
    )
    planned_containers, planned_files, loss_report = build_conflict_free_plan(
        snapshot, allow_workspace_root_slash=allow_workspace_root_slash
    )

    # Pass 2: True streaming copy (CAS in 1 MiB chunks + PG bodies via fetchmany)
    written_hashes, manifest_sha = write_downstream_package_streaming(
        conn,
        company_id=company_id,
        split_tag=eff_split,
        snapshot_seq=snapshot.snapshot_seq,
        as_of=snapshot.as_of,
        output_path=out_path,
        output_format=output_format,
        planned_containers=planned_containers,
        planned_files=planned_files,
        loss_report=loss_report,
        cas_root=cas_root,
        batch_size=batch_size,
    )

    # Step 4: Whole-package final validation gate (blocks is_valid=False with errors=[])
    verdict = run_final_validation_gate(
        out_path.resolve(),
        builtin_validator=lambda p: validate_downstream_package(p, output_format=output_format),
        external_validator=validator,
        skip_validation=skip_validation,
    )
    result = DownstreamExportResult(
        company_id=company_id,
        split_tag=eff_split,
        output_path=out_path.resolve(),
        output_format=output_format,
        snapshot_seq=snapshot.snapshot_seq,
        as_of=snapshot.as_of,
        planned_containers=planned_containers,
        planned_files=planned_files,
        written_file_hashes=written_hashes,
        loss_report=loss_report,
        readiness_status=verdict.readiness_status,
        verdict=verdict,
        manifest_sha256=manifest_sha,
        elapsed_seconds=round(time.monotonic() - t0, 4),
    )
    if result.readiness_status == "Blocked" and raise_on_blocked:
        raise ExportValidationBlockedError(
            f"Downstream export validation blocked for company {company_id}: "
            f"{verdict.message or verdict.errors}",
            verdict=verdict,
            result=result,
        )
    return result


__all__ = [
    "export_downstream_adapter_package",
    "export_enterprise_archive",
    "export_enterprise_archive_batch",
    "run_final_validation_gate",
]
