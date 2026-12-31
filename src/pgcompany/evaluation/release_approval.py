"""Content-bound release approval & isolated evaluation task package exporter (TC-26).

Architecture & Security Redlines:
- Exclusively owns ``task_cases`` release approval and evaluation task package export,
  physically separated from ``pgcompany.operations.exporter`` (``R11-DIRECTOR-NO-EVAL-SECRETS``).
- Strictly obeys ``R3-EVAL-READONLY`` (zero ``kernel/`` or enterprise write ``store/`` imports;
  touches only Layer-4 ``task_cases_repo`` and read-only ``export_queries`` / ``_archive_parquet``).
- Directly binds to PostgreSQL trigger ``trg_task_cases_invalidate_approval`` (migrations
  ``0001`` / ``0002``, **0 new DDL**): any 1-byte mutation to ``bundle_json``, ``contract_json``,
  ``company_id``, or ``input_sha256`` immediately clears ``approval_sha256`` to ``NULL``.
- Enforces strict ``split_tag`` physical isolation (never mixes ``train`` and ``eval_holdout``)
  and whole-package ``is_valid`` final validation (never marks ``{is_valid: False, errors: []}``
  or skipped validation as ``Ready``).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import time
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.archive import (
    ArchiveIntegrityError,
    ArchiveSecurityError,
    validate_safe_relative_path,
)
from pgcompany.contracts.evidence import EvidenceBundle
from pgcompany.contracts.export import (
    ApprovalScope,
    CaseApprovalAuditItem,
    DownstreamOutputFormat,
    DownstreamPackageValidator,
    DownstreamValidatorVerdict,
    EvalPackageCaseFingerprint,
    EvalPackageExportResult,
    EvalPackageManifest,
    ExportSplitMismatchError,
    ExportValidationBlockedError,
    ReleaseApprovalRecord,
    SuiteApprovalAuditResult,
    VerificationKind,
    combine_validator_verdicts,
    normalize_validator_verdict,
)
from pgcompany.contracts.verification import DataProvenance, SplitTag, TaskContract
from pgcompany.evaluation.scorecard import (
    ReleaseBlockedError,
    ScorecardRecord,
    approve_task_case_if_eligible,
)
from pgcompany.store._archive_parquet import compute_file_sha256_and_size
from pgcompany.store.export_queries import fetch_company_export_headers
from pgcompany.store.task_cases_repo import (
    TaskCaseRepositoryError,
    TaskCaseRow,
    append_task_case_result_list_entry,
    fetch_task_case,
    list_suite_cases,
    set_task_case_approval,
)

_STREAM_CHUNK_BYTES: int = 1024 * 1024
_ALLOWED_EVAL_FILES: frozenset[str] = frozenset(
    {
        "eval_manifest.json",
        "tasks/cases.jsonl",
        "approvals/approval_records.jsonl",
    }
)


def _reject_non_finite(token: str) -> Any:
    raise ArchiveIntegrityError(f"Non-finite JSON constant in evaluation package: {token!r}")


def _extract_contract_and_bundle(
    row: TaskCaseRow,
) -> tuple[TaskContract, EvidenceBundle | None, str | None]:
    """Parse and verify integrity of ``contract_json`` and optional ``bundle_json``."""
    if not isinstance(row.contract_json, Mapping):
        raise ReleaseBlockedError(
            f"task_cases({row.suite_id}, {row.case_index}) has missing contract_json"
        )
    try:
        contract = TaskContract.from_dict(row.contract_json)
    except Exception as exc:
        raise ReleaseBlockedError(
            f"task_cases({row.suite_id}, {row.case_index}) has invalid contract_json: {exc}"
        ) from exc

    if row.company_id != contract.anchor.company_id:
        raise ReleaseBlockedError(
            f"task_cases({row.suite_id}, {row.case_index}) company_id mismatch: "
            f"row={row.company_id} != contract={contract.anchor.company_id}"
        )

    if contract.evidence_bundle is not None and not contract.evidence_bundle.verify_integrity():
        raise ReleaseBlockedError(
            f"task_cases({row.suite_id}, {row.case_index}) embedded EvidenceBundle "
            "failed bundle_sha256 integrity verification"
        )

    bundle: EvidenceBundle | None = None
    if row.bundle_json is not None:
        try:
            bundle = EvidenceBundle.from_dict(row.bundle_json)
        except Exception as exc:
            raise ReleaseBlockedError(
                f"task_cases({row.suite_id}, {row.case_index}) has invalid bundle_json: {exc}"
            ) from exc
        if not bundle.verify_integrity():
            raise ReleaseBlockedError(
                f"task_cases({row.suite_id}, {row.case_index}) bundle_json failed "
                "bundle_sha256 integrity verification"
            )
        if (
            contract.evidence_bundle is not None
            and bundle.bundle_sha256 != contract.evidence_bundle.bundle_sha256
        ):
            raise ReleaseBlockedError(
                f"task_cases({row.suite_id}, {row.case_index}) bundle_json digest "
                f"{bundle.bundle_sha256[:12]} disagrees with contract.evidence_bundle "
                f"{contract.evidence_bundle.bundle_sha256[:12]}"
            )
    elif contract.evidence_bundle is not None:
        bundle = contract.evidence_bundle

    bundle_sha = bundle.bundle_sha256 if bundle is not None else None
    return contract, bundle, bundle_sha


def _extract_latest_approval_record(row: TaskCaseRow) -> ReleaseApprovalRecord | None:
    if not isinstance(row.result_json, Mapping):
        return None
    raw_list = row.result_json.get("release_approvals")
    if not isinstance(raw_list, list) or not raw_list:
        return None
    last = raw_list[-1]
    if not isinstance(last, Mapping):
        return None
    cleaned = {k: v for k, v in last.items() if k != "revision_index"}
    return ReleaseApprovalRecord.model_validate(cleaned)


def approve_task_case_release(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    case_index: int,
    approver: str,
    authorization_scope: ApprovalScope,
    data_provenance: DataProvenance,
    verification_kind: VerificationKind,
    verification_evidence_ref: str,
    scorecard_record: ScorecardRecord | None = None,
    approval_id: str | None = None,
) -> tuple[TaskCaseRow, ReleaseApprovalRecord]:
    """Sign and persist a 5-binding content-addressed release approval on ``task_cases``.

    Relies directly on existing PG trigger ``trg_task_cases_invalidate_approval`` (0 new DDL)
    so any later 1-byte mutation to ``bundle_json``, ``contract_json``, ``company_id``, or
    ``input_sha256`` immediately clears ``task_cases.approval_sha256`` to ``NULL``.
    """
    row = fetch_task_case(conn, suite_id=suite_id, case_index=case_index)
    if row is None:
        raise ReleaseBlockedError(f"task_cases({suite_id}, {case_index}) does not exist")
    if row.stage != "verified":
        raise ReleaseBlockedError(
            f"Cannot approve task_cases({suite_id}, {case_index}): "
            f"stage={row.stage!r} (only stage='verified' is eligible)"
        )

    contract, _bundle, bundle_sha = _extract_contract_and_bundle(row)
    if data_provenance != contract.anchor.data_provenance:
        raise ReleaseBlockedError(
            f"Compliance provenance mismatch for {contract.task_id!r}: "
            f"requested={data_provenance!r} != contract.anchor={contract.anchor.data_provenance!r}"
        )

    expected_sha = contract.content_sha256()
    eff_approval_id = approval_id or f"appr-{uuid.uuid4().hex[:16]}"
    try:
        record = ReleaseApprovalRecord(
            approval_id=eff_approval_id,
            suite_id=suite_id,
            case_index=case_index,
            task_id=contract.task_id,
            company_id=row.company_id,
            approval_sha256=expected_sha,
            bundle_sha256=bundle_sha,
            approver=approver.strip(),
            authorization_scope=authorization_scope,
            data_provenance=data_provenance,
            verification_kind=verification_kind,
            verification_evidence_ref=verification_evidence_ref.strip(),
            approved_at_utc=datetime.now(UTC),
        )
    except Exception as exc:
        raise ReleaseBlockedError(f"Invalid release approval metadata: {exc}") from exc

    if scorecard_record is not None:
        approve_task_case_if_eligible(
            conn,
            suite_id=suite_id,
            case_index=case_index,
            contract=contract,
            record=scorecard_record,
        )
    else:
        try:
            set_task_case_approval(
                conn,
                suite_id=suite_id,
                case_index=case_index,
                approval_sha256=expected_sha,
                expected_task_id=contract.task_id,
            )
        except TaskCaseRepositoryError as exc:
            raise ReleaseBlockedError(str(exc)) from exc

    append_task_case_result_list_entry(
        conn,
        suite_id=suite_id,
        case_index=case_index,
        list_key="release_approvals",
        entry=record.model_dump(mode="json"),
        unique_id_field="approval_id",
    )
    updated = fetch_task_case(conn, suite_id=suite_id, case_index=case_index)
    if updated is None:
        raise ReleaseBlockedError(f"task_cases({suite_id}, {case_index}) disappeared post-approval")
    return updated, record


def verify_task_case_release_approval(row: TaskCaseRow) -> CaseApprovalAuditItem:
    """Verify whether a ``task_cases`` DB row holds an intact, un-invalidated content approval."""
    if row.stage != "verified":
        return CaseApprovalAuditItem(
            suite_id=row.suite_id,
            case_index=row.case_index,
            task_id=(
                str(row.contract_json.get("task_id"))
                if isinstance(row.contract_json, Mapping) and row.contract_json.get("task_id")
                else None
            ),
            stage=row.stage,
            approved=False,
            reason=f"stage_not_verified:{row.stage}",
            expected_sha256=None,
            stored_approval_sha256=row.approval_sha256,
        )
    try:
        contract, _bundle, bundle_sha = _extract_contract_and_bundle(row)
    except ReleaseBlockedError as exc:
        return CaseApprovalAuditItem(
            suite_id=row.suite_id,
            case_index=row.case_index,
            task_id=None,
            stage=row.stage,
            approved=False,
            reason=f"integrity_error:{exc}",
            expected_sha256=None,
            stored_approval_sha256=row.approval_sha256,
        )

    expected_sha = contract.content_sha256()
    if row.approval_sha256 is None:
        return CaseApprovalAuditItem(
            suite_id=row.suite_id,
            case_index=row.case_index,
            task_id=contract.task_id,
            stage=row.stage,
            approved=False,
            reason="approval_sha256_missing_or_invalidated_by_trigger",
            expected_sha256=expected_sha,
            stored_approval_sha256=None,
        )
    if row.approval_sha256 != expected_sha:
        return CaseApprovalAuditItem(
            suite_id=row.suite_id,
            case_index=row.case_index,
            task_id=contract.task_id,
            stage=row.stage,
            approved=False,
            reason="approval_sha256_mismatch",
            expected_sha256=expected_sha,
            stored_approval_sha256=row.approval_sha256,
        )

    try:
        latest = _extract_latest_approval_record(row)
    except Exception as exc:
        return CaseApprovalAuditItem(
            suite_id=row.suite_id,
            case_index=row.case_index,
            task_id=contract.task_id,
            stage=row.stage,
            approved=False,
            reason=f"corrupt_release_approval_record:{exc}",
            expected_sha256=expected_sha,
            stored_approval_sha256=row.approval_sha256,
        )
    if latest is not None and (
        latest.approval_sha256 != expected_sha or latest.bundle_sha256 != bundle_sha
    ):
        return CaseApprovalAuditItem(
            suite_id=row.suite_id,
            case_index=row.case_index,
            task_id=contract.task_id,
            stage=row.stage,
            approved=False,
            reason="approval_record_bundle_or_contract_drift",
            expected_sha256=expected_sha,
            stored_approval_sha256=row.approval_sha256,
        )

    return CaseApprovalAuditItem(
        suite_id=row.suite_id,
        case_index=row.case_index,
        task_id=contract.task_id,
        stage=row.stage,
        approved=True,
        reason="approved",
        expected_sha256=expected_sha,
        stored_approval_sha256=row.approval_sha256,
    )


def verify_suite_release_approvals(
    conn: psycopg.Connection[Any],
    suite_id: UUID,
) -> SuiteApprovalAuditResult:
    """Audit approval freshness across all ``task_cases`` rows of ``suite_id``."""
    rows = list_suite_cases(conn, suite_id)
    items = tuple(verify_task_case_release_approval(r) for r in rows)
    approved = sum(1 for it in items if it.approved)
    return SuiteApprovalAuditResult(
        suite_id=suite_id,
        total_rows=len(items),
        approved_count=approved,
        invalidated_or_missing_count=len(items) - approved,
        items=items,
    )


def _validate_eval_zip_entries(zip_path: Path) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    members: set[str] = set()
    seen_lower: set[str] = set()
    if zip_path.is_symlink() or not zip_path.is_file():
        return set(), [f"Evaluation ZIP missing or symlink: {zip_path}"]
    try:
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if stat.S_ISLNK(info.external_attr >> 16):
                    errors.append(f"Symlink entry rejected in evaluation ZIP: {info.filename!r}")
                    continue
                try:
                    norm = validate_safe_relative_path(info.filename, forbid_scripts=True)
                except ArchiveSecurityError as exc:
                    errors.append(str(exc))
                    continue
                if norm.lower() in seen_lower:
                    errors.append(f"Duplicate CI ZIP member: {norm!r}")
                seen_lower.add(norm.lower())
                members.add(norm)
    except Exception as exc:
        errors.append(f"Unreadable evaluation ZIP: {exc}")
    return members, errors


def verify_evaluation_task_package(
    package_path: str | Path,
    *,
    output_format: DownstreamOutputFormat = "directory",
    expected_manifest_sha256: str | None = None,
) -> DownstreamValidatorVerdict:
    """Offline fail-closed integrity, approval-fingerprint & split verifier for eval packages."""
    pkg = Path(package_path)
    errors: list[str] = []
    raw_manifest: bytes | None = None
    cases_bytes: bytes | None = None
    approvals_bytes: bytes | None = None

    if output_format == "directory":
        if pkg.is_symlink() or not pkg.is_dir():
            return DownstreamValidatorVerdict(
                is_valid=False,
                errors=(f"Evaluation package directory missing or symlink: {pkg}",),
                message="Invalid evaluation package directory",
                validator_name="builtin_eval_package",
            )
        root = pkg.resolve()
        found: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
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
                if not rfp.is_relative_to(root):
                    errors.append(f"Path escape rejected: {fp}")
                    continue
                rel = rfp.relative_to(root).as_posix()
                try:
                    norm = validate_safe_relative_path(rel, forbid_scripts=True)
                except ArchiveSecurityError as exc:
                    errors.append(str(exc))
                    continue
                found.add(norm)
        extra = sorted(found - _ALLOWED_EVAL_FILES)
        missing = sorted(_ALLOWED_EVAL_FILES - found)
        if extra:
            errors.append(f"Undeclared files in evaluation package: {extra}")
        if missing:
            errors.append(f"Missing files in evaluation package: {missing}")
        if not errors:
            raw_manifest = (root / "eval_manifest.json").read_bytes()
            cases_bytes = (root / "tasks/cases.jsonl").read_bytes()
            approvals_bytes = (root / "approvals/approval_records.jsonl").read_bytes()
    else:
        members, zip_errs = _validate_eval_zip_entries(pkg)
        errors.extend(zip_errs)
        extra = sorted(members - _ALLOWED_EVAL_FILES)
        missing = sorted(_ALLOWED_EVAL_FILES - members)
        if extra:
            errors.append(f"Undeclared entries in evaluation ZIP: {extra}")
        if missing:
            errors.append(f"Missing entries in evaluation ZIP: {missing}")
        if not errors:
            with zipfile.ZipFile(pkg, mode="r") as zf:
                raw_manifest = zf.read("eval_manifest.json")
                cases_bytes = zf.read("tasks/cases.jsonl")
                approvals_bytes = zf.read("approvals/approval_records.jsonl")

    if errors or raw_manifest is None or cases_bytes is None or approvals_bytes is None:
        return DownstreamValidatorVerdict(
            is_valid=False,
            errors=tuple(errors),
            message="; ".join(errors),
            validator_name="builtin_eval_package",
        )

    try:
        manifest_obj = json.loads(raw_manifest.decode("utf-8"), parse_constant=_reject_non_finite)
        manifest = EvalPackageManifest.model_validate(manifest_obj)
        manifest.verify_manifest_sha256(expected_sha256=expected_manifest_sha256)
    except Exception as exc:
        return DownstreamValidatorVerdict(
            is_valid=False,
            errors=(f"Manifest validation failed: {exc}",),
            message=str(exc),
            validator_name="builtin_eval_package",
        )

    actual_cases_sha = hashlib.sha256(cases_bytes).hexdigest()
    if (
        actual_cases_sha != manifest.cases_jsonl_sha256
        or len(cases_bytes) != manifest.cases_jsonl_bytes
    ):
        errors.append("tasks/cases.jsonl SHA-256 or byte size mismatch")
    actual_appr_sha = hashlib.sha256(approvals_bytes).hexdigest()
    if (
        actual_appr_sha != manifest.approvals_jsonl_sha256
        or len(approvals_bytes) != manifest.approvals_jsonl_bytes
    ):
        errors.append("approvals/approval_records.jsonl SHA-256 or byte size mismatch")

    case_lines = [ln for ln in cases_bytes.decode("utf-8").splitlines() if ln.strip()]
    if len(case_lines) != manifest.case_count:
        errors.append(
            f"cases.jsonl line count {len(case_lines)} != manifest.case_count {manifest.case_count}"
        )
    else:
        for line, cfp in zip(case_lines, manifest.case_fingerprints, strict=True):
            try:
                item = json.loads(line, parse_constant=_reject_non_finite)
                contract = TaskContract.from_dict(item["contract"])
                csha = contract.content_sha256()
                if csha != cfp.contract_content_sha256:
                    errors.append(f"Contract fingerprint tampered for task {cfp.task_id!r}")
                if contract.anchor.split_tag != manifest.split_tag:
                    errors.append(
                        f"Split contamination in task {cfp.task_id!r}: "
                        f"{contract.anchor.split_tag!r} != {manifest.split_tag!r}"
                    )
                if (
                    contract.evidence_bundle is not None
                    and not contract.evidence_bundle.verify_integrity()
                ):
                    errors.append(f"Embedded EvidenceBundle tampered for task {cfp.task_id!r}")
                raw_b = item.get("evidence_bundle")
                bsha: str | None = None
                if raw_b is not None:
                    b = EvidenceBundle.from_dict(raw_b)
                    if not b.verify_integrity():
                        errors.append(f"EvidenceBundle tampered for task {cfp.task_id!r}")
                    bsha = b.bundle_sha256
                elif contract.evidence_bundle is not None:
                    bsha = contract.evidence_bundle.bundle_sha256
                if bsha != cfp.bundle_sha256:
                    errors.append(f"EvidenceBundle digest drift for task {cfp.task_id!r}")
                if manifest.approval_binding_required and (
                    cfp.approval_sha256 != csha or item.get("approval_sha256") != csha
                ):
                    errors.append(f"Approval fingerprint mismatch for task {cfp.task_id!r}")
            except Exception as exc:
                errors.append(f"Failed to verify case {cfp.task_id!r}: {exc}")

    return DownstreamValidatorVerdict(
        is_valid=not errors,
        errors=tuple(errors),
        message="OK" if not errors else "; ".join(errors),
        validator_name="builtin_eval_package",
    )


def export_evaluation_task_package(
    conn: psycopg.Connection[Any],
    *,
    suite_id: UUID,
    output_path: str | Path,
    output_format: DownstreamOutputFormat = "directory",
    case_indices: Sequence[int] | None = None,
    expected_split_tag: SplitTag | None = None,
    require_approved: bool = True,
    eval_runner_identity_map: Mapping[str, str] | None = None,
    validator: DownstreamPackageValidator | None = None,
    skip_validation: bool = False,
    raise_on_blocked: bool = True,
) -> EvalPackageExportResult:
    """Export an isolated, split-partitioned, approval-bound evaluation task package."""
    t0 = time.monotonic()
    if output_format not in ("directory", "zip"):
        raise ValueError(f"Unsupported output_format={output_format!r}")
    out_path = Path(output_path)
    if out_path.exists() and out_path.is_symlink():
        raise ArchiveSecurityError(f"Eval package output_path must not be a symlink: {out_path}")

    all_rows = list_suite_cases(conn, suite_id)
    if case_indices is not None:
        wanted = set(case_indices)
        selected = [r for r in all_rows if r.case_index in wanted]
        missing_idx = sorted(wanted - {r.case_index for r in selected})
        if missing_idx:
            raise ValueError(f"Requested case_indices not found in suite {suite_id}: {missing_idx}")
    else:
        selected = [r for r in all_rows if r.stage == "verified"]

    if not selected:
        raise ReleaseBlockedError(f"No verified task_cases rows available to export for {suite_id}")

    parsed_rows: list[tuple[TaskCaseRow, TaskContract, EvidenceBundle | None, str | None]] = []
    for row in selected:
        if row.stage != "verified":
            raise ReleaseBlockedError(
                f"Cannot export task_cases({suite_id}, {row.case_index}): stage={row.stage!r}"
            )
        audit = verify_task_case_release_approval(row)
        if require_approved and not audit.approved:
            raise ReleaseBlockedError(
                f"Cannot export unapproved/invalidated task_cases({suite_id}, {row.case_index}): "
                f"{audit.reason}"
            )
        contract, bundle, bsha = _extract_contract_and_bundle(row)
        parsed_rows.append((row, contract, bundle, bsha))

    # Strict split_tag anti-contamination wall (both contract anchor AND companies table!)
    company_ids = sorted({r.company_id for r, _, _, _ in parsed_rows})
    headers = fetch_company_export_headers(conn, company_ids)
    splits_seen: set[SplitTag] = set()
    for row, contract, _b, _bsha in parsed_rows:
        hdr = headers.get(row.company_id)
        if hdr is None:
            raise ReleaseBlockedError(
                f"Company {row.company_id} referenced by task {contract.task_id!r} not found"
            )
        if hdr.split_tag != contract.anchor.split_tag:
            raise ExportSplitMismatchError(
                f"Task {contract.task_id!r} anchor split_tag={contract.anchor.split_tag!r} "
                f"disagrees with company {row.company_id} DB split_tag={hdr.split_tag!r}"
            )
        splits_seen.add(contract.anchor.split_tag)

    if len(splits_seen) > 1:
        raise ExportSplitMismatchError(
            f"Refusing to mix multiple split_tag values in one evaluation package: "
            f"{sorted(splits_seen)}"
        )
    pkg_split = next(iter(splits_seen))
    if expected_split_tag is not None and pkg_split != expected_split_tag:
        raise ExportSplitMismatchError(
            f"Evaluation package split_tag={pkg_split!r} != "
            f"expected_split_tag={expected_split_tag!r}"
        )

    runner_map = eval_runner_identity_map or {}
    case_lines: list[str] = []
    approval_lines: list[str] = []
    fingerprints: list[EvalPackageCaseFingerprint] = []

    for row, contract, bundle, bsha in parsed_rows:
        csha = contract.content_sha256()
        # Identity isolation: runner_identity lives strictly in outer eval wrapper, NEVER mutating
        # business author addresses inside contract_json or bundle_json.
        wrapper: dict[str, Any] = {
            "suite_id": str(suite_id),
            "case_index": row.case_index,
            "task_id": contract.task_id,
            "company_id": str(row.company_id),
            "split_tag": pkg_split,
            "runner_identity": runner_map.get(
                contract.anchor.principal_id, contract.anchor.principal_id
            ),
            "contract_content_sha256": csha,
            "bundle_sha256": bsha,
            "approval_sha256": row.approval_sha256,
            "contract": contract.to_dict(),
            "evidence_bundle": bundle.to_dict() if bundle is not None else None,
        }
        case_lines.append(json.dumps(wrapper, sort_keys=True, ensure_ascii=False))
        fingerprints.append(
            EvalPackageCaseFingerprint(
                case_index=row.case_index,
                task_id=contract.task_id,
                company_id=row.company_id,
                split_tag=pkg_split,
                contract_content_sha256=csha,
                bundle_sha256=bsha,
                approval_sha256=row.approval_sha256,
            )
        )
        latest_appr = _extract_latest_approval_record(row)
        if latest_appr is not None:
            approval_lines.append(
                json.dumps(latest_appr.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
            )

    cases_bytes = ("\n".join(case_lines) + "\n").encode("utf-8")
    approvals_bytes = ("\n".join(approval_lines) + "\n").encode("utf-8") if approval_lines else b""
    manifest = EvalPackageManifest(
        suite_id=suite_id,
        split_tag=pkg_split,
        company_ids=tuple(company_ids),
        case_count=len(fingerprints),
        cases_jsonl_sha256=hashlib.sha256(cases_bytes).hexdigest(),
        cases_jsonl_bytes=len(cases_bytes),
        approvals_jsonl_sha256=hashlib.sha256(approvals_bytes).hexdigest(),
        approvals_jsonl_bytes=len(approvals_bytes),
        approval_binding_required=require_approved,
        exported_at_utc=datetime.now(UTC),
        case_fingerprints=tuple(fingerprints),
    ).with_computed_sha256()
    manifest_bytes = json.dumps(
        manifest.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False
    ).encode("utf-8")

    if output_format == "directory":
        root = out_path.resolve()
        (root / "tasks").mkdir(parents=True, exist_ok=True)
        (root / "approvals").mkdir(parents=True, exist_ok=True)
        (root / "tasks/cases.jsonl").write_bytes(cases_bytes)
        (root / "approvals/approval_records.jsonl").write_bytes(approvals_bytes)
        (root / "eval_manifest.json").write_bytes(manifest_bytes)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".pgc-eval-", suffix=".zip", dir=str(out_path.parent)
        )
        os.close(fd)
        tmp_zip = Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for arc, data in (
                    ("tasks/cases.jsonl", cases_bytes),
                    ("approvals/approval_records.jsonl", approvals_bytes),
                    ("eval_manifest.json", manifest_bytes),
                ):
                    with zf.open(arc, mode="w") as fh:
                        for off in range(0, len(data), _STREAM_CHUNK_BYTES):
                            fh.write(data[off : off + _STREAM_CHUNK_BYTES])
            os.replace(tmp_zip, out_path)
        except BaseException:
            tmp_zip.unlink(missing_ok=True)
            raise

    # Whole-package final validation gate (blocks is_valid=False with errors=[])
    if skip_validation:
        verdict = DownstreamValidatorVerdict(
            is_valid=False,
            errors=(),
            message="Validation explicitly skipped (never marked Ready)",
            validator_name="skipped",
            skipped=True,
        )
    else:
        verdicts: list[DownstreamValidatorVerdict] = [
            verify_evaluation_task_package(
                out_path.resolve(),
                output_format=output_format,
                expected_manifest_sha256=manifest.manifest_sha256,
            )
        ]
        if validator is not None:
            try:
                verdicts.append(
                    normalize_validator_verdict(
                        validator(out_path.resolve()), default_validator_name="external"
                    )
                )
            except Exception as exc:
                verdicts.append(
                    DownstreamValidatorVerdict(
                        is_valid=False,
                        errors=(f"external_validator_exception: {type(exc).__name__}: {exc}",),
                        message=str(exc),
                        validator_name="external",
                    )
                )
        verdict = combine_validator_verdicts(tuple(verdicts))

    result = EvalPackageExportResult(
        suite_id=suite_id,
        split_tag=pkg_split,
        output_path=out_path.resolve(),
        output_format=output_format,
        manifest=manifest,
        readiness_status=verdict.readiness_status,
        verdict=verdict,
        elapsed_seconds=round(time.monotonic() - t0, 4),
    )
    if result.readiness_status == "Blocked" and raise_on_blocked:
        raise ExportValidationBlockedError(
            f"Evaluation task package validation blocked for suite {suite_id}: "
            f"{verdict.message or verdict.errors}",
            verdict=verdict,
            result=result,
        )
    return result


__all__ = [
    "approve_task_case_release",
    "compute_file_sha256_and_size",
    "export_evaluation_task_package",
    "verify_evaluation_task_package",
    "verify_suite_release_approvals",
    "verify_task_case_release_approval",
]
