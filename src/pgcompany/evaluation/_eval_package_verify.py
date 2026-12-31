"""Offline fail-closed integrity & 5-binding approval verifier for evaluation packages (TC-26).

Split from ``evaluation/release_approval.py`` to keep all modules cleanly under ``R8`` headroom.
Strictly obeys ``R3-EVAL-READONLY`` (zero ``kernel/`` or write ``store/`` imports).
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import zipfile
from pathlib import Path
from typing import Any

from pgcompany.contracts.archive import (
    ArchiveIntegrityError,
    ArchiveSecurityError,
    validate_safe_relative_path,
)
from pgcompany.contracts.evidence import EvidenceBundle
from pgcompany.contracts.export import (
    DownstreamOutputFormat,
    DownstreamValidatorVerdict,
    EvalPackageManifest,
    ReleaseApprovalRecord,
)
from pgcompany.contracts.verification import TaskContract

_ALLOWED_EVAL_FILES: frozenset[str] = frozenset(
    {
        "eval_manifest.json",
        "tasks/cases.jsonl",
        "approvals/approval_records.jsonl",
    }
)


def _reject_non_finite(token: str) -> Any:
    raise ArchiveIntegrityError(f"Non-finite JSON constant in evaluation package: {token!r}")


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


def _parse_and_validate_approval_records(
    approvals_bytes: bytes,
    *,
    manifest: EvalPackageManifest,
    errors: list[str],
) -> dict[tuple[int, str], ReleaseApprovalRecord]:
    """Parse every line of ``approval_records.jsonl`` through ``ReleaseApprovalRecord``."""
    by_key: dict[tuple[int, str], ReleaseApprovalRecord] = {}
    try:
        decoded = approvals_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        errors.append(f"approvals/approval_records.jsonl is not valid UTF-8: {exc}")
        return by_key

    for idx, raw_line in enumerate(decoded.splitlines()):
        if not raw_line.strip():
            continue
        try:
            obj = json.loads(raw_line, parse_constant=_reject_non_finite)
            rec = ReleaseApprovalRecord.model_validate(obj)
        except Exception as exc:
            errors.append(f"Invalid ReleaseApprovalRecord at line {idx + 1}: {exc}")
            continue
        if rec.suite_id != manifest.suite_id:
            errors.append(
                f"Approval record line {idx + 1} suite_id={rec.suite_id} != "
                f"manifest.suite_id={manifest.suite_id}"
            )
            continue
        key = (rec.case_index, rec.task_id)
        if key in by_key:
            errors.append(
                f"Duplicate approval record for case_index={rec.case_index}, "
                f"task_id={rec.task_id!r}"
            )
            continue
        by_key[key] = rec
    return by_key


def verify_evaluation_task_package(
    package_path: str | Path,
    *,
    output_format: DownstreamOutputFormat = "directory",
    expected_manifest_sha256: str | None = None,
) -> DownstreamValidatorVerdict:
    """Offline fail-closed integrity, 5-binding approval & split verifier for eval packages."""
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

    approvals_by_key = _parse_and_validate_approval_records(
        approvals_bytes, manifest=manifest, errors=errors
    )

    case_lines = [ln for ln in cases_bytes.decode("utf-8").splitlines() if ln.strip()]
    if len(case_lines) != manifest.case_count:
        errors.append(
            f"cases.jsonl line count {len(case_lines)} != manifest.case_count {manifest.case_count}"
        )
    else:
        seen_case_keys: set[tuple[int, str]] = set()
        for line, cfp in zip(case_lines, manifest.case_fingerprints, strict=True):
            key = (cfp.case_index, cfp.task_id)
            seen_case_keys.add(key)
            try:
                item = json.loads(line, parse_constant=_reject_non_finite)
                contract = TaskContract.from_dict(item["contract"])
                csha = contract.content_sha256()
                if contract.task_id != cfp.task_id:
                    errors.append(
                        f"Task ID drift for case {cfp.case_index}: "
                        f"{contract.task_id!r} != {cfp.task_id!r}"
                    )
                if contract.anchor.company_id != cfp.company_id:
                    errors.append(f"Company ID drift for task {cfp.task_id!r}")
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
                if manifest.approval_binding_required:
                    if cfp.approval_sha256 != csha or item.get("approval_sha256") != csha:
                        errors.append(f"Approval fingerprint mismatch for task {cfp.task_id!r}")
                    rec = approvals_by_key.get(key)
                    if rec is None:
                        errors.append(
                            f"Missing ReleaseApprovalRecord in approvals/approval_records.jsonl "
                            f"for task {cfp.task_id!r} (case_index={cfp.case_index})"
                        )
                    else:
                        if rec.company_id != cfp.company_id:
                            errors.append(
                                f"Approval record company_id mismatch for task {cfp.task_id!r}"
                            )
                        if rec.approval_sha256 != csha:
                            errors.append(
                                f"Approval record approval_sha256 mismatch for task {cfp.task_id!r}"
                            )
                        if rec.bundle_sha256 != bsha:
                            errors.append(
                                f"Approval record bundle_sha256 mismatch for task {cfp.task_id!r}"
                            )
                        if rec.data_provenance != contract.anchor.data_provenance:
                            errors.append(
                                f"Approval record data_provenance mismatch for task {cfp.task_id!r}"
                            )
                elif key in approvals_by_key:
                    rec = approvals_by_key[key]
                    if (
                        rec.company_id != cfp.company_id
                        or rec.approval_sha256 != csha
                        or rec.bundle_sha256 != bsha
                        or rec.data_provenance != contract.anchor.data_provenance
                    ):
                        errors.append(
                            f"Inconsistent ReleaseApprovalRecord for task {cfp.task_id!r}"
                        )
            except Exception as exc:
                errors.append(f"Failed to verify case {cfp.task_id!r}: {exc}")

        orphan_approvals = sorted(set(approvals_by_key) - seen_case_keys)
        if orphan_approvals:
            errors.append(f"Orphan approval records without matching cases: {orphan_approvals}")

    return DownstreamValidatorVerdict(
        is_valid=not errors,
        errors=tuple(errors),
        message="OK" if not errors else "; ".join(errors),
        validator_name="builtin_eval_package",
    )


__all__ = ["verify_evaluation_task_package"]
