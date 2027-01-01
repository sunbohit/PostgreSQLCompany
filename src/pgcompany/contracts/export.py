"""Pure contracts for ``TC-26`` safe exporters, two-pass planning, and release approval.

Strictly obeys ``R1-CONTRACTS-PURE`` (zero imports outside ``pgcompany.contracts.*``, stdlib,
and ``pydantic``; zero ``psycopg``, zero filesystem/network I/O).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pgcompany.contracts.archive import (
    ArchiveIntegrityError,
    ArchiveSecurityError,
    EnterpriseArchiveManifest,
    validate_safe_relative_path,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.sanitization import ControlTokenSanitizationReport
from pgcompany.contracts.verification import DataProvenance, SplitTag

ExportReadinessStatus = Literal["Ready", "Blocked", "Unvalidated"]
DownstreamOutputFormat = Literal["directory", "zip"]
ApprovalScope = Literal["internal_regression", "production_eval"]
VerificationKind = Literal["live_model_verified", "deterministic_sql_verified", "mock_only"]

EVAL_PACKAGE_FORMAT_VERSION: int = 1
DOWNSTREAM_PACKAGE_FORMAT_VERSION: int = 1
DEFAULT_APPROVAL_INVALIDATION_TRIGGERS: tuple[str, ...] = (
    "bundle_json",
    "contract_json",
    "company_id",
    "input_sha256",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ExportSplitMismatchError(ArchiveSecurityError):
    """Fail-closed error blocking ``train`` / ``val`` / ``eval_holdout`` split contamination."""


class ExportValidationBlockedError(ArchiveIntegrityError):
    """Fail-closed error raised when whole-package final validation is not ``is_valid=True``."""

    def __init__(
        self,
        message: str,
        *,
        verdict: DownstreamValidatorVerdict,
        result: Any = None,
    ) -> None:
        self.verdict = verdict
        self.result = result
        super().__init__(message)


@dataclass(frozen=True)
class DownstreamValidatorVerdict:
    """Normalized whole-package validator outcome (never treats ``is_valid=False, errors=[]``
    or skipped validation as ``Ready``).
    """

    is_valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    message: str = ""
    validator_name: str = "builtin"
    skipped: bool = False

    def __post_init__(self) -> None:
        if type(self.is_valid) is not bool:
            raise ValueError(
                f"DownstreamValidatorVerdict.is_valid must be a strict bool, got {self.is_valid!r}"
            )
        if type(self.skipped) is not bool:
            raise ValueError("DownstreamValidatorVerdict.skipped must be a strict bool")

    @property
    def ready(self) -> bool:
        """True ONLY when ``is_valid is True``, not skipped, and ``len(errors) == 0``."""
        return self.is_valid is True and (not self.skipped) and len(self.errors) == 0

    @property
    def readiness_status(self) -> ExportReadinessStatus:
        if self.skipped:
            return "Unvalidated"
        return "Ready" if self.ready else "Blocked"

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "ready": self.ready,
            "readiness_status": self.readiness_status,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "message": self.message,
            "validator_name": self.validator_name,
            "skipped": self.skipped,
        }


@runtime_checkable
class DownstreamPackageValidator(Protocol):
    """Pluggable final package validator returning a verdict or raw ``{is_valid, errors, ...}``."""

    def __call__(self, package_path: Path, /) -> DownstreamValidatorVerdict | Mapping[str, Any]: ...


def normalize_validator_verdict(
    raw: DownstreamValidatorVerdict | Mapping[str, Any],
    *,
    default_validator_name: str = "external",
) -> DownstreamValidatorVerdict:
    """Normalize a typed or raw JSON validator response strictly fail-closed.

    Explicitly blocks ``{"is_valid": False, "errors": [], "message": "bad archive"}`` as well as
    missing/non-boolean ``is_valid`` fields.
    """
    if isinstance(raw, DownstreamValidatorVerdict):
        return raw
    if not isinstance(raw, Mapping):
        return DownstreamValidatorVerdict(
            is_valid=False,
            errors=(f"Validator returned unsupported payload type {type(raw).__name__}",),
            message="Invalid validator payload",
            validator_name=default_validator_name,
        )
    raw_valid = raw.get("is_valid")
    is_valid = raw_valid is True
    raw_errors = raw.get("errors", ())
    errors: list[str] = []
    if isinstance(raw_errors, (list, tuple)):
        errors.extend(str(e) for e in raw_errors)
    elif raw_errors:
        errors.append(str(raw_errors))

    raw_warnings = raw.get("warnings", ())
    warnings: list[str] = []
    if isinstance(raw_warnings, (list, tuple)):
        warnings.extend(str(w) for w in raw_warnings)
    elif raw_warnings:
        warnings.append(str(raw_warnings))

    msg = str(raw.get("message", "") or "")
    vname = str(raw.get("validator_name", default_validator_name) or default_validator_name)

    if raw_valid is not True and not errors:
        detail = msg or f"validator returned is_valid={raw_valid!r} with empty errors list"
        errors.append(f"whole_package_invalid: {detail}")

    return DownstreamValidatorVerdict(
        is_valid=is_valid and (not errors),
        errors=tuple(errors),
        warnings=tuple(warnings),
        message=msg,
        validator_name=vname,
        skipped=False,
    )


def combine_validator_verdicts(
    verdicts: tuple[DownstreamValidatorVerdict, ...],
) -> DownstreamValidatorVerdict:
    """Combine built-in and optional external verdicts with strict logical AND on ``is_valid``."""
    if not verdicts:
        return DownstreamValidatorVerdict(
            is_valid=False,
            errors=("no_validator_executed",),
            message="Validation skipped",
            skipped=True,
        )
    if any(v.skipped for v in verdicts):
        return DownstreamValidatorVerdict(
            is_valid=False,
            errors=tuple(e for v in verdicts for e in v.errors),
            warnings=tuple(w for v in verdicts for w in v.warnings),
            message="; ".join(v.message for v in verdicts if v.message) or "Validation skipped",
            validator_name="+".join(v.validator_name for v in verdicts),
            skipped=True,
        )
    all_errors: list[str] = []
    all_warnings: list[str] = []
    messages: list[str] = []
    all_valid = True
    for v in verdicts:
        all_errors.extend(v.errors)
        all_warnings.extend(v.warnings)
        if v.message:
            messages.append(v.message)
        if not v.is_valid:
            all_valid = False
            if not v.errors:
                reason = v.message or f"{v.validator_name} reported is_valid=False"
                all_errors.append(f"whole_package_invalid: {reason}")
    return DownstreamValidatorVerdict(
        is_valid=all_valid and (not all_errors),
        errors=tuple(all_errors),
        warnings=tuple(all_warnings),
        message="; ".join(messages),
        validator_name="+".join(v.validator_name for v in verdicts),
        skipped=False,
    )


@dataclass(frozen=True)
class PlannedContainerAlias:
    """Deterministic Pass-1 container/group alias assignment (conflict-free case-insensitively)."""

    group_id: str
    group_kind: str
    original_name: str
    planned_name: str
    renamed: bool
    rename_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "group_kind": self.group_kind,
            "original_name": self.original_name,
            "planned_name": self.planned_name,
            "renamed": self.renamed,
            "rename_reason": self.rename_reason,
        }


_FORBIDDEN_DOWNSTREAM_METADATA_KEYS: frozenset[str] = frozenset({"origin_kind"})


def strip_forbidden_keys_recursive(
    obj: Any,
    *,
    forbidden_keys: frozenset[str] = _FORBIDDEN_DOWNSTREAM_METADATA_KEYS,
) -> Any:
    """Recursively remove forbidden internal keys (e.g. ``origin_kind``) from JSON-like values."""
    if isinstance(obj, Mapping):
        return {
            str(k): strip_forbidden_keys_recursive(v, forbidden_keys=forbidden_keys)
            for k, v in obj.items()
            if str(k) not in forbidden_keys
        }
    if isinstance(obj, list):
        return [strip_forbidden_keys_recursive(v, forbidden_keys=forbidden_keys) for v in obj]
    if isinstance(obj, tuple):
        return [strip_forbidden_keys_recursive(v, forbidden_keys=forbidden_keys) for v in obj]
    return obj


def contains_forbidden_key_recursive(
    obj: Any,
    *,
    forbidden_keys: frozenset[str] = _FORBIDDEN_DOWNSTREAM_METADATA_KEYS,
) -> bool:
    """Recursively detect whether any nested mapping contains a forbidden internal key."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in forbidden_keys:
                return True
            if contains_forbidden_key_recursive(v, forbidden_keys=forbidden_keys):
                return True
        return False
    if isinstance(obj, (list, tuple)):
        return any(contains_forbidden_key_recursive(v, forbidden_keys=forbidden_keys) for v in obj)
    return False


@dataclass(frozen=True)
class PlannedDownstreamFile:
    """Deterministic Pass-1 file target mapping computed before copying byte 1."""

    entity_id: str
    version: int
    entity_type: str
    title: str
    original_rel_path: str
    planned_rel_path: str
    path_renamed: bool
    rename_reason: str | None
    parent_entity_id: str | None
    planned_container_name: str | None
    binary_sha256: str | None
    content_sha256: str
    byte_size: int
    mime_type: str
    actor_id: str
    occurred_at: datetime
    available_at: datetime
    acl_tokens: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_safe_relative_path(self.planned_rel_path, forbid_scripts=True)

    def to_metadata_dict(self, *, written_sha256: str, written_bytes: int) -> dict[str, Any]:
        """Serialize downstream record metadata strictly excluding nested ``origin_kind``."""
        clean_meta = strip_forbidden_keys_recursive(self.metadata)
        return {
            "entity_id": self.entity_id,
            "version": self.version,
            "entity_type": self.entity_type,
            "title": self.title,
            "original_rel_path": self.original_rel_path,
            "planned_rel_path": self.planned_rel_path,
            "archive_member_path": f"files/{self.planned_rel_path}",
            "path_renamed": self.path_renamed,
            "rename_reason": self.rename_reason,
            "parent_entity_id": self.parent_entity_id,
            "planned_container_name": self.planned_container_name,
            "binary_sha256": self.binary_sha256,
            "content_sha256": self.content_sha256,
            "written_sha256": written_sha256,
            "written_bytes": written_bytes,
            "mime_type": self.mime_type,
            "actor_id": self.actor_id,
            "occurred_at": self.occurred_at.astimezone(UTC).isoformat(),
            "available_at": self.available_at.astimezone(UTC).isoformat(),
            "acl_tokens": list(self.acl_tokens),
            "metadata": clean_meta,
        }


@dataclass(frozen=True)
class ExportOmittedItem:
    """List 1: Business records/fields intentionally not carried by the downstream format."""

    item_kind: str
    item_id: str
    reason: str
    count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_kind": self.item_kind,
            "item_id": self.item_id,
            "reason": self.reason,
            "count": self.count,
        }


@dataclass(frozen=True)
class ExportAddedItem:
    """List 2: Adapter manifest files or disambiguation changes introduced by the export format."""

    item_kind: str
    path: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_kind": self.item_kind,
            "path": self.path,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExportExcludedNonBusinessItem:
    """List 3: Control-plane, evaluation-secret, runtime, and raw-log artifacts stripped out."""

    artifact_name: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_name": self.artifact_name,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExportLossReport:
    """Honest three-list accounting report attached to every downstream adapter export."""

    omitted_items: tuple[ExportOmittedItem, ...]
    added_items: tuple[ExportAddedItem, ...]
    excluded_non_business_items: tuple[ExportExcludedNonBusinessItem, ...]
    renamed_files: tuple[dict[str, str], ...] = ()
    renamed_containers: tuple[dict[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "omitted_items": [x.to_dict() for x in self.omitted_items],
            "added_items": [x.to_dict() for x in self.added_items],
            "excluded_non_business_items": [x.to_dict() for x in self.excluded_non_business_items],
            "renamed_files": [dict(x) for x in self.renamed_files],
            "renamed_containers": [dict(x) for x in self.renamed_containers],
        }


@dataclass(frozen=True)
class NativeArchiveExportResult:
    """Result of exporting one company as a ``Plan 13`` native Enterprise Archive."""

    company_id: UUID
    company_slug: str
    split_tag: SplitTag
    output_dir: Path
    zip_path: Path | None
    manifest: EnterpriseArchiveManifest
    readiness_status: ExportReadinessStatus
    verdict: DownstreamValidatorVerdict
    excluded_tables: tuple[str, ...]
    elapsed_seconds: float


@dataclass(frozen=True)
class ArchiveBatchCompanySpec:
    """Single company entry passed to ``export_enterprise_archive_batch()``."""

    company_id: UUID
    company_slug: str
    pack_manifest_sha256: str | None = None
    generation_mode: str = "simulation"
    models_used: tuple[str, ...] = ()


@dataclass(frozen=True)
class MultiCompanyArchiveExportResult:
    """Result of exporting a split-isolated multi-company ``Plan 13`` Enterprise Archive batch."""

    split_tag: SplitTag
    output_root: Path
    batch_manifest_path: Path
    company_results: tuple[NativeArchiveExportResult, ...]
    readiness_status: ExportReadinessStatus
    elapsed_seconds: float


@dataclass(frozen=True)
class DownstreamExportResult:
    """Result of exporting one company via the two-pass conflict-free downstream adapter."""

    company_id: UUID
    split_tag: SplitTag
    output_path: Path
    output_format: DownstreamOutputFormat
    snapshot_seq: int
    as_of: datetime
    planned_containers: tuple[PlannedContainerAlias, ...]
    planned_files: tuple[PlannedDownstreamFile, ...]
    written_file_hashes: Mapping[str, str]
    loss_report: ExportLossReport
    readiness_status: ExportReadinessStatus
    verdict: DownstreamValidatorVerdict
    manifest_sha256: str
    elapsed_seconds: float


class _StrictExportModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ReleaseApprovalRecord(_StrictExportModel):
    """Immutable 5-binding content-addressed release approval record for a ``task_cases`` row."""

    approval_id: str = Field(min_length=1)
    suite_id: UUID
    case_index: int = Field(ge=0)
    task_id: str = Field(min_length=1)
    company_id: UUID
    approval_sha256: str
    bundle_sha256: str | None = None
    approver: str = Field(min_length=1)
    authorization_scope: ApprovalScope
    data_provenance: DataProvenance
    verification_kind: VerificationKind
    verification_evidence_ref: str = Field(min_length=1)
    approved_at_utc: datetime
    invalidation_triggers: tuple[str, ...] = DEFAULT_APPROVAL_INVALIDATION_TRIGGERS

    @field_validator("approval_sha256")
    @classmethod
    def _check_approval_sha(cls, val: str) -> str:
        cleaned = val.strip().lower()
        if _SHA256_RE.fullmatch(cleaned) is None:
            raise ValueError(f"approval_sha256 must be 64-char hex, got {val!r}")
        return cleaned

    @field_validator("bundle_sha256")
    @classmethod
    def _check_bundle_sha(cls, val: str | None) -> str | None:
        if val is None:
            return None
        cleaned = val.strip().lower()
        if _SHA256_RE.fullmatch(cleaned) is None:
            raise ValueError(f"bundle_sha256 must be 64-char hex, got {val!r}")
        return cleaned

    @field_validator("approved_at_utc")
    @classmethod
    def _check_aware_dt(cls, val: datetime) -> datetime:
        if val.tzinfo is None:
            raise ValueError("approved_at_utc must be timezone-aware")
        return val.astimezone(UTC)

    @model_validator(mode="after")
    def _check_no_mock_for_production(self) -> ReleaseApprovalRecord:
        if self.authorization_scope == "production_eval" and self.verification_kind == "mock_only":
            raise ValueError(
                "mock_only verification cannot authorize authorization_scope='production_eval'"
            )
        return self


class EvalPackageCaseFingerprint(_StrictExportModel):
    """Per-case content & approval fingerprint recorded inside ``eval_manifest.json``."""

    case_index: int = Field(ge=0)
    task_id: str = Field(min_length=1)
    company_id: UUID
    split_tag: SplitTag
    contract_content_sha256: str
    bundle_sha256: str | None = None
    approval_sha256: str | None = None

    @field_validator("contract_content_sha256")
    @classmethod
    def _check_csha(cls, val: str) -> str:
        cleaned = val.strip().lower()
        if _SHA256_RE.fullmatch(cleaned) is None:
            raise ValueError(f"contract_content_sha256 must be 64-char hex: {val!r}")
        return cleaned

    @field_validator("bundle_sha256", "approval_sha256")
    @classmethod
    def _check_opt_sha(cls, val: str | None) -> str | None:
        if val is None:
            return None
        cleaned = val.strip().lower()
        if _SHA256_RE.fullmatch(cleaned) is None:
            raise ValueError(f"Invalid SHA-256 hex digest: {val!r}")
        return cleaned


class EvalPackageManifest(_StrictExportModel):
    """Signed manifest for an isolated ``evaluation/`` task package (strictly split-partitioned)."""

    package_format_version: int = EVAL_PACKAGE_FORMAT_VERSION
    suite_id: UUID
    split_tag: SplitTag
    company_ids: tuple[UUID, ...]
    case_count: int = Field(ge=0)
    cases_jsonl_path: Literal["tasks/cases.jsonl"] = "tasks/cases.jsonl"
    cases_jsonl_sha256: str
    cases_jsonl_bytes: int = Field(ge=0)
    approvals_jsonl_path: Literal["approvals/approval_records.jsonl"] = (
        "approvals/approval_records.jsonl"
    )
    approvals_jsonl_sha256: str
    approvals_jsonl_bytes: int = Field(ge=0)
    approval_binding_required: bool = True
    exported_at_utc: datetime
    case_fingerprints: tuple[EvalPackageCaseFingerprint, ...]
    manifest_sha256: str = ""

    @field_validator("package_format_version")
    @classmethod
    def _check_ver(cls, val: int) -> int:
        if val != EVAL_PACKAGE_FORMAT_VERSION:
            raise ValueError(f"Unsupported package_format_version={val}")
        return val

    @field_validator("cases_jsonl_sha256", "approvals_jsonl_sha256")
    @classmethod
    def _check_sha(cls, val: str) -> str:
        cleaned = val.strip().lower()
        if _SHA256_RE.fullmatch(cleaned) is None:
            raise ValueError(f"Invalid SHA-256 hex digest: {val!r}")
        return cleaned

    @field_validator("exported_at_utc")
    @classmethod
    def _check_dt(cls, val: datetime) -> datetime:
        if val.tzinfo is None:
            raise ValueError("exported_at_utc must be timezone-aware")
        return val.astimezone(UTC)

    @model_validator(mode="after")
    def _check_split_homogeneity(self) -> EvalPackageManifest:
        if len(self.case_fingerprints) != self.case_count:
            raise ValueError(
                f"case_count={self.case_count} != len(case_fingerprints)="
                f"{len(self.case_fingerprints)}"
            )
        for fp in self.case_fingerprints:
            if fp.split_tag != self.split_tag:
                raise ExportSplitMismatchError(
                    f"EvalPackageManifest mixes split_tag={fp.split_tag!r} into "
                    f"package split_tag={self.split_tag!r} (task_id={fp.task_id!r})"
                )
        return self

    def compute_manifest_sha256(self) -> str:
        payload = self.model_dump(mode="json")
        payload.pop("manifest_sha256", None)
        return canonical_sha256(payload)

    def with_computed_sha256(self) -> EvalPackageManifest:
        return self.model_copy(update={"manifest_sha256": self.compute_manifest_sha256()})

    def verify_manifest_sha256(self, expected_sha256: str | None = None) -> None:
        actual = self.compute_manifest_sha256()
        if _SHA256_RE.fullmatch(self.manifest_sha256) is None or self.manifest_sha256 != actual:
            raise ArchiveIntegrityError(
                f"eval_manifest.json manifest_sha256 mismatch: "
                f"declared={self.manifest_sha256!r} != computed={actual}"
            )
        if expected_sha256 is not None and actual != expected_sha256.strip().lower():
            raise ArchiveIntegrityError(
                f"eval_manifest.json digest mismatch: computed={actual} != "
                f"expected={expected_sha256.strip().lower()}"
            )


@dataclass(frozen=True)
class EvalPackageExportResult:
    """Result of exporting an isolated, content-bound evaluation task package."""

    suite_id: UUID
    split_tag: SplitTag
    output_path: Path
    output_format: DownstreamOutputFormat
    manifest: EvalPackageManifest
    readiness_status: ExportReadinessStatus
    verdict: DownstreamValidatorVerdict
    elapsed_seconds: float
    control_token_sanitization: ControlTokenSanitizationReport = field(
        default_factory=ControlTokenSanitizationReport
    )


@dataclass(frozen=True)
class CaseApprovalAuditItem:
    """Approval freshness status for one ``task_cases`` row."""

    suite_id: UUID
    case_index: int
    task_id: str | None
    stage: str
    approved: bool
    reason: str
    expected_sha256: str | None
    stored_approval_sha256: str | None


@dataclass(frozen=True)
class SuiteApprovalAuditResult:
    """Aggregate approval audit for a ``task_cases`` suite."""

    suite_id: UUID
    total_rows: int
    approved_count: int
    invalidated_or_missing_count: int
    items: tuple[CaseApprovalAuditItem, ...]

    @property
    def all_verified_approved(self) -> bool:
        verified = [it for it in self.items if it.stage == "verified"]
        return bool(verified) and all(it.approved for it in verified)


__all__ = [
    "DEFAULT_APPROVAL_INVALIDATION_TRIGGERS",
    "DOWNSTREAM_PACKAGE_FORMAT_VERSION",
    "EVAL_PACKAGE_FORMAT_VERSION",
    "ApprovalScope",
    "ArchiveBatchCompanySpec",
    "CaseApprovalAuditItem",
    "DownstreamExportResult",
    "DownstreamOutputFormat",
    "DownstreamPackageValidator",
    "DownstreamValidatorVerdict",
    "EvalPackageCaseFingerprint",
    "EvalPackageExportResult",
    "EvalPackageManifest",
    "ExportAddedItem",
    "ExportExcludedNonBusinessItem",
    "ExportLossReport",
    "ExportOmittedItem",
    "ExportReadinessStatus",
    "ExportSplitMismatchError",
    "ExportValidationBlockedError",
    "MultiCompanyArchiveExportResult",
    "NativeArchiveExportResult",
    "PlannedContainerAlias",
    "PlannedDownstreamFile",
    "ReleaseApprovalRecord",
    "SuiteApprovalAuditResult",
    "VerificationKind",
    "combine_validator_verdicts",
    "contains_forbidden_key_recursive",
    "normalize_validator_verdict",
    "strip_forbidden_keys_recursive",
]
