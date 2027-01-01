"""Pure ``Plan 13`` Enterprise Archive, ``COPY BINARY``, and External Corpus Import contracts.

Strictly obeys ``R1-CONTRACTS-PURE`` (zero imports outside ``pgcompany.contracts.*``, zero
``psycopg``, zero ``pyarrow``, zero filesystem/network I/O). Shared as the single source of
truth between ``TC-25`` (import/restore) and ``TC-26`` (export/packaging).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import PurePosixPath
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pgcompany.contracts._archive_tables import (
    ARCHIVE_FORMAT_VERSION as ARCHIVE_FORMAT_VERSION,
)
from pgcompany.contracts._archive_tables import (
    ARCHIVE_TABLE_COLUMNS as ARCHIVE_TABLE_COLUMNS,
)
from pgcompany.contracts._archive_tables import (
    ARCHIVE_TABLE_COPY_TYPES as ARCHIVE_TABLE_COPY_TYPES,
)
from pgcompany.contracts._archive_tables import (
    ARCHIVE_TABLE_ORDER_BY as ARCHIVE_TABLE_ORDER_BY,
)
from pgcompany.contracts._archive_tables import (
    AUTHORITATIVE_ARCHIVE_TABLES as AUTHORITATIVE_ARCHIVE_TABLES,
)
from pgcompany.contracts._archive_tables import (
    BUILTIN_DOMAIN_PACK_VERSIONS as BUILTIN_DOMAIN_PACK_VERSIONS,
)
from pgcompany.contracts._archive_tables import (
    DEFAULT_PARSER_SANDBOX_MAX_RSS_BYTES as DEFAULT_PARSER_SANDBOX_MAX_RSS_BYTES,
)
from pgcompany.contracts._archive_tables import (
    FORBIDDEN_ARCHIVE_TABLES as FORBIDDEN_ARCHIVE_TABLES,
)
from pgcompany.contracts._archive_tables import (
    KNOWN_ALEMBIC_REVISIONS as KNOWN_ALEMBIC_REVISIONS,
)
from pgcompany.contracts._archive_tables import (
    MINIMUM_ARCHIVE_ALEMBIC_REVISION as MINIMUM_ARCHIVE_ALEMBIC_REVISION,
)
from pgcompany.contracts._archive_tables import (
    OPTIONAL_SIDECAR_TABLES as OPTIONAL_SIDECAR_TABLES,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.verification import SplitTag


@runtime_checkable
class DomainPackCatalog(Protocol):
    """Structural protocol satisfied by ``DomainPackRegistry`` without importing ``kernel/``."""

    def list_packs(self) -> tuple[str, ...]: ...

    def get(self, pack_id: str) -> Any: ...


FORBIDDEN_EXECUTABLE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyw",
        ".pyc",
        ".pyo",
        ".sh",
        ".bash",
        ".zsh",
        ".bat",
        ".cmd",
        ".ps1",
        ".vbs",
        ".vbe",
        ".wsf",
        ".jse",
        ".js",
        ".mjs",
        ".cjs",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".msi",
        ".com",
        ".scr",
        ".lnk",
        ".hta",
        ".reg",
        ".jar",
        ".pif",
        ".cpl",
    }
)
FORBIDDEN_SCRIPT_FILENAMES: frozenset[str] = frozenset(
    {"setup.py", "install.sh", "makefile", "autorun.inf", "postinstall.sh", "preinstall.sh"}
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMPANY_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_CAS_RELPATH_RE = re.compile(r"^cas/blobs/([0-9a-f]{2})/([0-9a-f]{2})/([0-9a-f]{64})$")


def default_pgcompany_version() -> str:
    """Resolve the installed ``pgcompany`` distribution version dynamically."""
    try:
        return importlib_metadata.version("pgcompany")
    except importlib_metadata.PackageNotFoundError:
        return "0.3.1"


def validate_company_slug(slug: str) -> str:
    """Validate a single-segment, safe ``company_slug`` (blocks ``/``, ``\\``, scripts)."""
    if not isinstance(slug, str) or not slug:
        raise ArchiveSecurityError(f"company_slug must be a non-empty string: {slug!r}")
    if (
        "\x00" in slug
        or "/" in slug
        or "\\" in slug
        or ":" in slug
        or slug != slug.strip()
        or slug.endswith(".")
        or _COMPANY_SLUG_RE.fullmatch(slug) is None
    ):
        raise ArchiveSecurityError(
            f"Invalid multi-segment or unsafe company_slug rejected: {slug!r} "
            "(must be a single segment matching ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ "
            "without trailing dot)"
        )
    low = slug.lower()
    if low in FORBIDDEN_SCRIPT_FILENAMES:
        raise ArchiveSecurityError(f"Forbidden script name rejected as company_slug: {slug!r}")
    suffix_low = PurePosixPath(slug).suffix.lower()
    if suffix_low in FORBIDDEN_EXECUTABLE_EXTENSIONS:
        raise ArchiveSecurityError(
            f"Forbidden executable extension {suffix_low!r} rejected in company_slug: {slug!r}"
        )
    return slug


_ALLOWED_ARCHIVE_TABLE_FILES: frozenset[str] = frozenset(
    f"tables/{tbl}.parquet" for tbl in AUTHORITATIVE_ARCHIVE_TABLES
)
_ALLOWED_SIDECAR_FILES: frozenset[str] = frozenset(
    {
        "embeddings/search_chunks_384d.parquet",
        "embeddings/company_index_watermarks.parquet",
    }
)


class ArchiveError(RuntimeError):
    """Base error for ``Plan 13`` Enterprise Archive and bulk import operations."""


class ArchiveSecurityError(ArchiveError):
    """Fail-closed error on path traversal, symlinks, forbidden scripts, or forbidden tables."""


class ArchiveIntegrityError(ArchiveError):
    """Fail-closed error on SHA-256 mismatch, row count drift, or dangling/corrupt records."""


class ArchiveCompatibilityError(ArchiveError):
    """Fail-closed error on incompatible Alembic revision, DomainPack, or pack manifest SHA."""


class BulkCopyMonotonicityError(ArchiveIntegrityError):
    """Raised when ``entity_versions`` rows violate strict ``(entity_id, version)`` order."""


def validate_safe_relative_path(
    rel_path: str,
    *,
    forbid_scripts: bool = True,
) -> str:
    """Validate and normalize a relative POSIX path (blocks traversal, ADS, trailing dot/ws)."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ArchiveSecurityError(f"Empty or non-string relative path rejected: {rel_path!r}")
    if "\x00" in rel_path:
        raise ArchiveSecurityError(f"NUL byte in path rejected: {rel_path!r}")
    raw = rel_path.replace("\\", "/")
    if raw.startswith("/") or raw.startswith("~"):
        raise ArchiveSecurityError(f"Absolute or home-prefixed path rejected: {rel_path!r}")
    if raw.endswith("/"):
        raise ArchiveSecurityError(f"Directory path rejected where file expected: {rel_path!r}")
    raw_segments = [seg for seg in raw.split("/") if seg != ""]
    if not raw_segments:
        raise ArchiveSecurityError(f"Empty relative path rejected: {rel_path!r}")
    for seg in raw_segments:
        if seg in {".", ".."}:
            raise ArchiveSecurityError(f"Dot/parent directory traversal rejected: {rel_path!r}")
        if ":" in seg:
            raise ArchiveSecurityError(
                f"Colon (drive prefix or NTFS alternate data stream) rejected: {rel_path!r}"
            )
        if seg != seg.rstrip() or seg.endswith("."):
            raise ArchiveSecurityError(
                f"Path segment with trailing whitespace or dot rejected: {rel_path!r}"
            )
    posix = PurePosixPath(*raw_segments)
    normalized = posix.as_posix()

    if forbid_scripts:
        name_low = posix.name.lower()
        if name_low in FORBIDDEN_SCRIPT_FILENAMES:
            raise ArchiveSecurityError(
                f"Forbidden executable/script filename rejected in package: {rel_path!r}"
            )
        suffix_low = posix.suffix.lower()
        if suffix_low in FORBIDDEN_EXECUTABLE_EXTENSIONS:
            raise ArchiveSecurityError(
                f"Forbidden executable/script extension {suffix_low!r} rejected: {rel_path!r}"
            )
    return normalized


def validate_archive_member_path(rel_path: str) -> str:
    """Validate a member path strictly against the ``Plan 13`` Enterprise Archive whitelist."""
    norm = validate_safe_relative_path(rel_path, forbid_scripts=True)
    if norm == "manifest.json":
        return norm
    if norm in _ALLOWED_ARCHIVE_TABLE_FILES or norm in _ALLOWED_SIDECAR_FILES:
        return norm
    if norm.startswith("tables/") and norm.endswith(".parquet"):
        stem = norm[len("tables/") : -len(".parquet")]
        if stem in FORBIDDEN_ARCHIVE_TABLES:
            raise ArchiveSecurityError(
                f"Forbidden non-archive table {stem!r} rejected inside Enterprise Archive"
            )
    m = _CAS_RELPATH_RE.fullmatch(norm)
    if m is not None:
        p1, p2, digest = m.group(1), m.group(2), m.group(3)
        if digest[:2] != p1 or digest[2:4] != p2:
            raise ArchiveSecurityError(
                f"CAS blob path prefix mismatch ({p1}/{p2} vs {digest[:4]}): {rel_path!r}"
            )
        return norm
    raise ArchiveSecurityError(
        f"Unrecognized or disallowed file inside Enterprise Archive: {rel_path!r}"
    )


class _StrictArchiveModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArchiveFileEntry(_StrictArchiveModel):
    """Exact integrity descriptor for one Parquet or CAS file in ``manifest.json``."""

    path: str
    sha256: str
    bytes: int = Field(ge=0)
    rows: int | None = Field(default=None, ge=0)

    @field_validator("path")
    @classmethod
    def _check_path(cls, val: str) -> str:
        norm = validate_archive_member_path(val)
        if norm == "manifest.json":
            raise ValueError("manifest.json must not list itself inside files[]")
        return norm

    @field_validator("sha256")
    @classmethod
    def _check_sha(cls, val: str) -> str:
        cleaned = val.strip().lower()
        if _SHA256_RE.fullmatch(cleaned) is None:
            raise ValueError(f"Invalid SHA-256 hex digest: {val!r}")
        return cleaned

    @model_validator(mode="after")
    def _check_parquet_rows_present(self) -> ArchiveFileEntry:
        if self.path.startswith(("tables/", "embeddings/")) and self.rows is None:
            raise ValueError(
                f"Parquet archive entry {self.path!r} must declare explicit non-null rows count"
            )
        return self


class EmbeddingSidecarMeta(_StrictArchiveModel):
    included: bool = False
    model_id: str | None = None
    dimensions: int = Field(default=384, ge=1)
    chunk_count: int = Field(default=0, ge=0)


class CasPackMeta(_StrictArchiveModel):
    included: bool = False
    blob_count: int = Field(default=0, ge=0)
    total_bytes: int = Field(default=0, ge=0)


class ArchiveProvenance(_StrictArchiveModel):
    generation_mode: str = "simulation"
    models_used: tuple[str, ...] = ()
    license: str = "Apache-2.0"


class EnterpriseArchiveManifest(_StrictArchiveModel):
    """Strong-typed ``Plan 13`` Enterprise Archive ``manifest.json`` contract."""

    archive_format_version: int = ARCHIVE_FORMAT_VERSION
    pgcompany_version: str
    alembic_revision: str
    company_id: UUID
    company_slug: str
    org_name: str
    domain_pack: str
    domain_pack_ver: str
    pack_manifest_sha256: str | None = None
    policy_version: str
    lifecycle_state: Literal["finished", "stopped", "archived"] = "finished"
    split_tag: SplitTag
    final_snapshot_seq: int = Field(ge=0)
    sim_clock_utc: datetime
    actor_counts: dict[str, int]
    entity_version_count: int = Field(ge=0)
    embedding_sidecar: EmbeddingSidecarMeta = Field(default_factory=EmbeddingSidecarMeta)
    cas_pack: CasPackMeta = Field(default_factory=CasPackMeta)
    provenance: ArchiveProvenance = Field(default_factory=ArchiveProvenance)
    files: tuple[ArchiveFileEntry, ...]
    manifest_sha256: str = ""

    @field_validator("archive_format_version")
    @classmethod
    def _check_format_ver(cls, val: int) -> int:
        if val != ARCHIVE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported archive_format_version={val}; expected {ARCHIVE_FORMAT_VERSION}"
            )
        return val

    @field_validator("company_slug")
    @classmethod
    def _check_company_slug(cls, val: str) -> str:
        return validate_company_slug(val)

    @field_validator("sim_clock_utc")
    @classmethod
    def _check_aware_clock(cls, val: datetime) -> datetime:
        if val.tzinfo is None:
            raise ValueError("sim_clock_utc must be timezone-aware")
        return val.astimezone(UTC)

    @field_validator("pack_manifest_sha256")
    @classmethod
    def _check_pack_sha(cls, val: str | None) -> str | None:
        if val is None:
            return None
        cleaned = val.strip().lower()
        if _SHA256_RE.fullmatch(cleaned) is None:
            raise ValueError(f"pack_manifest_sha256 must be 64-char hex, got {val!r}")
        return cleaned

    @model_validator(mode="after")
    def _check_unique_files(self) -> EnterpriseArchiveManifest:
        by_path: dict[str, ArchiveFileEntry] = {}
        for entry in self.files:
            if entry.path in by_path:
                raise ValueError(f"Duplicate file path in manifest.files: {entry.path!r}")
            by_path[entry.path] = entry
        if self.embedding_sidecar.included:
            for req in (
                "embeddings/search_chunks_384d.parquet",
                "embeddings/company_index_watermarks.parquet",
            ):
                if req not in by_path:
                    raise ValueError(
                        f"embedding_sidecar.included=True requires {req!r} in manifest.files"
                    )
        if self.cas_pack.included:
            cas_entries = [e for p, e in by_path.items() if p.startswith("cas/blobs/")]
            if len(cas_entries) != self.cas_pack.blob_count:
                raise ValueError(
                    f"cas_pack.blob_count={self.cas_pack.blob_count} != "
                    f"{len(cas_entries)} CAS entries in manifest.files"
                )
            tot_bytes = sum(e.bytes for e in cas_entries)
            if tot_bytes != self.cas_pack.total_bytes:
                raise ValueError(f"cas_pack.total_bytes={self.cas_pack.total_bytes} != {tot_bytes}")
        return self

    def fingerprint_payload(self) -> dict[str, Any]:
        """Return canonical dict payload (excluding ``manifest_sha256``) for hashing."""
        data = self.model_dump(mode="json")
        data.pop("manifest_sha256", None)
        return data

    def compute_manifest_sha256(self) -> str:
        """Compute canonical SHA-256 over the manifest body (excluding ``manifest_sha256``)."""
        return canonical_sha256(self.fingerprint_payload())

    def with_computed_sha256(self) -> EnterpriseArchiveManifest:
        """Return a new manifest instance with ``manifest_sha256`` populated."""
        return self.model_copy(update={"manifest_sha256": self.compute_manifest_sha256()})

    def verify_manifest_sha256(self, expected_sha256: str | None = None) -> None:
        """Fail closed if ``manifest_sha256`` is missing, mismatched, or disagrees with caller."""
        actual = self.compute_manifest_sha256()
        if _SHA256_RE.fullmatch(self.manifest_sha256) is None or self.manifest_sha256 != actual:
            raise ArchiveIntegrityError(
                f"manifest_sha256 mismatch: declared={self.manifest_sha256!r} != computed={actual}"
            )
        if expected_sha256 is not None:
            exp = expected_sha256.strip().lower()
            if actual != exp:
                raise ArchiveIntegrityError(
                    f"manifest_sha256 disagrees with expected registry digest: "
                    f"computed={actual} != expected={exp}"
                )


@dataclass(frozen=True)
class BulkCopyStats:
    """Measured ``COPY BINARY`` throughput statistics for one PostgreSQL table."""

    table_name: str
    rows_copied: int
    elapsed_seconds: float

    @property
    def rows_per_second(self) -> float:
        if self.elapsed_seconds <= 0.0:
            return float(self.rows_copied)
        return self.rows_copied / self.elapsed_seconds


@dataclass(frozen=True)
class ArchivePostImportChecks:
    """Outcome of the mandatory deterministic post-import self-checks (Plan 13 §4 step 6)."""

    row_counts_ok: bool
    commit_seq_ok: bool
    sim_clock_ok: bool
    reporting_tree_acyclic: bool
    cas_zero_dangling: bool
    obligations_zero_dangling: bool
    content_sha_sample_ok: bool
    observe_smoke_ok: bool
    verified_row_counts: Mapping[str, int]
    sampled_entity_count: int

    @property
    def all_passed(self) -> bool:
        return (
            self.row_counts_ok
            and self.commit_seq_ok
            and self.sim_clock_ok
            and self.reporting_tree_acyclic
            and self.cas_zero_dangling
            and self.obligations_zero_dangling
            and self.content_sha_sample_ok
            and self.observe_smoke_ok
        )


@dataclass(frozen=True)
class ArchiveRestoreResult:
    """Complete audit result of restoring one ``Plan 13`` Enterprise Archive."""

    company_id: UUID
    source_company_id: UUID
    remapped: bool
    skipped_existing: bool
    final_lifecycle_state: str
    snapshot_seq: int
    copy_stats: tuple[BulkCopyStats, ...]
    embeddings_mode: Literal["sidecar_384d", "rebuilt_bm25_only", "skipped_existing"]
    cas_blobs_restored: int
    cas_blobs_deduped: int
    checks: ArchivePostImportChecks | None
    elapsed_seconds: float


@dataclass(frozen=True)
class ParsedDocumentResult:
    """Structured output returned by a ``DocumentParserPlugin`` or ``parsed_artifact_cache``."""

    extracted_text: str
    page_count: int | None
    page_offsets: tuple[dict[str, int], ...]
    parser_version: str


@runtime_checkable
class DocumentParserPlugin(Protocol):
    """Optional pluggable document parser contract (heavy PDF/Office parsers stay out of core)."""

    @property
    def parser_version(self) -> str: ...

    @property
    def supported_mime_types(self) -> frozenset[str]: ...

    def parse_bytes(
        self,
        data: bytes,
        *,
        mime_type: str,
        filename: str,
    ) -> ParsedDocumentResult: ...


@dataclass(frozen=True)
class ExternalCorpusFileSpec:
    """Single external corpus file entry bound to honest ``(source_system, source_id)`` lineage."""

    source_system: str
    source_id: str
    rel_path: str
    entity_type: str = "document"
    title: str | None = None
    occurred_at: datetime | None = None
    available_at: datetime | None = None
    actor_id: str = "actor:import_owner"
    mime_type: str = "text/plain"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_system.strip() or not self.source_id.strip():
            raise ValueError("source_system and source_id must be non-empty")
        validate_safe_relative_path(self.rel_path, forbid_scripts=True)
        if self.occurred_at is not None and self.occurred_at.tzinfo is None:
            raise ValueError("ExternalCorpusFileSpec.occurred_at must be timezone-aware")
        if self.available_at is not None and self.available_at.tzinfo is None:
            raise ValueError("ExternalCorpusFileSpec.available_at must be timezone-aware")


@dataclass(frozen=True)
class CorpusImportResult:
    """Honest accounting for a resumable, globally deduplicated external corpus import."""

    company_id: UUID
    total_files: int
    blobs_uploaded: int
    blobs_deduped: int
    cache_hits: int
    freshly_parsed: int
    parser_invocations: int
    entities_imported: int
    source_id_map: Mapping[str, str]
    never_ticked: bool
    elapsed_seconds: float


__all__ = [
    "ARCHIVE_FORMAT_VERSION",
    "ARCHIVE_TABLE_COLUMNS",
    "ARCHIVE_TABLE_COPY_TYPES",
    "ARCHIVE_TABLE_ORDER_BY",
    "AUTHORITATIVE_ARCHIVE_TABLES",
    "BUILTIN_DOMAIN_PACK_VERSIONS",
    "DEFAULT_PARSER_SANDBOX_MAX_RSS_BYTES",
    "FORBIDDEN_ARCHIVE_TABLES",
    "FORBIDDEN_EXECUTABLE_EXTENSIONS",
    "FORBIDDEN_SCRIPT_FILENAMES",
    "KNOWN_ALEMBIC_REVISIONS",
    "MINIMUM_ARCHIVE_ALEMBIC_REVISION",
    "OPTIONAL_SIDECAR_TABLES",
    "ArchiveCompatibilityError",
    "ArchiveError",
    "ArchiveFileEntry",
    "ArchiveIntegrityError",
    "ArchivePostImportChecks",
    "ArchiveProvenance",
    "ArchiveRestoreResult",
    "ArchiveSecurityError",
    "BulkCopyMonotonicityError",
    "BulkCopyStats",
    "CasPackMeta",
    "CorpusImportResult",
    "DocumentParserPlugin",
    "DomainPackCatalog",
    "EmbeddingSidecarMeta",
    "EnterpriseArchiveManifest",
    "ExternalCorpusFileSpec",
    "ParsedDocumentResult",
    "default_pgcompany_version",
    "validate_archive_member_path",
    "validate_company_slug",
    "validate_safe_relative_path",
]
