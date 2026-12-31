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
from pathlib import PurePosixPath
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.verification import SplitTag

ARCHIVE_FORMAT_VERSION: int = 1
DEFAULT_PARSER_SANDBOX_MAX_RSS_BYTES: int = 405 * 1024 * 1024  # 405 MiB recycle ceiling

# Ordered migration chain through current HEAD so restore gates can verify forward/backward
# compatibility without hardcoding a single revision string.
KNOWN_ALEMBIC_REVISIONS: tuple[str, ...] = (
    "0001_core_schema",
    "0002_hardening",
    "0003_bitemporal_frontier_indexes",
    "0004_tool_compile_indexes",
    "0005_unique_live_path_index",
    "0006_fork_causal_seq_columns",
    "0007_retrieval_indexes",
    "0008_edge_bitemporal_index",
    "0009_sim_queue_seq_and_index",
    "0010_unlogged_overlay_pool",
    "0011_overlay_truncate_lock",
)
MINIMUM_ARCHIVE_ALEMBIC_REVISION: str = "0009_sim_queue_seq_and_index"

# Strict topological order for the 17 authoritative Plan 13 Enterprise Archive tables.
# Satisfies all foreign keys and trg_entity_versions_monotonic without disabling any trigger.
AUTHORITATIVE_ARCHIVE_TABLES: tuple[str, ...] = (
    "companies",
    "actors",
    "org_groups",
    "acl_token_dict",
    "principal_token_sets",
    "group_memberships",
    "blob_objects",
    "entity_versions",
    "entity_edges",
    "obligations",
    "resource_reservations",
    "events",
    "command_receipts",
    "visibility_receipts",
    "sim_event_queue",
    "actor_memories",
    "company_snapshots",
)

OPTIONAL_SIDECAR_TABLES: tuple[str, ...] = (
    "search_chunks",
    "company_index_watermarks",
)

# Tables that MUST NEVER appear inside a business Enterprise Archive (Plan 13 §3.3 & R11).
FORBIDDEN_ARCHIVE_TABLES: frozenset[str] = frozenset(
    {
        "control_interventions",
        "action_ledger",
        "task_cases",
        "outbox",
        "jobs",
        "capacity_reservations",
        "llm_usage_buckets",
        "parsed_artifact_cache",
        "query_embedding_cache",
    }
)

# Canonical column order & PostgreSQL COPY BINARY wire types for all 17 + 2 archive tables.
# Matches migrations 0001..0011 verbatim.
ARCHIVE_TABLE_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "companies": (
        "company_id",
        "org_name",
        "domain_pack",
        "domain_pack_ver",
        "lifecycle_state",
        "current_epoch",
        "lease_holder",
        "lease_expires_at",
        "fenced_out_holders",
        "current_commit_seq",
        "next_event_seq",
        "sim_clock",
        "horizon_end",
        "parent_company_id",
        "fork_snapshot_seq",
        "schema_version",
        "policy_version",
        "config_json",
        "created_at",
        "updated_at",
    ),
    "actors": (
        "company_id",
        "actor_id",
        "actor_kind",
        "display_name",
        "role_title",
        "timezone",
        "work_schedule_json",
        "profile_json",
        "is_active",
    ),
    "org_groups": (
        "company_id",
        "group_id",
        "group_kind",
        "display_name",
        "acl_token_id",
        "rules_json",
    ),
    "acl_token_dict": (
        "company_id",
        "token_id",
        "token_kind",
        "token_key",
    ),
    "principal_token_sets": (
        "company_id",
        "principal_id",
        "token_ids",
        "policy_seq",
        "updated_at",
    ),
    "group_memberships": (
        "company_id",
        "group_id",
        "member_id",
        "member_kind",
        "role_in_group",
        "commit_seq",
        "available_at",
        "superseded_seq",
        "superseded_available_at",
        "is_active",
    ),
    "blob_objects": (
        "binary_sha256",
        "byte_size",
        "mime_type",
        "storage_uri",
        "ref_count",
        "created_at",
    ),
    "entity_versions": (
        "company_id",
        "entity_id",
        "version",
        "entity_type",
        "parent_entity_id",
        "commit_seq",
        "occurred_at",
        "available_at",
        "effective_time",
        "superseded_seq",
        "superseded_available_at",
        "acl_tokens",
        "origin_kind",
        "actor_id",
        "actor_kind",
        "title",
        "body_text",
        "metadata_json",
        "binary_sha256",
        "content_sha256",
        "command_id",
        "is_deleted",
    ),
    "entity_edges": (
        "company_id",
        "src_entity_id",
        "edge_kind",
        "dst_entity_id",
        "commit_seq",
        "available_at",
        "superseded_seq",
        "superseded_available_at",
        "is_active",
        "metadata_json",
    ),
    "obligations": (
        "company_id",
        "obligation_id",
        "owner_id",
        "requester_id",
        "source_entity_id",
        "obligation_kind",
        "state",
        "due_at",
        "required_artifact",
        "witness_commit_seq",
        "cadence_json",
        "updated_at",
    ),
    "resource_reservations": (
        "reservation_id",
        "company_id",
        "resource_id",
        "occupied_range",
        "activity_kind",
        "owner_event_id",
        "is_active",
        "created_commit_seq",
        "cancelled_commit_seq",
    ),
    "events": (
        "company_id",
        "commit_seq",
        "event_ordinal",
        "event_type",
        "command_id",
        "actor_id",
        "observed_seq",
        "origin_kind",
        "entity_refs",
        "payload_json",
        "occurred_at",
        "committed_at",
    ),
    "command_receipts": (
        "company_id",
        "command_id",
        "payload_sha256",
        "status",
        "commit_seq",
        "error_code",
        "result_json",
        "created_at",
    ),
    "visibility_receipts": (
        "company_id",
        "principal_id",
        "entity_id",
        "version",
        "receipt_kind",
        "at_sim_time",
        "commit_seq",
    ),
    "sim_event_queue": (
        "company_id",
        "scheduled_time",
        "phase",
        "reserved_seq",
        "event_kind",
        "actor_id",
        "dedup_token",
        "payload_json",
        "status",
        "created_commit_seq",
        "completed_commit_seq",
    ),
    "actor_memories": (
        "memory_id",
        "company_id",
        "actor_id",
        "memory_kind",
        "content_text",
        "confidence",
        "observed_seq",
        "observed_at",
        "source_entity_refs",
        "invalidated_at_seq",
        "invalidated_at_time",
        "metadata_json",
    ),
    "company_snapshots": (
        "snapshot_id",
        "company_id",
        "snapshot_kind",
        "snapshot_seq",
        "sim_clock",
        "created_at",
    ),
    "search_chunks": (
        "company_id",
        "entity_id",
        "version",
        "chunk_ordinal",
        "entity_type",
        "parent_entity_id",
        "parent_title",
        "owner_actor_id",
        "commit_seq",
        "available_at",
        "superseded_seq",
        "superseded_available_at",
        "acl_tokens",
        "char_start",
        "char_end",
        "title_text",
        "chunk_text",
        "embedding",
    ),
    "company_index_watermarks": (
        "company_id",
        "bm25_seq",
        "embed_seq",
        "updated_at",
    ),
}

ARCHIVE_TABLE_ORDER_BY: Mapping[str, str] = {
    "companies": "company_id ASC",
    "actors": "actor_id ASC",
    "org_groups": "group_id ASC",
    "acl_token_dict": "token_id ASC",
    "principal_token_sets": "principal_id ASC",
    "group_memberships": "group_id ASC, member_id ASC, commit_seq ASC",
    "blob_objects": "binary_sha256 ASC",
    "entity_versions": "entity_id ASC, version ASC",
    "entity_edges": "commit_seq ASC, src_entity_id ASC, edge_kind ASC, dst_entity_id ASC",
    "obligations": "obligation_id ASC",
    "resource_reservations": "created_commit_seq ASC, reservation_id ASC",
    "events": "commit_seq ASC, event_ordinal ASC",
    "command_receipts": "command_id ASC",
    "visibility_receipts": (
        "commit_seq ASC, principal_id ASC, entity_id ASC, version ASC, receipt_kind ASC"
    ),
    "sim_event_queue": "scheduled_time ASC, phase ASC, reserved_seq ASC",
    "actor_memories": "actor_id ASC, observed_seq ASC, memory_id ASC",
    "company_snapshots": "snapshot_seq ASC, snapshot_id ASC",
    "search_chunks": "entity_id ASC, version ASC, chunk_ordinal ASC",
    "company_index_watermarks": "company_id ASC",
}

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
    }
)
FORBIDDEN_SCRIPT_FILENAMES: frozenset[str] = frozenset(
    {
        "setup.py",
        "install.sh",
        "makefile",
        "autorun.inf",
        "postinstall.sh",
        "preinstall.sh",
    }
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CAS_RELPATH_RE = re.compile(r"^cas/blobs/([0-9a-f]{2})/([0-9a-f]{2})/([0-9a-f]{64})$")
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
    """Validate and normalize a relative POSIX path (rejects traversal, drives, scripts)."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ArchiveSecurityError(f"Empty or non-string relative path rejected: {rel_path!r}")
    if "\x00" in rel_path:
        raise ArchiveSecurityError(f"NUL byte in path rejected: {rel_path!r}")
    raw = rel_path.replace("\\", "/")
    if raw.startswith("/") or raw.startswith("~"):
        raise ArchiveSecurityError(f"Absolute or home-prefixed path rejected: {rel_path!r}")
    first_seg = raw.split("/", 1)[0]
    if ":" in first_seg:
        raise ArchiveSecurityError(f"Drive-prefixed path rejected: {rel_path!r}")
    raw_segments = [seg for seg in raw.split("/") if seg != ""]
    if any(seg in {".", ".."} for seg in raw_segments):
        raise ArchiveSecurityError(f"Dot/parent directory traversal rejected: {rel_path!r}")
    if raw.endswith("/"):
        raise ArchiveSecurityError(f"Directory path rejected where file expected: {rel_path!r}")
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
        seen: set[str] = set()
        for entry in self.files:
            if entry.path in seen:
                raise ValueError(f"Duplicate file path in manifest.files: {entry.path!r}")
            seen.add(entry.path)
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
    """Outcome of the 4 mandatory deterministic post-import self-checks (Plan 13 §4 step 6)."""

    row_counts_ok: bool
    commit_seq_ok: bool
    reporting_tree_acyclic: bool
    cas_zero_dangling: bool
    content_sha_sample_ok: bool
    observe_smoke_ok: bool
    verified_row_counts: Mapping[str, int]
    sampled_entity_count: int

    @property
    def all_passed(self) -> bool:
        return (
            self.row_counts_ok
            and self.commit_seq_ok
            and self.reporting_tree_acyclic
            and self.cas_zero_dangling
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
    "ARCHIVE_TABLE_ORDER_BY",
    "AUTHORITATIVE_ARCHIVE_TABLES",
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
    "EmbeddingSidecarMeta",
    "EnterpriseArchiveManifest",
    "ExternalCorpusFileSpec",
    "ParsedDocumentResult",
    "validate_archive_member_path",
    "validate_safe_relative_path",
]
