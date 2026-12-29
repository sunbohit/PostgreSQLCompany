"""Declarative ``store_map`` storage whitelist registry (TC-05 / Plan 02 §4.1).

Every non-database storage prefix must be explicitly registered with its data kind, legal
writers/readers, boot-download policy, and snapshot inclusion rule. Unregistered paths or
path-traversal attempts are rejected fail-closed.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal

StoreKind = Literal[
    "record_binary",
    "company_state",
    "audit_log",
    "job_artifact",
    "node_local",
]


class UnregisteredStorePathError(ValueError):
    """Raised when a relative path is unsafe or unmatched in ``store_map``."""


@dataclass(frozen=True)
class StoreEntry:
    prefix: str
    kind: StoreKind
    writers: frozenset[str]
    readers: frozenset[str]
    include_in_snapshot: bool
    download_on_boot: bool = False
    description: str = ""


STORE_MAP: tuple[StoreEntry, ...] = (
    StoreEntry(
        prefix="blobs/",
        kind="record_binary",
        writers=frozenset({"kernel", "importer"}),
        readers=frozenset({"kernel", "retrieval", "exporter", "previewer"}),
        include_in_snapshot=True,
        download_on_boot=False,
        description="Content-addressed immutable binaries (blobs/aa/bb/<sha256>).",
    ),
    StoreEntry(
        prefix="snapshots/",
        kind="company_state",
        writers=frozenset({"snapshotter"}),
        readers=frozenset({"snapshotter", "restorer", "exporter"}),
        include_in_snapshot=True,
        download_on_boot=False,
        description="Consistent logical/archive snapshots exported at fixed snapshot_seq.",
    ),
    StoreEntry(
        prefix="logs/",
        kind="audit_log",
        writers=frozenset({"log_segments"}),
        readers=frozenset({"audit_reader", "operator"}),
        include_in_snapshot=False,
        download_on_boot=False,
        description="Segmented append-only LLM/audit logs; never downloaded on worker boot.",
    ),
    StoreEntry(
        prefix="exports/",
        kind="job_artifact",
        writers=frozenset({"exporter", "eval_packager"}),
        readers=frozenset({"operator", "download_api"}),
        include_in_snapshot=False,
        download_on_boot=False,
        description="Async job export bundles and packaged evaluation outputs.",
    ),
    StoreEntry(
        prefix="_local/",
        kind="node_local",
        writers=frozenset({"node_runtime", "log_spool"}),
        readers=frozenset({"node_runtime", "log_spool"}),
        include_in_snapshot=False,
        download_on_boot=False,
        description="Ephemeral node-local spool and scratch files; never uploaded or snapshotted.",
    ),
)


def _normalize_store_path(rel_path: str) -> str:
    raw = rel_path.replace("\\", "/").strip()
    if not raw or raw.startswith("/"):
        raise UnregisteredStorePathError(
            f"Store path must be non-empty relative path: {rel_path!r}"
        )
    # Reject drive letters (e.g. C:/foo) and directory traversal (..)
    if ":" in raw.split("/", 1)[0]:
        raise UnregisteredStorePathError(f"Absolute or drive-prefixed path rejected: {rel_path!r}")
    posix = PurePosixPath(raw)
    if any(part == ".." for part in posix.parts):
        raise UnregisteredStorePathError(f"Path traversal rejected: {rel_path!r}")
    return posix.as_posix()


def classify_store_path(rel_path: str) -> StoreEntry:
    """Resolve a relative storage path against ``STORE_MAP`` (fail-closed on unknown prefixes)."""
    normalized = _normalize_store_path(rel_path)
    for entry in STORE_MAP:
        if normalized.startswith(entry.prefix):
            return entry
    raise UnregisteredStorePathError(f"Unregistered store path: {rel_path!r}")


def filter_snapshot_paths(rel_paths: Iterable[str]) -> list[str]:
    """Return registered paths allowed in company snapshots (excludes logs, artifacts, local)."""
    allowed: list[str] = []
    for raw in rel_paths:
        normalized = _normalize_store_path(raw)
        entry = classify_store_path(normalized)
        if entry.include_in_snapshot:
            allowed.append(normalized)
    return allowed


def assert_role_can_access(
    rel_path: str, role: str, *, mode: Literal["read", "write"]
) -> StoreEntry:
    """Validate that a system role is authorized to read or write a registered storage path."""
    entry = classify_store_path(rel_path)
    allowed_roles = entry.writers if mode == "write" else entry.readers
    if role not in allowed_roles:
        raise PermissionError(
            f"Role {role!r} is not permitted to {mode} store kind {entry.kind!r} ({rel_path!r})"
        )
    return entry
