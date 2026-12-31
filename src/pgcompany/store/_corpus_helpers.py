"""Fail-closed corpus directory scan and bottom-layer ACL helpers for ``corpus_importer.py``."""

from __future__ import annotations

import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg

from pgcompany.contracts.archive import (
    ArchiveIntegrityError,
    ArchiveSecurityError,
    ExternalCorpusFileSpec,
    validate_safe_relative_path,
)
from pgcompany.contracts.kernel import INTERNAL_TOKEN_ID
from pgcompany.store._archive_parquet import compute_file_sha256_and_size


@dataclass(frozen=True)
class ScannedCorpusItem:
    spec: ExternalCorpusFileSpec
    norm_rel_path: str
    entity_id: str
    binary_sha256: str
    byte_size: int
    job_id: UUID


def ensure_imported_actor_acl(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    actor_id: str,
) -> None:
    """Pure-SQL bottom-layer ACL registration for imported corpus owners (zero kernel/ import)."""
    cur.execute(
        "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
        (company_id, actor_id),
    )
    row = cur.fetchone()
    if row is not None:
        actor_tok = int(row[0])
    else:
        cur.execute(
            "SELECT COALESCE(MAX(token_id), 1) + 1 FROM acl_token_dict WHERE company_id = %s",
            (company_id,),
        )
        m_row = cur.fetchone()
        next_tok = int(m_row[0]) if m_row is not None else 2
        cur.execute(
            """
            INSERT INTO acl_token_dict (company_id, token_id, token_kind, token_key)
            VALUES (%s, %s, 'principal', %s)
            ON CONFLICT (company_id, token_key) DO NOTHING
            """,
            (company_id, next_tok, actor_id),
        )
        cur.execute(
            "SELECT token_id FROM acl_token_dict WHERE company_id = %s AND token_key = %s",
            (company_id, actor_id),
        )
        f_row = cur.fetchone()
        if f_row is None:
            raise ArchiveIntegrityError(f"Failed to allocate ACL token for {actor_id!r}")
        actor_tok = int(f_row[0])

    toks = sorted({INTERNAL_TOKEN_ID, actor_tok})
    cur.execute(
        """
        INSERT INTO principal_token_sets (
            company_id, principal_id, token_ids, policy_seq, updated_at
        ) VALUES (%s, %s, %s, 0, now())
        ON CONFLICT (company_id, principal_id)
        DO UPDATE SET token_ids = EXCLUDED.token_ids, updated_at = now()
        """,
        (company_id, actor_id, toks),
    )


def scan_corpus_dir_fail_closed(
    corpus_root: Path,
    files: Sequence[ExternalCorpusFileSpec],
    *,
    company_id: UUID,
) -> tuple[ScannedCorpusItem, ...]:
    """Walk entire corpus tree fail-closed (no symlinks/scripts/traversal) & compute SHA-256."""
    if not corpus_root.exists():
        raise ArchiveIntegrityError(f"Corpus directory does not exist: {corpus_root}")
    if corpus_root.is_symlink() or not corpus_root.is_dir():
        raise ArchiveSecurityError(
            f"Corpus root must be a real directory (symlinks forbidden): {corpus_root}"
        )
    resolved_root = corpus_root.resolve()

    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        cur_dir = Path(dirpath)
        for dname in dirnames:
            dpath = cur_dir / dname
            if dpath.is_symlink():
                raise ArchiveSecurityError(f"Symlink directory rejected in corpus: {dpath}")
        for fname in filenames:
            fpath = cur_dir / fname
            if fpath.is_symlink():
                raise ArchiveSecurityError(f"Symlink file rejected in corpus: {fpath}")
            resolved_f = fpath.resolve()
            if not resolved_f.is_relative_to(resolved_root):
                raise ArchiveSecurityError(f"Path escape rejected in corpus: {fpath}")
            rel_posix = resolved_f.relative_to(resolved_root).as_posix()
            validate_safe_relative_path(rel_posix, forbid_scripts=True)

    seen_sources: set[tuple[str, str]] = set()
    items: list[ScannedCorpusItem] = []
    for spec in files:
        norm_rel = validate_safe_relative_path(spec.rel_path, forbid_scripts=True)
        src_key = (spec.source_system.strip(), spec.source_id.strip())
        if src_key in seen_sources:
            raise ValueError(f"Duplicate (source_system, source_id) in corpus: {src_key}")
        seen_sources.add(src_key)

        full_path = (resolved_root / norm_rel).resolve()
        if not full_path.is_relative_to(resolved_root):
            raise ArchiveSecurityError(f"Path traversal outside corpus root: {spec.rel_path!r}")
        if full_path.is_symlink() or not full_path.is_file():
            raise ArchiveIntegrityError(f"Corpus file missing or not a regular file: {norm_rel!r}")

        sha, size = compute_file_sha256_and_size(full_path)
        stable_slug = uuid.uuid5(uuid.NAMESPACE_URL, f"{src_key[0]}:{src_key[1]}").hex[:16]
        entity_id = f"imp:{spec.entity_type}:{stable_slug}"
        # Key job_id on unique (source_system, source_id) so distinct aliases of one rel_path
        # never collide or silently drop jobs!
        job_id = uuid.uuid5(company_id, f"corpus-parse:{src_key[0]}:{src_key[1]}")
        items.append(
            ScannedCorpusItem(
                spec=spec,
                norm_rel_path=norm_rel,
                entity_id=entity_id,
                binary_sha256=sha,
                byte_size=size,
                job_id=job_id,
            )
        )
    items.sort(key=lambda it: it.entity_id)
    return tuple(items)


__all__ = [
    "ScannedCorpusItem",
    "ensure_imported_actor_acl",
    "scan_corpus_dir_fail_closed",
]
