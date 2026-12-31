"""Six-step fail-closed ``Plan 13`` Enterprise Archive restore engine (TC-25).

Restores a verified ``PgCompany Enterprise Archive`` (``manifest.json`` + 17 authoritative
``zstd`` Parquet tables + optional 384d ``embeddings/`` sidecar + optional deduplicated
``cas/`` blobs) into PostgreSQL 17 using high-throughput ``COPY BINARY`` without disabling any
immutability or monotonicity trigger.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg import sql

from pgcompany.contracts.archive import (
    ARCHIVE_TABLE_COLUMNS,
    AUTHORITATIVE_ARCHIVE_TABLES,
    KNOWN_ALEMBIC_REVISIONS,
    MINIMUM_ARCHIVE_ALEMBIC_REVISION,
    ArchiveCompatibilityError,
    ArchiveFileEntry,
    ArchiveIntegrityError,
    ArchivePostImportChecks,
    ArchiveRestoreResult,
    ArchiveSecurityError,
    BulkCopyStats,
    EnterpriseArchiveManifest,
    validate_archive_member_path,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.domains import build_default_registry
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.simulation.observe import observe
from pgcompany.store import health_queries, readonly
from pgcompany.store._archive_parquet import (
    compute_file_sha256_and_size,
    iter_parquet_table_rows,
)
from pgcompany.store.bulk_copy import (
    copy_entity_versions_binary,
    copy_table_binary,
    rebuild_bm25_search_chunks_binary,
    upsert_blob_objects_binary,
)
from pgcompany.store.cas import LocalCASStore

ExistingCompanyPolicy = Literal["skip", "error"]


def _reject_non_finite(token: str) -> Any:
    raise ArchiveIntegrityError(f"Non-finite JSON constant in manifest.json: {token!r}")


def _scan_archive_directory_fail_closed(archive_root: Path) -> set[str]:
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
            # Rejects executable scripts (setup.py, *.sh, etc.), forbidden tables, traversal
            validated = validate_archive_member_path(rel_posix)
            found_files.add(validated)

    return found_files


def verify_enterprise_archive(
    archive_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> EnterpriseArchiveManifest:
    """Steps 0–1: Fail-closed directory scan, ``manifest_sha256``, and per-file SHA-256 check."""
    root = Path(archive_dir)
    disk_files = _scan_archive_directory_fail_closed(root)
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

    # Pre-validate raw file paths before Pydantic so path traversal / scripts surface as
    # ArchiveSecurityError cleanly.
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


def _check_alembic_compatibility(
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


def _check_domain_pack_compatibility(
    manifest: EnterpriseArchiveManifest,
    *,
    registry: DomainPackRegistry,
    expected_pack_manifest_sha256: str | None = None,
    allow_minor_pack_version_drift: bool = False,
) -> None:
    if manifest.domain_pack not in registry.list_packs():
        raise ArchiveCompatibilityError(
            f"Archive domain_pack={manifest.domain_pack!r} is not registered "
            f"(available: {list(registry.list_packs())})"
        )
    pack = registry.get(manifest.domain_pack)
    if pack.pack_version != manifest.domain_pack_ver:
        if allow_minor_pack_version_drift:
            m_maj = manifest.domain_pack_ver.split(".", 1)[0]
            p_maj = pack.pack_version.split(".", 1)[0]
            if m_maj != p_maj:
                raise ArchiveCompatibilityError(
                    f"Major domain_pack_ver mismatch for {manifest.domain_pack!r}: "
                    f"archive={manifest.domain_pack_ver!r} vs installed={pack.pack_version!r}"
                )
        else:
            raise ArchiveCompatibilityError(
                f"domain_pack_ver mismatch for {manifest.domain_pack!r}: "
                f"archive={manifest.domain_pack_ver!r} vs installed={pack.pack_version!r}"
            )
    if expected_pack_manifest_sha256 is not None:
        exp = expected_pack_manifest_sha256.strip().lower()
        if manifest.pack_manifest_sha256 != exp:
            raise ArchiveCompatibilityError(
                f"pack_manifest_sha256 mismatch: archive={manifest.pack_manifest_sha256!r} "
                f"!= expected={exp!r}"
            )


def _remap_company_row(
    row: Sequence[Any],
    *,
    target_company_id: UUID,
    manifest: EnterpriseArchiveManifest,
    parent_exists: bool,
) -> tuple[Any, ...]:
    vals = list(row)
    vals[0] = target_company_id
    # Isolate during load; flipped to terminal state only after all 4 post-import checks pass
    vals[4] = "initializing"
    vals[6] = None  # lease_holder
    vals[7] = None  # lease_expires_at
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


def _iter_remapped_rows(
    table_name: str,
    rows: Iterable[tuple[Any, ...]],
    *,
    source_company_id: UUID,
    target_company_id: UUID,
    remapped: bool,
) -> Iterator[tuple[Any, ...]]:
    cols = ARCHIVE_TABLE_COLUMNS[table_name]
    cid_idx = cols.index("company_id") if "company_id" in cols else -1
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
        # Remap globally-unique UUID primary keys so multiple restored copies coexist cleanly
        if table_name == "resource_reservations":
            vals[0] = uuid.uuid5(target_company_id, f"res:{vals[0]}")
        elif table_name == "company_snapshots":
            vals[0] = uuid.uuid5(target_company_id, f"snap:{vals[0]}")
        yield tuple(vals)


def _hydrate_cas_blobs(
    archive_root: Path,
    manifest: EnterpriseArchiveManifest,
    cas_store: LocalCASStore,
) -> tuple[int, int]:
    restored = 0
    deduped = 0
    for entry in manifest.files:
        if not entry.path.startswith("cas/blobs/"):
            continue
        src = archive_root / entry.path
        data = src.read_bytes()
        digest, _target, existed = cas_store.put_bytes_local(data)
        if digest != entry.sha256:
            raise ArchiveIntegrityError(
                f"CAS blob SHA-256 mismatch during hydration: {digest} != {entry.sha256}"
            )
        if existed:
            deduped += 1
        else:
            restored += 1
    return restored, deduped


def _run_in_txn_post_import_checks(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    manifest: EnterpriseArchiveManifest,
    file_index: Mapping[str, ArchiveFileEntry],
    loaded_sidecar: bool,
    content_sha_sample_size: int,
) -> tuple[ArchivePostImportChecks, str | None]:
    # Check 1: commit_seq & exact row counts across all company-scoped authoritative tables
    cur.execute(
        "SELECT current_commit_seq FROM companies WHERE company_id = %s",
        (company_id,),
    )
    c_row = cur.fetchone()
    commit_seq_ok = c_row is not None and int(c_row[0]) == manifest.final_snapshot_seq

    verified_counts: dict[str, int] = {}
    row_counts_ok = True
    for tbl in AUTHORITATIVE_ARCHIVE_TABLES:
        if tbl == "blob_objects":
            continue
        cur.execute(
            sql.SQL("SELECT COUNT(*)::int FROM {} WHERE company_id = %s").format(
                sql.Identifier(tbl)
            ),
            (company_id,),
        )
        cnt_row = cur.fetchone()
        cnt = int(cnt_row[0]) if cnt_row is not None else 0
        verified_counts[tbl] = cnt
        declared = file_index[f"tables/{tbl}.parquet"].rows
        if declared is not None and cnt != declared:
            row_counts_ok = False
    if verified_counts.get("entity_versions", 0) != manifest.entity_version_count:
        row_counts_ok = False
    if loaded_sidecar:
        cur.execute(
            "SELECT COUNT(*)::int FROM search_chunks WHERE company_id = %s",
            (company_id,),
        )
        sc_row = cur.fetchone()
        sc_cnt = int(sc_row[0]) if sc_row is not None else 0
        verified_counts["search_chunks"] = sc_cnt
        declared_sc = file_index["embeddings/search_chunks_384d.parquet"].rows
        if (declared_sc is not None and sc_cnt != declared_sc) or (
            sc_cnt != manifest.embedding_sidecar.chunk_count
        ):
            row_counts_ok = False

    # Check 2: WITH RECURSIVE reporting-tree acyclicity
    cycle_actors, _active_int = health_queries.fetch_s1_reporting_tree_cycles(
        cur, company_id=company_id
    )
    reporting_tree_acyclic = cycle_actors == 0

    # Check 3: Zero dangling CAS binary_sha256 references
    dangling_blobs, _bin_cnt, _dangling_obs, _tot_obs = (
        health_queries.fetch_s4_cas_and_obligation_integrity(cur, company_id=company_id)
    )
    cas_zero_dangling = dangling_blobs == 0

    # Check 4a: Spot-check entity_versions.content_sha256 integrity
    cur.execute(
        """
        SELECT entity_type, parent_entity_id, title, body_text, metadata_json,
               binary_sha256, is_deleted, content_sha256
          FROM entity_versions
         WHERE company_id = %s
         ORDER BY entity_id ASC, version ASC
         LIMIT %s
        """,
        (company_id, content_sha_sample_size),
    )
    sample_rows = cur.fetchall()
    content_sha_ok = True
    for etype, pid, title, body, meta, bsha, is_del, stored_sha in sample_rows:
        expected_sha = canonical_sha256(
            {
                "entity_type": str(etype),
                "parent_entity_id": str(pid) if pid is not None else None,
                "title": str(title),
                "body_text": str(body),
                "metadata": dict(meta) if isinstance(meta, Mapping) else {},
                "binary_sha256": str(bsha).strip() if bsha is not None else None,
                "is_deleted": bool(is_del),
            }
        )
        if str(stored_sha).strip() != expected_sha:
            content_sha_ok = False
            break

    # Check 4b-pre: verify active internal principal token resolution & bitemporal read on cursor
    cur.execute(
        """
        SELECT actor_id
          FROM actors
         WHERE company_id = %s
           AND actor_kind = 'internal'
           AND is_active = TRUE
         ORDER BY actor_id ASC
         LIMIT 1
        """,
        (company_id,),
    )
    actor_row = cur.fetchone()
    smoke_actor = str(actor_row[0]) if actor_row is not None else None
    observe_pre_ok = True
    if smoke_actor is not None:
        toks = readonly.fetch_live_principal_tokens(
            cur, company_id=company_id, principal_id=smoke_actor
        )
        if not toks:
            observe_pre_ok = False
        else:
            readonly.query_visible_entity_rows(
                cur,
                company_id=company_id,
                principal_tokens=toks,
                snapshot_seq=manifest.final_snapshot_seq,
                as_of=manifest.sim_clock_utc,
                limit=5,
                use_live_fast_path=True,
            )

    checks = ArchivePostImportChecks(
        row_counts_ok=row_counts_ok,
        commit_seq_ok=commit_seq_ok,
        reporting_tree_acyclic=reporting_tree_acyclic,
        cas_zero_dangling=cas_zero_dangling,
        content_sha_sample_ok=content_sha_ok,
        observe_smoke_ok=observe_pre_ok,
        verified_row_counts=verified_counts,
        sampled_entity_count=len(sample_rows),
    )
    return checks, smoke_actor


def restore_enterprise_archive(
    conn: psycopg.Connection[Any],
    archive_dir: str | Path,
    *,
    registry: DomainPackRegistry | None = None,
    remap_company_id: bool = False,
    target_company_id: UUID | None = None,
    load_embeddings: bool = True,
    load_cas: bool = True,
    cas_root: str | Path | None = None,
    on_existing: ExistingCompanyPolicy = "skip",
    expected_manifest_sha256: str | None = None,
    expected_pack_manifest_sha256: str | None = None,
    allow_minor_pack_version_drift: bool = False,
    content_sha_sample_size: int = 16,
) -> ArchiveRestoreResult:
    """Restore a ``Plan 13`` Enterprise Archive atomically into PostgreSQL 17 via ``COPY BINARY``.

    Follows the 6-step deterministic pipeline:
    0–1. Fail-closed directory/script/symlink scan + ``manifest_sha256`` + per-file SHA-256.
    2. ``alembic_version`` + ``DomainPack`` + ``pack_manifest_sha256`` + existing-company gate.
    3. ``initializing`` transient isolation + topological ``COPY BINARY`` (triggers stay ON).
    4. Optional 384d ``search_chunks`` sidecar ``COPY BINARY`` or deterministic BM25 rebuild.
    5. Deduplicated local CAS hydration (when ``cas_root`` & ``load_cas`` are enabled).
    6. Four deterministic post-import checks -> atomic switch to terminal ``lifecycle_state``
       + live ``READ ONLY`` ``observe()`` smoke verification.
    """
    t0 = time.perf_counter()
    if type(content_sha_sample_size) is not int or content_sha_sample_size < 1:
        raise ValueError("content_sha_sample_size must be an integer >= 1")
    if on_existing not in ("skip", "error"):
        raise ValueError(f"Unsupported on_existing policy: {on_existing!r}")

    # Steps 0–1: Fail-closed security scan & cryptographic integrity verification
    resolved_root = Path(archive_dir).resolve()
    manifest = verify_enterprise_archive(
        resolved_root, expected_manifest_sha256=expected_manifest_sha256
    )
    eff_registry = registry if registry is not None else build_default_registry()
    _check_domain_pack_compatibility(
        manifest,
        registry=eff_registry,
        expected_pack_manifest_sha256=expected_pack_manifest_sha256,
        allow_minor_pack_version_drift=allow_minor_pack_version_drift,
    )

    if target_company_id is not None:
        eff_company_id = target_company_id
        remapped = eff_company_id != manifest.company_id
    elif remap_company_id:
        eff_company_id = uuid.uuid4()
        remapped = True
    else:
        eff_company_id = manifest.company_id
        remapped = False

    file_index = {e.path: e for e in manifest.files}
    copy_stats: list[BulkCopyStats] = []
    cas_restored = 0
    cas_deduped = 0

    smoke_actor: str | None = None
    checks: ArchivePostImportChecks | None = None
    embeddings_mode: Literal["sidecar_384d", "rebuilt_bm25_only", "skipped_existing"] = (
        "rebuilt_bm25_only"
    )

    with conn.transaction(), conn.cursor() as cur:
        # Step 2: DB revision & existing-company gate
        _check_alembic_compatibility(cur, archive_revision=manifest.alembic_revision)
        cur.execute(
            "SELECT lifecycle_state, current_commit_seq FROM companies WHERE company_id = %s",
            (eff_company_id,),
        )
        existing = cur.fetchone()
        if existing is not None:
            if on_existing == "error":
                raise ArchiveIntegrityError(
                    f"Company {eff_company_id} already exists (state={existing[0]!r}); "
                    "pass remap_company_id=True to import an isolated copy"
                )
            return ArchiveRestoreResult(
                company_id=eff_company_id,
                source_company_id=manifest.company_id,
                remapped=remapped,
                skipped_existing=True,
                final_lifecycle_state=str(existing[0]),
                snapshot_seq=int(existing[1]),
                copy_stats=(),
                embeddings_mode="skipped_existing",
                cas_blobs_restored=0,
                cas_blobs_deduped=0,
                checks=None,
                elapsed_seconds=time.perf_counter() - t0,
            )

        # Step 3: Strict topological COPY BINARY under 'initializing' transient state
        comp_rows = list(
            iter_parquet_table_rows(resolved_root / "tables/companies.parquet", "companies")
        )
        if len(comp_rows) != 1:
            raise ArchiveIntegrityError(
                f"tables/companies.parquet must contain exactly 1 row, got {len(comp_rows)}"
            )
        comp_row_cid = (
            comp_rows[0][0] if isinstance(comp_rows[0][0], UUID) else UUID(str(comp_rows[0][0]))
        )
        if comp_row_cid != manifest.company_id:
            raise ArchiveIntegrityError(
                f"tables/companies.parquet company_id={comp_row_cid} "
                f"!= manifest.company_id={manifest.company_id}"
            )
        parent_raw = comp_rows[0][13]
        parent_exists = False
        if parent_raw is not None:
            p_uuid = parent_raw if isinstance(parent_raw, UUID) else UUID(str(parent_raw))
            cur.execute("SELECT 1 FROM companies WHERE company_id = %s", (p_uuid,))
            parent_exists = cur.fetchone() is not None

        comp_row_ready = _remap_company_row(
            comp_rows[0],
            target_company_id=eff_company_id,
            manifest=manifest,
            parent_exists=parent_exists,
        )
        copy_stats.append(copy_table_binary(cur, "companies", (comp_row_ready,)))

        for tbl in AUTHORITATIVE_ARCHIVE_TABLES[1:]:
            p_path = resolved_root / f"tables/{tbl}.parquet"
            raw_stream = iter_parquet_table_rows(p_path, tbl)
            if tbl == "blob_objects":
                b_stats, _ins, _ded = upsert_blob_objects_binary(cur, raw_stream)
                copy_stats.append(b_stats)
            elif tbl == "entity_versions":
                remapped_ev = _iter_remapped_rows(
                    tbl,
                    raw_stream,
                    source_company_id=manifest.company_id,
                    target_company_id=eff_company_id,
                    remapped=remapped,
                )
                copy_stats.append(
                    copy_entity_versions_binary(cur, remapped_ev, validate_monotonic=True)
                )
            else:
                remapped_stream = _iter_remapped_rows(
                    tbl,
                    raw_stream,
                    source_company_id=manifest.company_id,
                    target_company_id=eff_company_id,
                    remapped=remapped,
                )
                copy_stats.append(copy_table_binary(cur, tbl, remapped_stream))

        # Ensure next_event_seq never falls behind restored sim_event_queue.reserved_seq
        cur.execute(
            """
            UPDATE companies
               SET next_event_seq = GREATEST(
                       next_event_seq,
                       COALESCE(
                           (SELECT MAX(reserved_seq) FROM sim_event_queue WHERE company_id = %s),
                           0
                       )
                   )
             WHERE company_id = %s
            """,
            (eff_company_id, eff_company_id),
        )

        # Step 4: Retrieval layer — load 384d sidecar OR deterministically rebuild BM25 chunks
        has_sidecar = (
            load_embeddings
            and manifest.embedding_sidecar.included
            and "embeddings/search_chunks_384d.parquet" in file_index
        )
        if has_sidecar:
            sc_stream = _iter_remapped_rows(
                "search_chunks",
                iter_parquet_table_rows(
                    resolved_root / "embeddings/search_chunks_384d.parquet", "search_chunks"
                ),
                source_company_id=manifest.company_id,
                target_company_id=eff_company_id,
                remapped=remapped,
            )
            copy_stats.append(copy_table_binary(cur, "search_chunks", sc_stream))
            if "embeddings/company_index_watermarks.parquet" in file_index:
                wm_stream = _iter_remapped_rows(
                    "company_index_watermarks",
                    iter_parquet_table_rows(
                        resolved_root / "embeddings/company_index_watermarks.parquet",
                        "company_index_watermarks",
                    ),
                    source_company_id=manifest.company_id,
                    target_company_id=eff_company_id,
                    remapped=remapped,
                )
                copy_stats.append(copy_table_binary(cur, "company_index_watermarks", wm_stream))
            else:
                cur.execute(
                    """
                    INSERT INTO company_index_watermarks (company_id, bm25_seq, embed_seq)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (company_id) DO NOTHING
                    """,
                    (eff_company_id, manifest.final_snapshot_seq, manifest.final_snapshot_seq),
                )
            embeddings_mode = "sidecar_384d"
        else:
            copy_stats.append(
                rebuild_bm25_search_chunks_binary(
                    cur,
                    company_id=eff_company_id,
                    bm25_seq=manifest.final_snapshot_seq,
                )
            )
            embeddings_mode = "rebuilt_bm25_only"

        # Step 6a: Run all 4 post-import checks BEFORE flipping lifecycle_state -> terminal
        checks, smoke_actor = _run_in_txn_post_import_checks(
            cur,
            company_id=eff_company_id,
            manifest=manifest,
            file_index=file_index,
            loaded_sidecar=has_sidecar,
            content_sha_sample_size=content_sha_sample_size,
        )
        if not checks.all_passed:
            raise ArchiveIntegrityError(
                f"Post-import self-checks failed (rolling back restore): {checks}"
            )

        cur.execute(
            """
            UPDATE companies
               SET lifecycle_state = %s,
                   updated_at = now()
             WHERE company_id = %s
            """,
            (manifest.lifecycle_state, eff_company_id),
        )

    # Step 5: Hydrate local CAS blobs strictly AFTER DB restore commits (no orphaned writes!)
    if load_cas and cas_root is not None and manifest.cas_pack.included:
        cas_restored, cas_deduped = _hydrate_cas_blobs(
            resolved_root, manifest, LocalCASStore(cas_root)
        )

    # Step 6b: Live READ ONLY observe() smoke verification once outer connection is IDLE
    if (
        smoke_actor is not None
        and conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
    ):
        observe(
            conn,
            company_id=eff_company_id,
            principal_id=smoke_actor,
            snapshot_seq=manifest.final_snapshot_seq,
            as_of=manifest.sim_clock_utc,
            limit=5,
        )

    return ArchiveRestoreResult(
        company_id=eff_company_id,
        source_company_id=manifest.company_id,
        remapped=remapped,
        skipped_existing=False,
        final_lifecycle_state=manifest.lifecycle_state,
        snapshot_seq=manifest.final_snapshot_seq,
        copy_stats=tuple(copy_stats),
        embeddings_mode=embeddings_mode,
        cas_blobs_restored=cas_restored,
        cas_blobs_deduped=cas_deduped,
        checks=checks,
        elapsed_seconds=time.perf_counter() - t0,
    )


__all__ = [
    "ExistingCompanyPolicy",
    "restore_enterprise_archive",
    "verify_enterprise_archive",
]
