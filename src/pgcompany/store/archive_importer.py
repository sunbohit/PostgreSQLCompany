"""Six-step fail-closed ``Plan 13`` Enterprise Archive restore engine (TC-25).

Restores a verified ``PgCompany Enterprise Archive`` (``manifest.json`` + 17 authoritative
``zstd`` Parquet tables + optional 384d ``embeddings/`` sidecar + optional deduplicated
``cas/`` blobs) into PostgreSQL 17 using high-throughput ``COPY BINARY`` without disabling any
immutability or monotonicity trigger.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import psycopg
from psycopg import sql

from pgcompany.contracts.archive import (
    AUTHORITATIVE_ARCHIVE_TABLES,
    ArchiveFileEntry,
    ArchiveIntegrityError,
    ArchivePostImportChecks,
    ArchiveRestoreResult,
    BulkCopyStats,
    DomainPackCatalog,
    EnterpriseArchiveManifest,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.store import health_queries, readonly
from pgcompany.store._archive_parquet import iter_parquet_table_rows
from pgcompany.store._archive_verify import (
    build_reservation_id_map,
    check_alembic_compatibility,
    check_domain_pack_compatibility,
    remap_company_row,
    resolve_installed_pack_versions,
)
from pgcompany.store._archive_verify import (
    iter_remapped_rows as _iter_remapped_rows,
)
from pgcompany.store._archive_verify import (
    verify_enterprise_archive as verify_enterprise_archive,
)
from pgcompany.store.bulk_copy import (
    copy_entity_versions_binary,
    copy_table_binary,
    rebuild_bm25_search_chunks_binary,
    upsert_blob_objects_binary,
)
from pgcompany.store.cas import LocalCASStore

ExistingCompanyPolicy = Literal["skip", "error"]
ObserveSmokeCallback = Callable[[psycopg.Connection[Any], UUID, str, int, datetime], Any]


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
    # Check 1: commit_seq, sim_clock & exact row counts across all company-scoped tables
    cur.execute(
        "SELECT current_commit_seq, sim_clock FROM companies WHERE company_id = %s",
        (company_id,),
    )
    c_row = cur.fetchone()
    commit_seq_ok = c_row is not None and int(c_row[0]) == manifest.final_snapshot_seq
    sim_clock_ok = (
        c_row is not None
        and isinstance(c_row[1], datetime)
        and abs((c_row[1].astimezone(UTC) - manifest.sim_clock_utc).total_seconds()) <= 1e-6
    )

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
        if declared is None or cnt != declared:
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
        if (
            declared_sc is None
            or sc_cnt != declared_sc
            or (sc_cnt != manifest.embedding_sidecar.chunk_count)
        ):
            row_counts_ok = False

    # Check 2: WITH RECURSIVE reporting-tree acyclicity
    cycle_actors, _active_int = health_queries.fetch_s1_reporting_tree_cycles(
        cur, company_id=company_id
    )
    reporting_tree_acyclic = cycle_actors == 0

    # Check 3: Zero dangling CAS binary_sha256 & zero dangling obligation owner/source refs
    dangling_blobs, _bin_cnt, dangling_obs, _tot_obs = (
        health_queries.fetch_s4_cas_and_obligation_integrity(cur, company_id=company_id)
    )
    cas_zero_dangling = dangling_blobs == 0
    obligations_zero_dangling = dangling_obs == 0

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
        sim_clock_ok=sim_clock_ok,
        reporting_tree_acyclic=reporting_tree_acyclic,
        cas_zero_dangling=cas_zero_dangling,
        obligations_zero_dangling=obligations_zero_dangling,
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
    registry: DomainPackCatalog | None = None,
    installed_pack_versions: Mapping[str, str] | None = None,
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
    observe_smoke_fn: ObserveSmokeCallback | None = None,
) -> ArchiveRestoreResult:
    """Restore a ``Plan 13`` Enterprise Archive atomically into PostgreSQL 17 via ``COPY BINARY``.

    Follows the 6-step deterministic pipeline:
    0–1. Fail-closed directory/script/symlink scan + ``manifest_sha256`` + per-file SHA-256.
    2. ``alembic_version`` + ``DomainPack`` + ``pack_manifest_sha256`` + existing-company gate.
    3. ``initializing`` transient isolation + topological ``COPY BINARY`` (triggers stay ON;
       remaps reservation UUIDs across ``resource_reservations``, ``entity_versions.metadata_json``,
       and ``sim_event_queue.payload_json`` with canonical ``content_sha256`` recomputation).
    4. Optional 384d ``search_chunks`` sidecar ``COPY BINARY`` or deterministic BM25 rebuild.
    5. Deduplicated local CAS hydration (strictly after DB commit).
    6. Deterministic post-import checks -> atomic switch to terminal ``lifecycle_state``
       + live ``READ ONLY`` smoke verification.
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
    pack_versions = resolve_installed_pack_versions(
        registry=registry, installed_pack_versions=installed_pack_versions
    )
    check_domain_pack_compatibility(
        manifest,
        pack_versions=pack_versions,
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
    res_id_map: dict[str, str] = (
        build_reservation_id_map(
            resolved_root,
            source_company_id=manifest.company_id,
            target_company_id=eff_company_id,
        )
        if remapped
        else {}
    )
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
        check_alembic_compatibility(cur, archive_revision=manifest.alembic_revision)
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

        comp_row_ready = remap_company_row(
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

                def _checked_blobs(
                    src: Iterable[tuple[Any, ...]] = raw_stream,
                ) -> Iterator[tuple[Any, ...]]:
                    for brow in src:
                        if manifest.cas_pack.included:
                            bsha = str(brow[0]).strip().lower()
                            exp_cas = f"cas/blobs/{bsha[:2]}/{bsha[2:4]}/{bsha}"
                            if exp_cas not in file_index:
                                raise ArchiveIntegrityError(
                                    f"blob_objects references {bsha} missing from cas/blobs/ pack"
                                )
                        yield brow

                b_stats, _ins, _ded = upsert_blob_objects_binary(cur, _checked_blobs())
                copy_stats.append(b_stats)
            elif tbl == "entity_versions":
                remapped_ev = _iter_remapped_rows(
                    tbl,
                    raw_stream,
                    source_company_id=manifest.company_id,
                    target_company_id=eff_company_id,
                    remapped=remapped,
                    res_id_map=res_id_map,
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
                    res_id_map=res_id_map,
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
        has_sidecar = load_embeddings and manifest.embedding_sidecar.included
        if has_sidecar:
            if "embeddings/search_chunks_384d.parquet" not in file_index:
                raise ArchiveIntegrityError(
                    "manifest.embedding_sidecar.included=True but "
                    "embeddings/search_chunks_384d.parquet is absent"
                )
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

        # Step 6a: Run all post-import checks BEFORE flipping lifecycle_state -> terminal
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

    # Step 6b: Live READ ONLY smoke verification once outer connection is IDLE
    if (
        smoke_actor is not None
        and conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
    ):
        if observe_smoke_fn is not None:
            observe_smoke_fn(
                conn,
                eff_company_id,
                smoke_actor,
                manifest.final_snapshot_seq,
                manifest.sim_clock_utc,
            )
        else:
            with conn.transaction(), conn.cursor() as rcur:
                rcur.execute("SET LOCAL TRANSACTION READ ONLY")
                frontier = readonly.fetch_company_frontier_state(
                    rcur, company_id=eff_company_id, as_of=manifest.sim_clock_utc
                )
                if frontier is None:
                    raise ArchiveIntegrityError(
                        f"Post-commit smoke check failed: company {eff_company_id} not visible"
                    )
                toks = readonly.fetch_live_principal_tokens(
                    rcur, company_id=eff_company_id, principal_id=smoke_actor
                )
                readonly.query_visible_entity_rows(
                    rcur,
                    company_id=eff_company_id,
                    principal_tokens=toks,
                    snapshot_seq=manifest.final_snapshot_seq,
                    as_of=manifest.sim_clock_utc,
                    limit=5,
                    use_live_fast_path=True,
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
