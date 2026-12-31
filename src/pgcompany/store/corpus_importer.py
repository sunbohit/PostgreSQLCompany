"""Globally deduplicated, ``SKIP LOCKED`` resumable external corpus import pipeline (TC-25).

Strict honesty & durability invariants:
1. **Zero new DDL**: uses existing ``jobs`` (``FOR UPDATE SKIP LOCKED``), ``blob_objects``,
   ``parsed_artifact_cache``, ``entity_versions``, ``events``, ``search_chunks``,
   ``company_index_watermarks``, and ``company_snapshots``.
2. **Global SHA-256 deduplication**: pre-scans input files, batch-queries ``blob_objects`` &
   ``parsed_artifact_cache``, and skips upload & parsing (exact ``0`` parser calls) on hits.
3. **Crash-resumable with zero dangling entities**:
   - Phase 1 (prepare) creates the company in ``initializing`` and queues only cache-miss
     files as ``jobs(job_kind='corpus_parse_file')``.
   - Phase 2 (workers) parses files outside DB transactions (via ``IsolatedParserSandbox`` or
     injected ``DocumentParserPlugin``), committing ``blob_objects`` + ``parsed_artifact_cache``
     + ``jobs(status='completed')`` per file. Hard-killing a worker mid-import leaves ZERO
     ``entity_versions`` (zero dangling entities) while completed files stay durably cached.
   - Phase 3 (finalize) materializes all entities atomically via ``COPY BINARY`` with
     ``origin_kind='import'``, ``never_ticked=True``, and ``(source_system, source_id) ->
     entity_id`` mapping before switching ``companies.lifecycle_state = 'finished'``.
4. **Fail-closed security**: rejects symlinks, ``../`` traversal, path escapes, and any
   executable/script file (e.g. ``setup.py``, ``*.sh``, ``*.bat``) anywhere in the corpus dir.
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from pgcompany.contracts.archive import (
    ArchiveIntegrityError,
    ArchiveSecurityError,
    CorpusImportResult,
    DocumentParserPlugin,
    ExternalCorpusFileSpec,
    ParsedDocumentResult,
    validate_safe_relative_path,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.verification import SplitTag
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_actor_acl
from pgcompany.store._archive_parquet import compute_file_sha256_and_size
from pgcompany.store._parser_sandbox import BuiltinTextDocumentParser, IsolatedParserSandbox
from pgcompany.store.bulk_copy import (
    copy_entity_versions_binary,
    copy_table_binary,
    rebuild_bm25_search_chunks_binary,
)
from pgcompany.store.cas import LocalCASStore

CORPUS_PARSE_JOB_KIND: str = "corpus_parse_file"


@dataclass(frozen=True)
class ScannedCorpusItem:
    spec: ExternalCorpusFileSpec
    norm_rel_path: str
    entity_id: str
    binary_sha256: str
    byte_size: int
    job_id: UUID


@dataclass(frozen=True)
class PrepareCorpusSummary:
    company_id: UUID
    parser_version: str
    items: tuple[ScannedCorpusItem, ...]
    cache_hits: int
    queued_for_parse: int
    blobs_uploaded: int
    blobs_deduped: int


@dataclass(frozen=True)
class WorkerParseBatchSummary:
    claimed: int
    completed: int
    cache_hits_during_worker: int
    parser_invocations: int
    blobs_uploaded: int
    blobs_deduped: int


def _scan_corpus_dir_fail_closed(
    corpus_root: Path,
    files: Sequence[ExternalCorpusFileSpec],
    *,
    company_id: UUID,
) -> tuple[ScannedCorpusItem, ...]:
    if not corpus_root.exists():
        raise ArchiveIntegrityError(f"Corpus directory does not exist: {corpus_root}")
    if corpus_root.is_symlink() or not corpus_root.is_dir():
        raise ArchiveSecurityError(
            f"Corpus root must be a real directory (symlinks forbidden): {corpus_root}"
        )
    resolved_root = corpus_root.resolve()

    # Walk ENTIRE corpus tree fail-closed so hidden/undeclared scripts (setup.py, *.sh, symlinks)
    # are caught even when omitted from the manifest list.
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
        job_id = uuid.uuid5(company_id, f"corpus-parse:{norm_rel}")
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


def prepare_corpus_import(
    conn: psycopg.Connection[Any],
    *,
    corpus_dir: str | Path,
    files: Sequence[ExternalCorpusFileSpec],
    org_name: str,
    cas_store: LocalCASStore,
    parser_version: str,
    domain_pack: str = "knowledge_collab",
    domain_pack_ver: str = "0.1.0",
    split_tag: SplitTag = "eval_holdout",
    company_id: UUID | None = None,
    import_clock: datetime | None = None,
) -> PrepareCorpusSummary:
    """Phase 1: Fail-closed scan, global SHA-256 dedup pre-check, & ``jobs`` enqueue."""
    if not files:
        raise ValueError("prepare_corpus_import() requires at least one ExternalCorpusFileSpec")
    if import_clock is not None and import_clock.tzinfo is None:
        raise ValueError("import_clock must be timezone-aware")

    eff_cid = company_id if company_id is not None else uuid.uuid4()
    resolved_root = Path(corpus_dir).resolve()
    items = _scan_corpus_dir_fail_closed(resolved_root, files, company_id=eff_cid)

    # Honest clock: never shift dates; derive default sim_clock from max file timestamp or UTC now
    file_times = [
        dt.astimezone(UTC)
        for it in items
        for dt in (it.spec.occurred_at, it.spec.available_at)
        if dt is not None
    ]
    eff_clock = (
        import_clock.astimezone(UTC)
        if import_clock is not None
        else (max(file_times) if file_times else datetime.now(UTC))
    )

    all_shas = sorted({it.binary_sha256 for it in items})
    source_id_map = {f"{it.spec.source_system}:{it.spec.source_id}": it.entity_id for it in items}
    actor_ids = sorted({it.spec.actor_id for it in items})

    blobs_uploaded = 0
    blobs_deduped = 0
    cache_hits = 0
    queued = 0

    with conn.transaction(), conn.cursor() as cur:
        # Batch global dedup lookup against blob_objects and parsed_artifact_cache
        cur.execute(
            "SELECT binary_sha256 FROM blob_objects WHERE binary_sha256 = ANY(%s)",
            (all_shas,),
        )
        existing_blobs = {str(r[0]).strip() for r in cur.fetchall()}

        cur.execute(
            """
            SELECT binary_sha256
              FROM parsed_artifact_cache
             WHERE parser_version = %s
               AND binary_sha256 = ANY(%s)
            """,
            (parser_version, all_shas),
        )
        cached_parses = {str(r[0]).strip() for r in cur.fetchall()}

        # Refuse mutating an already-finalized or running company on accidental company_id reuse
        cur.execute(
            "SELECT lifecycle_state FROM companies WHERE company_id = %s FOR UPDATE",
            (eff_cid,),
        )
        ex_comp = cur.fetchone()
        if ex_comp is not None and str(ex_comp[0]) != "initializing":
            raise ArchiveIntegrityError(
                f"Cannot prepare corpus import into company {eff_cid} "
                f"with lifecycle_state={ex_comp[0]!r} (expected new or 'initializing')"
            )

        # Create/resume target company in isolated 'initializing' state (idempotent on retry)
        cur.execute(
            """
            INSERT INTO companies (
                company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                current_epoch, current_commit_seq, next_event_seq, sim_clock, horizon_end,
                schema_version, policy_version, config_json
            ) VALUES (
                %s, %s, %s, %s, 'initializing',
                1, 0, 0, %s, %s,
                'v1', 'v1', %s
            )
            ON CONFLICT (company_id) DO NOTHING
            """,
            (
                eff_cid,
                org_name,
                domain_pack,
                domain_pack_ver,
                eff_clock,
                eff_clock + timedelta(days=1),
                Jsonb(
                    {
                        "never_ticked": True,
                        "import_origin": "external_corpus",
                        "split_tag": split_tag,
                        "source_id_map": source_id_map,
                    }
                ),
            ),
        )
        cur.execute(
            """
            INSERT INTO acl_token_dict (company_id, token_id, token_kind, token_key)
            VALUES (%s, %s, 'internal', '@internal')
            ON CONFLICT (company_id, token_id) DO NOTHING
            """,
            (eff_cid, INTERNAL_TOKEN_ID),
        )
        for aid in actor_ids:
            cur.execute(
                """
                INSERT INTO actors (
                    company_id, actor_id, actor_kind, display_name, role_title, is_active
                ) VALUES (%s, %s, 'internal', %s, 'Imported Corpus Owner', TRUE)
                ON CONFLICT (company_id, actor_id) DO NOTHING
                """,
                (eff_cid, aid, aid),
            )
            register_actor_acl(
                cur,
                company_id=eff_cid,
                actor_id=aid,
                actor_kind="internal",
                policy_seq=0,
            )

        # Register CAS refs for cache-hit items (0 parser jobs!) & enqueue misses in `jobs`
        for it in items:
            params_obj = Jsonb(
                {
                    "rel_path": it.norm_rel_path,
                    "binary_sha256": it.binary_sha256,
                    "mime_type": it.spec.mime_type,
                    "parser_version": parser_version,
                }
            )
            wscope = f"corpus:{eff_cid}:{it.norm_rel_path}"
            is_hit = it.binary_sha256 in cached_parses
            cur.execute(
                """
                INSERT INTO jobs (
                    job_id, company_id, owner_id, queue_lane, job_kind, write_scope,
                    priority, status, checkpoint_json, params_json
                ) VALUES (%s, %s, 'corpus_importer', 'batch', %s, %s, 50, %s, %s, %s)
                ON CONFLICT (job_id) DO NOTHING
                """,
                (
                    it.job_id,
                    eff_cid,
                    CORPUS_PARSE_JOB_KIND,
                    wscope,
                    "completed" if is_hit else "queued",
                    Jsonb({"binary_sha256": it.binary_sha256, "cache_hit": True})
                    if is_hit
                    else Jsonb({}),
                    params_obj,
                ),
            )
            if cur.rowcount != 1:
                continue
            if not is_hit:
                queued += 1
                continue
            cache_hits += 1
            if it.binary_sha256 in existing_blobs:
                blobs_deduped += 1
                cur.execute(
                    "UPDATE blob_objects SET ref_count = ref_count + 1 WHERE binary_sha256 = %s",
                    (it.binary_sha256,),
                )
            else:
                raw_bytes = (resolved_root / it.norm_rel_path).read_bytes()
                digest, _p, existed_disk = cas_store.put_bytes_local(raw_bytes)
                if existed_disk:
                    blobs_deduped += 1
                else:
                    blobs_uploaded += 1
                existing_blobs.add(digest)
                cur.execute(
                    """
                    INSERT INTO blob_objects (
                        binary_sha256, byte_size, mime_type, storage_uri, ref_count
                    ) VALUES (%s, %s, %s, %s, 1)
                    ON CONFLICT (binary_sha256)
                    DO UPDATE SET ref_count = blob_objects.ref_count + 1
                    """,
                    (
                        digest,
                        len(raw_bytes),
                        it.spec.mime_type,
                        f"cas://{cas_store.relative_blob_path(digest)}",
                    ),
                )

    return PrepareCorpusSummary(
        company_id=eff_cid,
        parser_version=parser_version,
        items=items,
        cache_hits=cache_hits,
        queued_for_parse=queued,
        blobs_uploaded=blobs_uploaded,
        blobs_deduped=blobs_deduped,
    )


def run_corpus_parse_worker(
    conn: psycopg.Connection[Any],
    *,
    company_id: UUID,
    corpus_dir: str | Path,
    cas_store: LocalCASStore,
    parser: DocumentParserPlugin | IsolatedParserSandbox,
    worker_id: str,
    batch_size: int = 8,
    lease_timeout_seconds: float = 60.0,
    max_files_to_process: int | None = None,
) -> WorkerParseBatchSummary:
    """Phase 2: Claim ``jobs`` with ``FOR UPDATE SKIP LOCKED`` & parse OUTSIDE DB txn."""
    resolved_root = Path(corpus_dir).resolve()
    total_claimed = 0
    total_completed = 0
    worker_cache_hits = 0
    parser_calls = 0
    blobs_up = 0
    blobs_ded = 0

    while True:
        remaining = (
            max_files_to_process - total_completed if max_files_to_process is not None else None
        )
        if remaining is not None and remaining <= 0:
            break
        take = min(batch_size, remaining) if remaining is not None else batch_size

        # Short Phase-2A txn: claim next batch with FOR UPDATE SKIP LOCKED
        claimed_rows: list[tuple[UUID, dict[str, Any]]] = []
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                WITH picked AS (
                    SELECT job_id
                      FROM jobs
                     WHERE company_id = %s
                       AND job_kind = %s
                       AND (
                           status = 'queued'
                           OR (
                               status = 'running'
                               AND (
                                   heartbeat_at IS NULL
                                   OR heartbeat_at <= now() - (%s * INTERVAL '1 second')
                               )
                           )
                       )
                     ORDER BY priority DESC, created_at ASC, job_id ASC
                     LIMIT %s
                       FOR UPDATE SKIP LOCKED
                )
                UPDATE jobs j
                   SET status = 'running',
                       worker_id = %s,
                       heartbeat_at = now(),
                       updated_at = now()
                  FROM picked p
                 WHERE j.job_id = p.job_id
                RETURNING j.job_id, j.params_json
                """,
                (company_id, CORPUS_PARSE_JOB_KIND, float(lease_timeout_seconds), take, worker_id),
            )
            claimed_rows = [(r[0], dict(r[1])) for r in cur.fetchall()]

        if not claimed_rows:
            break
        total_claimed += len(claimed_rows)

        # Phase-2B: parse strictly OUTSIDE any DB transaction (Zero-DB-During-Parse!)
        for job_id, params in claimed_rows:
            rel_path = validate_safe_relative_path(str(params["rel_path"]), forbid_scripts=True)
            sha = str(params["binary_sha256"]).strip().lower()
            mime = str(params.get("mime_type", "application/octet-stream"))
            p_ver = str(params["parser_version"])
            full_path = (resolved_root / rel_path).resolve()
            if not full_path.is_relative_to(resolved_root):
                raise ArchiveSecurityError(f"Path escape in job {job_id}: {rel_path!r}")

            # Re-check global parsed_artifact_cache first in case another worker just parsed sha
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT 1 FROM parsed_artifact_cache
                     WHERE binary_sha256 = %s AND parser_version = %s
                    """,
                    (sha, p_ver),
                )
                already_cached = cur.fetchone() is not None

            parsed: ParsedDocumentResult | None = None
            raw_bytes = full_path.read_bytes()
            actual_sha, _ = compute_file_sha256_and_size(full_path)
            if actual_sha != sha:
                raise ArchiveIntegrityError(
                    f"Corpus file {rel_path!r} changed mid-import: {actual_sha} != {sha}"
                )

            if already_cached:
                worker_cache_hits += 1
            else:
                parsed = parser.parse_bytes(raw_bytes, mime_type=mime, filename=Path(rel_path).name)
                parser_calls += 1

            # Persist immutable CAS file atomically on disk (deduplicates automatically)
            _d, _p, existed_disk = cas_store.put_bytes_local(raw_bytes)
            if existed_disk:
                blobs_ded += 1
            else:
                blobs_up += 1
            storage_uri = f"cas://{cas_store.relative_blob_path(sha)}"

            # Short Phase-2C ACID commit: blob_objects + parsed_artifact_cache + job completed
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO blob_objects (
                        binary_sha256, byte_size, mime_type, storage_uri, ref_count
                    ) VALUES (%s, %s, %s, %s, 1)
                    ON CONFLICT (binary_sha256)
                    DO UPDATE SET ref_count = blob_objects.ref_count + 1
                    """,
                    (sha, len(raw_bytes), mime, storage_uri),
                )
                if parsed is not None:
                    cur.execute(
                        """
                        INSERT INTO parsed_artifact_cache (
                            binary_sha256, parser_version, extracted_text,
                            page_count, page_offsets
                        ) VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (binary_sha256, parser_version) DO NOTHING
                        """,
                        (
                            sha,
                            p_ver,
                            parsed.extracted_text,
                            parsed.page_count,
                            Jsonb([dict(po) for po in parsed.page_offsets]),
                        ),
                    )
                cur.execute(
                    """
                    UPDATE jobs
                       SET status = 'completed',
                           checkpoint_json = %s,
                           updated_at = now()
                     WHERE job_id = %s
                       AND worker_id = %s
                    """,
                    (
                        Jsonb({"binary_sha256": sha, "cache_hit": already_cached}),
                        job_id,
                        worker_id,
                    ),
                )
            total_completed += 1

    return WorkerParseBatchSummary(
        claimed=total_claimed,
        completed=total_completed,
        cache_hits_during_worker=worker_cache_hits,
        parser_invocations=parser_calls,
        blobs_uploaded=blobs_up,
        blobs_deduped=blobs_ded,
    )


def finalize_corpus_import(
    conn: psycopg.Connection[Any],
    *,
    prepared: PrepareCorpusSummary,
) -> tuple[int, dict[str, str]]:
    """Phase 3: Atomically materialize ``entity_versions`` (``origin_kind='import'``) & BM25."""
    cid = prepared.company_id
    source_id_map = {
        f"{it.spec.source_system}:{it.spec.source_id}": it.entity_id for it in prepared.items
    }

    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            SELECT lifecycle_state, sim_clock
              FROM companies
             WHERE company_id = %s
               FOR UPDATE
            """,
            (cid,),
        )
        comp = cur.fetchone()
        if comp is None:
            raise ArchiveIntegrityError(f"Prepared company {cid} does not exist")
        if str(comp[0]) == "finished":
            cur.execute(
                "SELECT COUNT(*)::int FROM entity_versions WHERE company_id = %s",
                (cid,),
            )
            cnt_row = cur.fetchone()
            return (int(cnt_row[0]) if cnt_row is not None else 0), source_id_map
        sim_clock: datetime = comp[1]

        cur.execute(
            """
            SELECT COUNT(*) FILTER (WHERE status <> 'completed')::int,
                   COUNT(*)::int
              FROM jobs
             WHERE company_id = %s
               AND job_kind = %s
            """,
            (cid, CORPUS_PARSE_JOB_KIND),
        )
        j_row = cur.fetchone()
        incomplete = int(j_row[0]) if j_row is not None else 0
        if incomplete > 0:
            raise ArchiveIntegrityError(
                f"Cannot finalize corpus import for {cid}: {incomplete} parse jobs still incomplete"
            )

        all_shas = sorted({it.binary_sha256 for it in prepared.items})
        cur.execute(
            """
            SELECT binary_sha256, extracted_text, page_count
              FROM parsed_artifact_cache
             WHERE parser_version = %s
               AND binary_sha256 = ANY(%s)
            """,
            (prepared.parser_version, all_shas),
        )
        parsed_map: dict[str, tuple[str, int | None]] = {
            str(r[0]).strip(): (str(r[1]), int(r[2]) if r[2] is not None else None)
            for r in cur.fetchall()
        }
        missing_shas = [s for s in all_shas if s not in parsed_map]
        if missing_shas:
            raise ArchiveIntegrityError(
                f"Missing parsed_artifact_cache entries before finalize: {missing_shas[:5]}"
            )

        # Build entity_versions in strict (entity_id ASC, version=1) order with origin_kind='import'
        ev_rows: list[tuple[Any, ...]] = []
        event_rows: list[tuple[Any, ...]] = []
        seq = 0
        for it in prepared.items:
            seq += 1
            body_text, page_count = parsed_map[it.binary_sha256]
            occ = (it.spec.occurred_at or sim_clock).astimezone(UTC)
            avail = (it.spec.available_at or occ).astimezone(UTC)
            title = it.spec.title or Path(it.norm_rel_path).name
            meta = {
                **it.spec.metadata,
                "source_system": it.spec.source_system,
                "source_id": it.spec.source_id,
                "rel_path": it.norm_rel_path,
                "parser_version": prepared.parser_version,
                "page_count": page_count,
                "never_ticked": True,
            }
            content_sha = canonical_sha256(
                {
                    "entity_type": it.spec.entity_type,
                    "parent_entity_id": None,
                    "title": title,
                    "body_text": body_text,
                    "metadata": meta,
                    "binary_sha256": it.binary_sha256,
                    "is_deleted": False,
                }
            )
            cmd_id = f"import:{it.entity_id}:v1"
            ev_rows.append(
                (
                    cid,
                    it.entity_id,
                    1,
                    it.spec.entity_type,
                    None,
                    seq,
                    occ,
                    avail,
                    None,
                    None,
                    None,
                    [INTERNAL_TOKEN_ID],
                    "import",
                    it.spec.actor_id,
                    "internal",
                    title,
                    body_text,
                    meta,
                    it.binary_sha256,
                    content_sha,
                    cmd_id,
                    False,
                )
            )
            event_rows.append(
                (
                    cid,
                    seq,
                    0,
                    "corpus_entity_imported",
                    cmd_id,
                    it.spec.actor_id,
                    seq - 1,
                    "import",
                    [it.entity_id],
                    {
                        "source_system": it.spec.source_system,
                        "source_id": it.spec.source_id,
                        "binary_sha256": it.binary_sha256,
                    },
                    occ,
                    datetime.now(UTC),
                )
            )

        copy_entity_versions_binary(cur, ev_rows, validate_monotonic=True)
        copy_table_binary(cur, "events", event_rows)
        rebuild_bm25_search_chunks_binary(cur, company_id=cid, bm25_seq=seq)

        cur.execute(
            """
            INSERT INTO company_snapshots (
                snapshot_id, company_id, snapshot_kind, snapshot_seq, sim_clock
            ) VALUES (%s, %s, 'tick_0', %s, %s)
            """,
            (uuid.uuid5(cid, "snapshot:tick_0"), cid, seq, sim_clock),
        )
        cur.execute(
            """
            UPDATE companies
               SET current_commit_seq = %s,
                   lifecycle_state = 'finished',
                   updated_at = now()
             WHERE company_id = %s
            """,
            (seq, cid),
        )
    return len(ev_rows), source_id_map


def import_external_corpus(
    conn: psycopg.Connection[Any],
    *,
    corpus_dir: str | Path,
    files: Sequence[ExternalCorpusFileSpec],
    org_name: str,
    cas_store: LocalCASStore,
    parser: DocumentParserPlugin | IsolatedParserSandbox | None = None,
    domain_pack: str = "knowledge_collab",
    domain_pack_ver: str = "0.1.0",
    split_tag: SplitTag = "eval_holdout",
    company_id: UUID | None = None,
    import_clock: datetime | None = None,
    worker_id: str = "corpus-worker-0",
    batch_size: int = 8,
    lease_timeout_seconds: float = 60.0,
) -> CorpusImportResult:
    """End-to-end resumable external corpus import (Prepare -> SKIP LOCKED Parse -> Finalize)."""
    t0 = time.perf_counter()
    eff_parser: DocumentParserPlugin | IsolatedParserSandbox = (
        parser if parser is not None else BuiltinTextDocumentParser()
    )
    prepared = prepare_corpus_import(
        conn,
        corpus_dir=corpus_dir,
        files=files,
        org_name=org_name,
        cas_store=cas_store,
        parser_version=eff_parser.parser_version,
        domain_pack=domain_pack,
        domain_pack_ver=domain_pack_ver,
        split_tag=split_tag,
        company_id=company_id,
        import_clock=import_clock,
    )
    worker_res = run_corpus_parse_worker(
        conn,
        company_id=prepared.company_id,
        corpus_dir=corpus_dir,
        cas_store=cas_store,
        parser=eff_parser,
        worker_id=worker_id,
        batch_size=batch_size,
        lease_timeout_seconds=lease_timeout_seconds,
    )
    imported_cnt, source_map = finalize_corpus_import(conn, prepared=prepared)
    return CorpusImportResult(
        company_id=prepared.company_id,
        total_files=len(prepared.items),
        blobs_uploaded=prepared.blobs_uploaded + worker_res.blobs_uploaded,
        blobs_deduped=prepared.blobs_deduped + worker_res.blobs_deduped,
        cache_hits=prepared.cache_hits + worker_res.cache_hits_during_worker,
        freshly_parsed=worker_res.parser_invocations,
        parser_invocations=worker_res.parser_invocations,
        entities_imported=imported_cnt,
        source_id_map=source_map,
        never_ticked=True,
        elapsed_seconds=time.perf_counter() - t0,
    )


__all__ = [
    "CORPUS_PARSE_JOB_KIND",
    "PrepareCorpusSummary",
    "ScannedCorpusItem",
    "WorkerParseBatchSummary",
    "finalize_corpus_import",
    "import_external_corpus",
    "prepare_corpus_import",
    "run_corpus_parse_worker",
]
