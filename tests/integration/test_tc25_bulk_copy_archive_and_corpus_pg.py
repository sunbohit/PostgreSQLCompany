"""Live PostgreSQL 17 integration acceptance tests for TC-25 (all 5 criteria + compat gates)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest

from pgcompany.contracts.archive import (
    ArchiveCompatibilityError,
    ArchiveIntegrityError,
    ArchiveSecurityError,
    BulkCopyMonotonicityError,
    ExternalCorpusFileSpec,
    ParsedDocumentResult,
)
from pgcompany.contracts.bootstrap import ContinuationDelta, ContinuationSpec
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.domains import build_default_registry
from pgcompany.env_adapters._pg_task_extractor import extract_rl_tasks_from_company
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.simulation._continuation import continue_company
from pgcompany.simulation.facade import create_company
from pgcompany.simulation.observe import observe
from pgcompany.store._archive_parquet import dump_company_to_archive_dir
from pgcompany.store._parser_sandbox import IsolatedParserSandbox
from pgcompany.store.archive_importer import restore_enterprise_archive
from pgcompany.store.bulk_copy import copy_entity_versions_binary
from pgcompany.store.cas import LocalCASStore
from pgcompany.store.corpus_importer import (
    CORPUS_PARSE_JOB_KIND,
    import_external_corpus,
    prepare_corpus_import,
)
from pgcompany.store.snapshot_fork import create_logical_snapshot

pytestmark = pytest.mark.pg_integration


class _CountingTextParser:
    """Test DocumentParserPlugin counting exact parse_bytes() invocations."""

    def __init__(self, version: str = "counting-test-v1") -> None:
        self._ver = version
        self.calls: list[str] = []

    @property
    def parser_version(self) -> str:
        return self._ver

    @property
    def supported_mime_types(self) -> frozenset[str]:
        return frozenset({"text/plain", "text/markdown", "application/octet-stream"})

    def parse_bytes(
        self,
        data: bytes,
        *,
        mime_type: str,
        filename: str,
    ) -> ParsedDocumentResult:
        self.calls.append(filename)
        text = data.decode("utf-8", errors="replace")
        return ParsedDocumentResult(
            extracted_text=text,
            page_count=1,
            page_offsets=({"page": 1, "char_start": 0, "char_end": len(text)},),
            parser_version=self._ver,
        )


def _purge_blobs_and_cache(
    db_cfg: DatabaseConfig,
    shas: set[str],
    parser_versions: set[str],
) -> None:
    if not shas:
        return
    with (
        psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
        dconn.cursor() as dcur,
    ):
        for pv in parser_versions:
            dcur.execute(
                "DELETE FROM parsed_artifact_cache "
                "WHERE parser_version = %s AND binary_sha256 = ANY(%s)",
                (pv, list(shas)),
            )
        dcur.execute("DELETE FROM blob_objects WHERE binary_sha256 = ANY(%s)", (list(shas),))


def test_tc25_c1_bulk_copy_10k_throughput_and_monotonic_guard_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Criterion 1: 10,000 entity_versions COPY BINARY > 20,000 rows/s + out-of-order blocked."""
    cid = uuid.uuid4()
    now = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    sha = hashlib.sha256(b"bulk-copy-bench-body").hexdigest()
    rows = [
        (
            cid,
            f"doc:bulk_{i:05d}",
            1,
            "document",
            None,
            i + 1,
            now,
            now,
            None,
            None,
            None,
            [1],
            "import",
            "actor:emp_00",
            "internal",
            f"Bulk Doc {i}",
            f"Substantive document body #{i} verifying COPY BINARY throughput.",
            {"idx": i},
            None,
            sha,
            f"cmd:bulk_{i:05d}",
            False,
        )
        for i in range(10_000)
    ]

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO companies (
                        company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                        current_epoch, sim_clock, horizon_end, schema_version,
                        policy_version, config_json
                    ) VALUES (
                        %s, 'Bulk Bench Org', 'knowledge_collab', '0.1.0', 'initializing',
                        1, %s, %s, 'v1', 'v1', '{}'::jsonb
                    )
                    """,
                    (cid, now, now + timedelta(days=7)),
                )
                stats = copy_entity_versions_binary(cur, rows, validate_monotonic=True)
                assert stats.rows_copied == 10_000
                assert stats.rows_per_second > 20_000.0, (
                    f"COPY BINARY too slow: {stats.rows_per_second:,.0f} rows/s (target > 20,000)"
                )

            # Out-of-order input blocked by streaming pre-validator
            bad_rows: list[tuple[object, ...]] = [
                (
                    cid,
                    "doc:out_of_order",
                    2,
                    "document",
                    None,
                    20_002,
                    now,
                    now,
                    None,
                    None,
                    None,
                    [1],
                    "import",
                    "actor:emp_00",
                    "internal",
                    "O",
                    "B",
                    {},
                    None,
                    sha,
                    "cmd:ooo_2",
                    False,
                ),
                (
                    cid,
                    "doc:out_of_order",
                    1,
                    "document",
                    None,
                    20_001,
                    now,
                    now,
                    None,
                    None,
                    None,
                    [1],
                    "import",
                    "actor:emp_00",
                    "internal",
                    "O",
                    "B",
                    {},
                    None,
                    sha,
                    "cmd:ooo_1",
                    False,
                ),
            ]
            with (
                conn.transaction(),
                conn.cursor() as cur,
                pytest.raises(BulkCopyMonotonicityError),
            ):
                copy_entity_versions_binary(cur, bad_rows, validate_monotonic=True)

            # Defense-in-depth: bypassing Python validator still hits PG monotonic trigger!
            with (
                conn.transaction(),
                conn.cursor() as cur,
                pytest.raises(psycopg.errors.RaiseException, match="missing predecessor version"),
            ):
                copy_entity_versions_binary(cur, bad_rows, validate_monotonic=False)
    finally:
        company_purger(cid)


def test_tc25_c2_plan13_archive_restore_remap_continue_and_rlvr_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Criterion 2: Plan 13 restore (--remap-company-id) -> observe + continue + RLVR extract."""
    reg = build_default_registry()
    created_companies: list[uuid.UUID] = []
    created_blobs: set[str] = set()
    src_cas = LocalCASStore(tmp_path / "src_cas")
    dst_cas_root = tmp_path / "dst_cas"
    archive_dir = tmp_path / "acme_archive"

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=6,
                external_actors=1,
                days=7,
                seed="tc25-c2-archive",
                split_tag="train",
                registry=reg,
            )
            src_cid = boot.company_id
            created_companies.append(src_cid)

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT actor_id FROM actors
                     WHERE company_id = %s AND actor_kind = 'internal' AND is_active = TRUE
                     ORDER BY actor_id ASC
                    """,
                    (src_cid,),
                )
                internals = [str(r[0]) for r in cur.fetchall()]
                cur.execute(
                    "SELECT sim_clock, current_epoch, current_commit_seq "
                    "FROM companies WHERE company_id = %s",
                    (src_cid,),
                )
                sim_clock, epoch, obs_seq = cur.fetchone()  # type: ignore[misc]

            # Persist a real CAS attachment blob
            pdf_bytes = b"%PDF-1.4 Q4 Meridian board financial summary payload"
            stored_blob = src_cas.put_bytes(conn, pdf_bytes, mime_type="application/pdf")
            conn.commit()
            created_blobs.add(stored_blob.binary_sha256)

            # Execute real multi-version doc + message + meeting reservation via execute_tool
            r1 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=src_cid,
                    command_id="tc25-doc-v1",
                    worker_epoch=int(epoch),
                    actor_id=internals[0],
                    observed_seq=int(obs_seq),
                    as_of=sim_clock + timedelta(minutes=10),
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:q4_budget_plan",
                        "title": "Q4 Budget Plan",
                        "body": "Initial Q4 budget draft cap is $120,000 for engineering staffing.",
                        "path": "/finance/q4_budget.md",
                        "visibility": "internal",
                        "binary_sha256": stored_blob.binary_sha256,
                    },
                ),
                registry=reg,
            )
            assert r1.status == "committed" and r1.commit_seq is not None
            obs_seq = r1.commit_seq

            r2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=src_cid,
                    command_id="tc25-doc-v2",
                    worker_epoch=int(epoch),
                    actor_id=internals[0],
                    observed_seq=int(obs_seq),
                    as_of=sim_clock + timedelta(minutes=45),
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:q4_budget_plan",
                        "title": "Q4 Budget Plan (Approved)",
                        "body": (
                            "Approved Q4 budget cap updated to $145,000 after executive review."
                        ),
                        "path": "/finance/q4_budget.md",
                        "expected_version": 1,
                        "visibility": "internal",
                        "binary_sha256": stored_blob.binary_sha256,
                    },
                ),
                registry=reg,
            )
            assert r2.status == "committed" and r2.commit_seq is not None
            obs_seq = r2.commit_seq

            r3 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=src_cid,
                    command_id="tc25-msg-1",
                    worker_epoch=int(epoch),
                    actor_id=internals[1],
                    observed_seq=int(obs_seq),
                    as_of=sim_clock + timedelta(hours=1),
                    tool_name="send_message",
                    arguments={
                        "recipients": [internals[0]],
                        "subject": "Budget cap confirmed",
                        "body": (
                            "Confirmed the Q4 budget cap of $145,000 is ready for client launch."
                        ),
                        "message_kind": "email",
                    },
                ),
                registry=reg,
            )
            assert r3.status == "committed" and r3.commit_seq is not None
            obs_seq = r3.commit_seq

            # Schedule a real meeting (creates resource_reservations with tstzrange + global PK!)
            # and record an actor_memory (float4 confidence) so ALL 19 table wire types round-trip!
            r4 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=src_cid,
                    command_id="tc25-mtg-1",
                    worker_epoch=int(epoch),
                    actor_id=internals[0],
                    observed_seq=int(obs_seq),
                    as_of=sim_clock + timedelta(hours=1, minutes=15),
                    tool_name="schedule_meeting",
                    arguments={
                        "meeting_id": "mtg:q4_budget_kickoff",
                        "title": "Q4 Budget Kickoff",
                        "attendees": [internals[0], internals[1]],
                        "start_at": (sim_clock + timedelta(hours=3)).isoformat(),
                        "end_at": (sim_clock + timedelta(hours=4)).isoformat(),
                        "room_id": "room:conf_a",
                    },
                ),
                registry=reg,
            )
            assert r4.status in ("committed", "scheduled") and r4.commit_seq is not None
            obs_seq = r4.commit_seq

            # Populate a real 384d HALFVEC embedding + actor_memory to test full wire round-trip
            vec_384 = "[" + ",".join(f"{((i % 7) - 3) * 0.1:.3f}" for i in range(384)) + "]"
            final_clock = sim_clock + timedelta(hours=2)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO actor_memories (
                        memory_id, company_id, actor_id, memory_kind, content_text,
                        confidence, observed_seq, observed_at, source_entity_refs
                    ) VALUES (%s, %s, %s, 'belief', 'Q4 cap approved at $145,000', 0.95, %s, %s, %s)
                    """,
                    (
                        uuid.uuid4(),
                        src_cid,
                        internals[0],
                        obs_seq,
                        final_clock,
                        ["doc:q4_budget_plan"],
                    ),
                )
                cur.execute(
                    "UPDATE search_chunks SET embedding = %s::halfvec(384) WHERE company_id = %s",
                    (vec_384, src_cid),
                )
                cur.execute(
                    """
                    UPDATE companies
                       SET sim_clock = %s,
                           lifecycle_state = 'finished'
                     WHERE company_id = %s
                    """,
                    (final_clock, src_cid),
                )
                cur.execute(
                    """
                    UPDATE company_index_watermarks
                       SET bm25_seq = %s, embed_seq = %s
                     WHERE company_id = %s
                    """,
                    (obs_seq, obs_seq, src_cid),
                )
            create_logical_snapshot(
                conn, company_id=src_cid, snapshot_kind="manual", sim_clock=final_clock
            )

            # Dump to Plan 13 Enterprise Archive
            pack_sha = hashlib.sha256(b"kc-pack-manifest-v0.1.0").hexdigest()
            manifest = dump_company_to_archive_dir(
                conn,
                company_id=src_cid,
                output_dir=archive_dir,
                company_slug="tc25-meridian-q1",
                include_embeddings=True,
                embedding_model_id="BAAI/bge-small-en-v1.5",
                cas_store=src_cas,
                pack_manifest_sha256=pack_sha,
            )
            # Confirm zero internal/eval tables leaked into archive
            listed = {f.path for f in manifest.files}
            assert "tables/control_interventions.parquet" not in listed
            assert "tables/action_ledger.parquet" not in listed
            assert "tables/task_cases.parquet" not in listed

            # 1) Restore Copy A with --remap-company-id + 384d embeddings + CAS hydration
            res_a = restore_enterprise_archive(
                conn,
                archive_dir,
                registry=reg,
                remap_company_id=True,
                load_embeddings=True,
                load_cas=True,
                cas_root=dst_cas_root,
                expected_manifest_sha256=manifest.manifest_sha256,
                expected_pack_manifest_sha256=pack_sha,
            )
            created_companies.append(res_a.company_id)
            assert res_a.remapped is True
            assert res_a.company_id != src_cid
            assert res_a.skipped_existing is False
            assert res_a.final_lifecycle_state == "finished"
            assert res_a.embeddings_mode == "sidecar_384d"
            assert res_a.cas_blobs_restored == 1
            assert res_a.cas_blobs_deduped == 0
            assert res_a.checks is not None and res_a.checks.all_passed

            # Verify HALFVEC(384) survived COPY BINARY round-trip
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*)::int FROM search_chunks "
                    "WHERE company_id = %s AND embedding IS NOT NULL",
                    (res_a.company_id,),
                )
                assert int(cur.fetchone()[0]) >= 3  # type: ignore[index]

            # Verify observe() on restored remapped company
            env_obs = observe(
                conn,
                company_id=res_a.company_id,
                principal_id=internals[0],
                snapshot_seq=res_a.snapshot_seq,
                as_of=final_clock,
            )
            obs_eids = {r.entity_id for r in env_obs.records}
            assert "doc:q4_budget_plan" in obs_eids
            q4_rec = next(r for r in env_obs.records if r.entity_id == "doc:q4_budget_plan")
            assert q4_rec.version == 2
            assert "$145,000" in q4_rec.body_text

            # Verify continue_company() directly on restored remapped company!
            cont_res = continue_company(
                conn,
                parent_company_id=res_a.company_id,
                continuation_spec=ContinuationSpec(
                    new_org_name="Q2 Continuation After Archive Restore",
                    start_time=final_clock + timedelta(hours=1),
                    horizon_end=final_clock + timedelta(days=5),
                    delta=ContinuationDelta(),
                ),
            )
            created_companies.append(cont_res.child_company_id)
            assert cont_res.child_company_id != res_a.company_id
            assert cont_res.from_snapshot_seq == res_a.snapshot_seq

            # Verify extract_rl_tasks_from_company() directly on restored remapped company!
            rl_batch = extract_rl_tasks_from_company(
                conn,
                res_a.company_id,
                max_tasks=6,
            )
            assert len(rl_batch.tasks) >= 1
            assert rl_batch.source_lifecycle_state == "finished"

            # 2) Restore Copy B with --remap-company-id + --no-embeddings (BM25 rebuild) + CAS dedup
            res_b = restore_enterprise_archive(
                conn,
                archive_dir,
                registry=reg,
                remap_company_id=True,
                load_embeddings=False,
                load_cas=True,
                cas_root=dst_cas_root,
            )
            created_companies.append(res_b.company_id)
            assert res_b.embeddings_mode == "rebuilt_bm25_only"
            assert res_b.cas_blobs_restored == 0
            assert res_b.cas_blobs_deduped == 1  # zero disk rewrite!
            assert res_b.checks is not None and res_b.checks.all_passed

            retriever = PgHybridRetriever(allow_cache_write=False)
            search_res = retriever.search(
                conn,
                RetrievalQuery(
                    company_id=res_b.company_id,
                    principal_id=internals[0],
                    query_text="Q4 budget cap 145,000",
                    snapshot_seq=res_b.snapshot_seq,
                    as_of=final_clock,
                    limit=5,
                ),
            )
            assert any(h.entity_id == "doc:q4_budget_plan" for h in search_res.hits)

            # 3) Existing-company idempotent skip vs error policy
            res_skip = restore_enterprise_archive(
                conn, archive_dir, registry=reg, remap_company_id=False, on_existing="skip"
            )
            assert res_skip.skipped_existing is True
            assert res_skip.company_id == src_cid
            with pytest.raises(ArchiveIntegrityError, match="already exists"):
                restore_enterprise_archive(
                    conn, archive_dir, registry=reg, remap_company_id=False, on_existing="error"
                )

            # 4) Compatibility gates: wrong pack_manifest_sha256, unknown alembic, unknown pack
            with pytest.raises(ArchiveCompatibilityError, match="pack_manifest_sha256"):
                restore_enterprise_archive(
                    conn,
                    archive_dir,
                    registry=reg,
                    remap_company_id=True,
                    expected_pack_manifest_sha256="f" * 64,
                )

            bad_rev_dir = tmp_path / "bad_rev_archive"
            bad_rev_dir.mkdir()
            for item in archive_dir.iterdir():
                if item.is_dir():
                    import shutil

                    shutil.copytree(item, bad_rev_dir / item.name)
                else:
                    (bad_rev_dir / item.name).write_bytes(item.read_bytes())
            m_bad_rev = manifest.model_copy(
                update={"alembic_revision": "9999_future_schema"}
            ).with_computed_sha256()
            (bad_rev_dir / "manifest.json").write_text(
                json.dumps(m_bad_rev.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            with pytest.raises(ArchiveCompatibilityError, match="alembic_revision"):
                restore_enterprise_archive(conn, bad_rev_dir, registry=reg, remap_company_id=True)

            m_bad_pack = manifest.model_copy(
                update={"domain_pack": "nonexistent_pack"}
            ).with_computed_sha256()
            (bad_rev_dir / "manifest.json").write_text(
                json.dumps(m_bad_pack.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            with pytest.raises(ArchiveCompatibilityError, match="domain_pack"):
                restore_enterprise_archive(conn, bad_rev_dir, registry=reg, remap_company_id=True)
    finally:
        for cid in reversed(created_companies):
            company_purger(cid)
        _purge_blobs_and_cache(db_cfg, created_blobs, set())


def test_tc25_c3_c4_corpus_dedup_30pct_zero_reparse_and_crash_resume_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Criteria 3 & 4: 30% duplicate files -> 0 re-parses; real hard-kill -> 0 dangling & resume."""
    cas_store = LocalCASStore(tmp_path / "shared_cas")
    created_companies: list[uuid.UUID] = []
    created_blobs: set[str] = set()
    parser_ver = "counting-test-v1"
    used_parser_vers: set[str] = {parser_ver, "builtin-text-v1"}
    t_base = datetime(2026, 8, 1, 9, 0, tzinfo=UTC)

    # Corpus 1: 10 unique files
    c1_dir = tmp_path / "corpus_1"
    c1_dir.mkdir()
    c1_specs: list[ExternalCorpusFileSpec] = []
    c1_payloads: list[bytes] = []
    for i in range(10):
        data = f"Corpus-1 unique enterprise handbook section #{i} (token={uuid.uuid4()})".encode()
        c1_payloads.append(data)
        created_blobs.add(hashlib.sha256(data).hexdigest())
        rel = f"docs/sec_{i:02d}.txt"
        (c1_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (c1_dir / rel).write_bytes(data)
        c1_specs.append(
            ExternalCorpusFileSpec(
                source_system="sharepoint",
                source_id=f"sp-doc-{i:02d}",
                rel_path=rel,
                title=f"Handbook Section {i}",
                occurred_at=t_base + timedelta(hours=i),
                available_at=t_base + timedelta(hours=i),
            )
        )

    # Corpus 2: 10 files where EXACTLY 3 (30%) are byte-identical duplicates of Corpus 1!
    c2_dir = tmp_path / "corpus_2"
    c2_dir.mkdir()
    c2_specs: list[ExternalCorpusFileSpec] = []
    for i in range(10):
        if i < 3:
            data = c1_payloads[i]  # exact 30% byte duplicate!
        else:
            data = f"Corpus-2 brand-new policy document #{i} (token={uuid.uuid4()})".encode()
            created_blobs.add(hashlib.sha256(data).hexdigest())
        rel = f"files/item_{i:02d}.txt"
        (c2_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (c2_dir / rel).write_bytes(data)
        c2_specs.append(
            ExternalCorpusFileSpec(
                source_system="gdrive",
                source_id=f"gd-file-{i:02d}",
                rel_path=rel,
                title=f"Policy Item {i}",
                occurred_at=t_base + timedelta(days=1, hours=i),
                available_at=t_base + timedelta(days=1, hours=i),
            )
        )

    # Corpus 3: 6 unique files for REAL mid-import subprocess hard-kill & resume test!
    c3_dir = tmp_path / "corpus_3"
    c3_dir.mkdir()
    c3_specs: list[ExternalCorpusFileSpec] = []
    for i in range(6):
        data = f"Corpus-3 crash-recovery contract file #{i} (token={uuid.uuid4()})".encode()
        created_blobs.add(hashlib.sha256(data).hexdigest())
        rel = f"contracts/ctr_{i:02d}.txt"
        (c3_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (c3_dir / rel).write_bytes(data)
        c3_specs.append(
            ExternalCorpusFileSpec(
                source_system="box",
                source_id=f"box-ctr-{i:02d}",
                rel_path=rel,
                title=f"Contract {i}",
                occurred_at=t_base + timedelta(days=2, hours=i),
                available_at=t_base + timedelta(days=2, hours=i),
            )
        )

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            # --- Import Corpus 1 ---
            p1 = _CountingTextParser(parser_ver)
            res1 = import_external_corpus(
                conn,
                corpus_dir=c1_dir,
                files=c1_specs,
                org_name="Imported Corpus Org 1",
                cas_store=cas_store,
                parser=p1,
            )
            created_companies.append(res1.company_id)
            assert res1.entities_imported == 10
            assert res1.parser_invocations == 10
            assert res1.cache_hits == 0
            assert res1.never_ticked is True
            assert len(res1.source_id_map) == 10

            # Verify honest origin_kind='import' & never_ticked persisted in PG
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT DISTINCT origin_kind FROM entity_versions WHERE company_id = %s",
                    (res1.company_id,),
                )
                assert [str(r[0]) for r in cur.fetchall()] == ["import"]
                cur.execute(
                    "SELECT config_json->>'never_ticked' FROM companies WHERE company_id = %s",
                    (res1.company_id,),
                )
                assert cur.fetchone()[0] == "true"  # type: ignore[index]

            # --- Criterion 3: Import Corpus 2 (30% duplicates) -> exact 0 duplicate parses! ---
            p2 = _CountingTextParser(parser_ver)
            res2 = import_external_corpus(
                conn,
                corpus_dir=c2_dir,
                files=c2_specs,
                org_name="Imported Corpus Org 2",
                cas_store=cas_store,
                parser=p2,
            )
            created_companies.append(res2.company_id)
            assert res2.entities_imported == 10
            assert res2.cache_hits == 3
            assert res2.parser_invocations == 7  # exact 0 parser calls on the 3 duplicate files!
            assert res2.blobs_deduped >= 3
            assert not any(fn in {"item_00.txt", "item_01.txt", "item_02.txt"} for fn in p2.calls)

            # --- Criterion 4: Real mid-import worker hard-kill + crash resume! ---
            c3_cid = uuid.uuid4()
            created_companies.append(c3_cid)
            with IsolatedParserSandbox() as sandbox_probe:
                sb_ver = sandbox_probe.parser_version
            prep3 = prepare_corpus_import(
                conn,
                corpus_dir=c3_dir,
                files=c3_specs,
                org_name="Crash Resume Org 3",
                cas_store=cas_store,
                parser_version=sb_ver,
                company_id=c3_cid,
            )
            assert prep3.queued_for_parse == 6

            # Spawn real external Python worker subprocess that completes 3 files then blocks,
            # then HARD-KILL it (proc.kill()) to simulate abrupt mid-import worker death!
            marker_file = tmp_path / "worker_3_done.flag"
            worker_script = (
                "import time, uuid, pathlib, psycopg\n"
                "from pgcompany.store.cas import LocalCASStore\n"
                "from pgcompany.store._parser_sandbox import IsolatedParserSandbox\n"
                "from pgcompany.store.corpus_importer import run_corpus_parse_worker\n"
                f"dsn = {db_cfg.pooled_dsn!r}\n"
                f"cid = uuid.UUID({str(c3_cid)!r})\n"
                f"cdir = {str(c3_dir)!r}\n"
                f"cas = LocalCASStore({str(cas_store.root)!r})\n"
                f"marker = pathlib.Path({str(marker_file)!r})\n"
                "with psycopg.connect(dsn, connect_timeout=10) as conn, "
                "IsolatedParserSandbox() as sb:\n"
                "    run_corpus_parse_worker(conn, company_id=cid, corpus_dir=cdir, "
                "cas_store=cas, parser=sb, worker_id='doomed-worker', "
                "batch_size=1, max_files_to_process=3)\n"
                "    marker.write_text('3', encoding='utf-8')\n"
                "    time.sleep(30)\n"
            )
            child = subprocess.Popen(
                [sys.executable, "-c", worker_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=dict(os.environ),
            )
            try:
                deadline = time.monotonic() + 20.0
                while not marker_file.is_file() and time.monotonic() < deadline:
                    if child.poll() is not None:
                        err = (
                            child.stderr.read().decode("utf-8", errors="replace")
                            if child.stderr
                            else ""
                        )
                        raise AssertionError(
                            f"Worker exited prematurely ({child.returncode}): {err}"
                        )
                    time.sleep(0.05)
                assert marker_file.is_file(), "Worker failed to complete 3 files before kill"
            finally:
                child.kill()
                child.wait(timeout=5.0)
                if child.stdout is not None:
                    child.stdout.close()
                if child.stderr is not None:
                    child.stderr.close()

            # Assert IMMEDIATELY after hard-kill: ZERO dangling entities, 3 jobs completed!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT lifecycle_state FROM companies WHERE company_id = %s",
                    (c3_cid,),
                )
                assert str(cur.fetchone()[0]) == "initializing"  # type: ignore[index]
                cur.execute(
                    "SELECT COUNT(*)::int FROM entity_versions WHERE company_id = %s",
                    (c3_cid,),
                )
                ev_cnt_row = cur.fetchone()
                assert ev_cnt_row is not None and int(ev_cnt_row[0]) == 0  # ZERO dangling entities!
                cur.execute(
                    "SELECT COUNT(*) FILTER (WHERE status = 'completed')::int, "
                    "       COUNT(*) FILTER (WHERE status = 'queued')::int "
                    "  FROM jobs WHERE company_id = %s AND job_kind = %s",
                    (c3_cid, CORPUS_PARSE_JOB_KIND),
                )
                done_cnt, queued_cnt = cur.fetchone()  # type: ignore[misc]
                assert int(done_cnt) == 3 and int(queued_cnt) == 3

            # Retry with counting parser using same parser_version -> ONLY remaining 3 parsed!
            p3_retry = _CountingTextParser(sb_ver)
            res3 = import_external_corpus(
                conn,
                corpus_dir=c3_dir,
                files=c3_specs,
                org_name="Crash Resume Org 3",
                cas_store=cas_store,
                parser=p3_retry,
                company_id=c3_cid,
                worker_id="recovery-worker",
                lease_timeout_seconds=0.0,
            )
            assert res3.entities_imported == 6
            assert res3.parser_invocations == 3  # 0 duplicate parses for the 3 already-done files!
    finally:
        for cid in reversed(created_companies):
            company_purger(cid)
        _purge_blobs_and_cache(db_cfg, created_blobs, used_parser_vers)


def test_tc25_c5_security_and_tamper_fail_closed_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Criterion 5: setup.py, ../evil, or 1-byte tampered Parquet/CAS fail closed (0 DB writes)."""
    reg = build_default_registry()
    src_cid: uuid.UUID | None = None
    src_cas = LocalCASStore(tmp_path / "c5_cas")
    created_blobs: set[str] = set()

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=4,
                external_actors=0,
                days=3,
                seed="tc25-c5-sec",
                registry=reg,
            )
            src_cid = boot.company_id
            stored = src_cas.put_bytes(conn, b"verified binary body", mime_type="text/plain")
            conn.commit()
            created_blobs.add(stored.binary_sha256)

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_epoch, current_commit_seq "
                    "FROM companies WHERE company_id = %s",
                    (src_cid,),
                )
                sim_clock, epoch, obs_seq = cur.fetchone()  # type: ignore[misc]
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC LIMIT 1",
                    (src_cid,),
                )
                actor0 = str(cur.fetchone()[0])  # type: ignore[index]

            r = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=src_cid,
                    command_id="tc25-c5-doc",
                    worker_epoch=int(epoch),
                    actor_id=actor0,
                    observed_seq=int(obs_seq),
                    as_of=sim_clock + timedelta(minutes=5),
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:sec_check",
                        "title": "Security Baseline",
                        "body": "Baseline document bound to a verified CAS attachment.",
                        "path": "/sec/baseline.md",
                        "visibility": "internal",
                        "binary_sha256": stored.binary_sha256,
                    },
                ),
                registry=reg,
            )
            assert r.status == "committed"

            # Dump clean archive, then run 4 adversarial tamper attacks against restore!
            base_arch = tmp_path / "clean_arch"
            manifest = dump_company_to_archive_dir(
                conn,
                company_id=src_cid,
                output_dir=base_arch,
                company_slug="sec-org",
                cas_store=src_cas,
            )

            # Attack 1: Plant setup.py in archive dir
            (base_arch / "setup.py").write_text("import os; os.system('id')\n", encoding="utf-8")
            with pytest.raises(ArchiveSecurityError, match="script"):
                restore_enterprise_archive(conn, base_arch, registry=reg, remap_company_id=True)
            (base_arch / "setup.py").unlink()

            # Attack 2: 1-byte tamper in Parquet file
            ev_pq = base_arch / "tables/entity_versions.parquet"
            ev_orig = ev_pq.read_bytes()
            ev_mut = bytearray(ev_orig)
            ev_mut[len(ev_mut) // 2] ^= 0xFF
            ev_pq.write_bytes(bytes(ev_mut))
            with pytest.raises(ArchiveIntegrityError, match="SHA-256 tamper"):
                restore_enterprise_archive(conn, base_arch, registry=reg, remap_company_id=True)
            ev_pq.write_bytes(ev_orig)

            # Attack 3: 1-byte tamper in CAS blob
            cas_ent = next(e for e in manifest.files if e.path.startswith("cas/blobs/"))
            cas_f = base_arch / cas_ent.path
            cas_orig = cas_f.read_bytes()
            cas_mut = bytearray(cas_orig)
            cas_mut[0] ^= 0x01
            cas_f.write_bytes(bytes(cas_mut))
            with pytest.raises(ArchiveIntegrityError, match="SHA-256 tamper"):
                restore_enterprise_archive(conn, base_arch, registry=reg, remap_company_id=True)
            cas_f.write_bytes(cas_orig)

            # Attack 4: ../evil path injected in manifest.json
            m_path = base_arch / "manifest.json"
            m_orig = m_path.read_text(encoding="utf-8")
            m_data = json.loads(m_orig)
            m_data["files"].append(
                {"path": "../evil.parquet", "sha256": "a" * 64, "bytes": 4, "rows": 0}
            )
            m_path.write_text(json.dumps(m_data), encoding="utf-8")
            with pytest.raises(ArchiveSecurityError, match="traversal"):
                restore_enterprise_archive(conn, base_arch, registry=reg, remap_company_id=True)
            m_path.write_text(m_orig, encoding="utf-8")

            # Attack 5: setup.py inside external corpus directory
            bad_corpus = tmp_path / "bad_corpus"
            bad_corpus.mkdir()
            (bad_corpus / "note.txt").write_text("benign note", encoding="utf-8")
            (bad_corpus / "setup.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
            with pytest.raises(ArchiveSecurityError, match="script"):
                import_external_corpus(
                    conn,
                    corpus_dir=bad_corpus,
                    files=[
                        ExternalCorpusFileSpec(
                            source_system="local", source_id="n1", rel_path="note.txt"
                        )
                    ],
                    org_name="Evil Corpus",
                    cas_store=src_cas,
                )

            # Confirm ZERO extra companies were created in PostgreSQL by any of the 5 attacks!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT COUNT(*)::int FROM companies")
                assert int(cur.fetchone()[0]) == 1  # type: ignore[index]
    finally:
        if src_cid is not None:
            company_purger(src_cid)
        _purge_blobs_and_cache(db_cfg, created_blobs, set())
