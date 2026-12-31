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
from pgcompany.store._archive_parquet import dump_company_to_archive_dir, write_parquet_table
from pgcompany.store.archive_importer import restore_enterprise_archive
from pgcompany.store.bulk_copy import copy_entity_versions_binary
from pgcompany.store.cas import LocalCASStore
from pgcompany.store.corpus_importer import (
    CORPUS_PARSE_JOB_KIND,
    import_external_corpus,
    prepare_corpus_import,
    run_corpus_parse_worker,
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
                c2_hdr = cur.fetchone()
                assert c2_hdr is not None
                sim_clock, epoch, obs_seq = c2_hdr[0], int(c2_hdr[1]), int(c2_hdr[2])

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
            # Start in Q2 window (+6h..+7h) so continued company can cancel & rebook exact slot!
            mtg_start = sim_clock + timedelta(hours=6)
            mtg_end = sim_clock + timedelta(hours=7)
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
                        "start_at": mtg_start.isoformat(),
                        "end_at": mtg_end.isoformat(),
                        "room_id": "room:conf_a",
                    },
                ),
                registry=reg,
            )
            assert r4.status in ("committed", "scheduled") and r4.commit_seq is not None
            obs_seq = r4.commit_seq

            # P0 #3: Also create mixed-case entity IDs ('doc:a_lower' + 'doc:B_upper') to test
            # PG 17 en_US.utf8 collation vs COLLATE "C" round-trip!
            for idx_mc, eid_mc in enumerate(("doc:a_lower", "doc:B_upper")):
                rmc = execute_tool(
                    conn,
                    ToolCallRequest(
                        company_id=src_cid,
                        command_id=f"tc25-mc-{idx_mc}",
                        worker_epoch=int(epoch),
                        actor_id=internals[0],
                        observed_seq=int(obs_seq),
                        as_of=sim_clock + timedelta(hours=1, minutes=20 + idx_mc),
                        tool_name="publish_document",
                        arguments={
                            "entity_id": eid_mc,
                            "title": f"Mixed Case {eid_mc}",
                            "body": f"Collation verification body for {eid_mc}.",
                            "path": f"/collation/{eid_mc.replace(':', '_')}.md",
                            "visibility": "internal",
                        },
                    ),
                    registry=reg,
                )
                assert rmc.status == "committed" and rmc.commit_seq is not None
                obs_seq = rmc.commit_seq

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
                emb_row = cur.fetchone()
                assert emb_row is not None and int(emb_row[0]) >= 3

            # Verify observe() on restored remapped company (incl. doc:a_lower & doc:B_upper)
            env_obs = observe(
                conn,
                company_id=res_a.company_id,
                principal_id=internals[0],
                snapshot_seq=res_a.snapshot_seq,
                as_of=final_clock,
            )
            obs_eids = {r.entity_id for r in env_obs.records}
            assert {"doc:q4_budget_plan", "doc:a_lower", "doc:B_upper"} <= obs_eids
            q4_rec = next(r for r in env_obs.records if r.entity_id == "doc:q4_budget_plan")
            assert q4_rec.version == 2
            assert "$145,000" in q4_rec.body_text

            # Verify continue_company() directly on restored remapped company!
            cont_start = final_clock + timedelta(hours=1)
            cont_res = continue_company(
                conn,
                parent_company_id=res_a.company_id,
                continuation_spec=ContinuationSpec(
                    new_org_name="Q2 Continuation After Archive Restore",
                    start_time=cont_start,
                    horizon_end=final_clock + timedelta(days=5),
                    delta=ContinuationDelta(),
                ),
            )
            created_companies.append(cont_res.child_company_id)
            assert cont_res.child_company_id != res_a.company_id
            assert cont_res.from_snapshot_seq == res_a.snapshot_seq

            # P0 #2 regression: cancel inherited meeting on continued remapped company ->
            # ALL 3 room/attendee reservations MUST become is_active=FALSE and room:conf_a MUST
            # be re-bookable in the exact same [mtg_start, mtg_end) slot (zero ghost GiST lock)!
            r_cancel = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cont_res.child_company_id,
                    command_id="tc25-q2-cancel-mtg",
                    worker_epoch=1,
                    actor_id=internals[0],
                    observed_seq=cont_res.tick0_commit_seq,
                    as_of=cont_start + timedelta(minutes=10),
                    tool_name="cancel_meeting",
                    arguments={
                        "meeting_id": "mtg:q4_budget_kickoff",
                        "reason": "Rescheduling room slot",
                    },
                ),
                registry=reg,
            )
            assert r_cancel.status == "committed" and r_cancel.commit_seq is not None
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*)::int FROM resource_reservations "
                    "WHERE company_id = %s AND is_active = TRUE",
                    (cont_res.child_company_id,),
                )
                act_res = cur.fetchone()
                assert act_res is not None and int(act_res[0]) == 0

            r_rebook = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cont_res.child_company_id,
                    command_id="tc25-q2-rebook-mtg",
                    worker_epoch=1,
                    actor_id=internals[0],
                    observed_seq=r_cancel.commit_seq,
                    as_of=cont_start + timedelta(minutes=20),
                    tool_name="schedule_meeting",
                    arguments={
                        "meeting_id": "mtg:q4_budget_rebooked",
                        "title": "Q4 Budget Rebooked",
                        "attendees": [internals[0], internals[1]],
                        "start_at": mtg_start.isoformat(),
                        "end_at": mtg_end.isoformat(),
                        "room_id": "room:conf_a",
                    },
                ),
                registry=reg,
            )
            assert r_rebook.status in ("committed", "scheduled"), (
                f"Rebooking failed (ghost lock?): {r_rebook.error_code} {r_rebook.message}"
            )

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
                nt_row = cur.fetchone()
                assert nt_row is not None and nt_row[0] == "true"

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

            # --- Criterion 4 (Hardened): Kill subprocess WHILE holding a 'running' job lease! ---
            c3_cid = uuid.uuid4()
            created_companies.append(c3_cid)
            crash_pver = "crash-running-v1"
            used_parser_vers.add(crash_pver)
            prep3 = prepare_corpus_import(
                conn,
                corpus_dir=c3_dir,
                files=c3_specs,
                org_name="Crash Resume Org 3",
                cas_store=cas_store,
                parser_version=crash_pver,
                company_id=c3_cid,
            )
            assert prep3.queued_for_parse == 6

            # Subprocess completes 2 files, claims file #3 (status='running'), signals marker FROM
            # INSIDE parse_bytes() on file #3 and blocks -> killed mid-lease while status='running'!
            marker_file = tmp_path / "worker_running_3rd.flag"
            worker_script = (
                "import time, uuid, pathlib, psycopg\n"
                "from pgcompany.contracts.archive import ParsedDocumentResult\n"
                "from pgcompany.store.cas import LocalCASStore\n"
                "from pgcompany.store.corpus_importer import run_corpus_parse_worker\n"
                f"dsn = {db_cfg.pooled_dsn!r}\n"
                f"cid = uuid.UUID({str(c3_cid)!r})\n"
                f"cdir = {str(c3_dir)!r}\n"
                f"cas = LocalCASStore({str(cas_store.root)!r})\n"
                f"marker = pathlib.Path({str(marker_file)!r})\n"
                "class _PauseOnThird:\n"
                "    def __init__(self):\n"
                "        self.n = 0\n"
                "    @property\n"
                f"    def parser_version(self): return {crash_pver!r}\n"
                "    @property\n"
                "    def supported_mime_types(self): return frozenset({'text/plain'})\n"
                "    def parse_bytes(self, data, *, mime_type, filename):\n"
                "        self.n += 1\n"
                "        if self.n == 3:\n"
                "            marker.write_text(filename, encoding='utf-8')\n"
                "            time.sleep(30)\n"
                "        t = data.decode('utf-8')\n"
                "        po = ({'page': 1, 'char_start': 0, 'char_end': len(t)},)\n"
                "        return ParsedDocumentResult(t, 1, po, self.parser_version)\n"
                "with psycopg.connect(dsn, connect_timeout=10) as conn:\n"
                "    run_corpus_parse_worker(conn, company_id=cid, corpus_dir=cdir, "
                "cas_store=cas, parser=_PauseOnThird(), worker_id='doomed-worker', batch_size=1)\n"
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
                assert marker_file.is_file(), "Worker failed to enter 3rd running job before kill"

                # Verify LIVE before kill that job #3 is genuinely in status='running'!
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute(
                        "SELECT COUNT(*) FILTER (WHERE status = 'completed')::int, "
                        "       COUNT(*) FILTER (WHERE status = 'running')::int, "
                        "       COUNT(*) FILTER (WHERE status = 'queued')::int "
                        "  FROM jobs WHERE company_id = %s AND job_kind = %s",
                        (c3_cid, CORPUS_PARSE_JOB_KIND),
                    )
                    j_live = cur.fetchone()
                    assert j_live is not None
                    assert (int(j_live[0]), int(j_live[1]), int(j_live[2])) == (2, 1, 3)
            finally:
                child.kill()
                child.wait(timeout=5.0)
                if child.stdout is not None:
                    child.stdout.close()
                if child.stderr is not None:
                    child.stderr.close()

            # Assert IMMEDIATELY after hard-kill: ZERO dangling entities, 2 completed, 1 running!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT lifecycle_state FROM companies WHERE company_id = %s",
                    (c3_cid,),
                )
                lc_row = cur.fetchone()
                assert lc_row is not None and str(lc_row[0]) == "initializing"
                cur.execute(
                    "SELECT COUNT(*)::int FROM entity_versions WHERE company_id = %s",
                    (c3_cid,),
                )
                ev_cnt_row = cur.fetchone()
                assert ev_cnt_row is not None and int(ev_cnt_row[0]) == 0  # ZERO dangling entities!

            # Retry reclaims stale 'running' job via lease_timeout_seconds=0.0 ->
            # parses ONLY 4 remaining files (1 reclaimed running + 3 queued; 2 completed spared!)
            p3_retry = _CountingTextParser(crash_pver)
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
            assert res3.parser_invocations == 4  # 0 duplicate parses for the 2 completed files!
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
                c5_hdr = cur.fetchone()
                assert c5_hdr is not None
                sim_clock, epoch, obs_seq = c5_hdr[0], int(c5_hdr[1]), int(c5_hdr[2])
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC LIMIT 1",
                    (src_cid,),
                )
                a0_row = cur.fetchone()
                assert a0_row is not None
                actor0 = str(a0_row[0])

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

            # Refuses exporting a non-terminal ('running') company unless explicitly opted in!
            base_arch = tmp_path / "clean_arch"
            with pytest.raises(ArchiveIntegrityError, match="non-terminal"):
                dump_company_to_archive_dir(
                    conn,
                    company_id=src_cid,
                    output_dir=base_arch,
                    company_slug="sec-org",
                    cas_store=src_cas,
                )

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'finished' WHERE company_id = %s",
                    (src_cid,),
                )

            # Dump clean archive, then run adversarial tamper attacks against restore!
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
                cnt_row = cur.fetchone()
                assert cnt_row is not None and int(cnt_row[0]) == 1

            # Attack 6 (P1 #3 Probe 5d): Signed archive containing a dangling obligation owner_id
            # MUST fail post-import checks (obligations_zero_dangling=False) & roll back cleanly!
            ob_pq = base_arch / "tables/obligations.parquet"
            ob_orig = ob_pq.read_bytes()
            ob_rows = [
                (
                    src_cid,
                    "ob:ghost_dangling",
                    "actor:ghost_nonexistent",
                    actor0,
                    "doc:sec_check",
                    "outcome",
                    "open",
                    None,
                    None,
                    None,
                    None,
                    sim_clock,
                )
            ]
            n_ob, b_ob, s_ob = write_parquet_table(ob_pq, "obligations", ob_rows)
            m_ob_files = tuple(
                f.model_copy(update={"sha256": s_ob, "bytes": b_ob, "rows": n_ob})
                if f.path == "tables/obligations.parquet"
                else f
                for f in manifest.files
            )
            m_ob = manifest.model_copy(update={"files": m_ob_files}).with_computed_sha256()
            (base_arch / "manifest.json").write_text(
                json.dumps(m_ob.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            with pytest.raises(ArchiveIntegrityError, match="obligations_zero_dangling=False"):
                restore_enterprise_archive(conn, base_arch, registry=reg, remap_company_id=True)
            ob_pq.write_bytes(ob_orig)
            (base_arch / "manifest.json").write_text(m_orig, encoding="utf-8")

            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT COUNT(*)::int FROM companies")
                cnt_after = cur.fetchone()
                assert cnt_after is not None and int(cnt_after[0]) == 1
    finally:
        if src_cid is not None:
            company_purger(src_cid)
        _purge_blobs_and_cache(db_cfg, created_blobs, set())


def test_tc25_harden_supply_chain_remap_and_corpus_lease_race_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """PG hardening: supply_chain singular reservation_id remap, lease-loss race & dup rel_path."""
    reg = build_default_registry()
    created_companies: list[uuid.UUID] = []
    created_blobs: set[str] = set()
    used_pvers: set[str] = {"race-pver-v1", "dup-rel-v1"}
    cas_store = LocalCASStore(tmp_path / "harden_cas")

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            # --- 1. supply_chain singular 'reservation_id' remap across restore + continue ---
            sc_boot = create_company(
                conn,
                domain_pack="supply_chain",
                actors=4,
                external_actors=1,
                days=5,
                seed="tc25-sc-remap",
                split_tag="train",
                registry=reg,
            )
            sc_cid = sc_boot.company_id
            created_companies.append(sc_cid)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT sim_clock, current_epoch, current_commit_seq "
                    "FROM companies WHERE company_id = %s",
                    (sc_cid,),
                )
                sc_hdr = cur.fetchone()
                assert sc_hdr is not None
                sc_clock, sc_epoch, sc_seq = sc_hdr[0], int(sc_hdr[1]), int(sc_hdr[2])
                cur.execute(
                    "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
                    "ORDER BY actor_id ASC LIMIT 1",
                    (sc_cid,),
                )
                sc_actor_row = cur.fetchone()
                assert sc_actor_row is not None
                sc_actor = str(sc_actor_row[0])

            dock_start = sc_clock + timedelta(hours=8)
            dock_end = sc_clock + timedelta(hours=10)
            r_dock = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=sc_cid,
                    command_id="tc25-sc-dock-1",
                    worker_epoch=sc_epoch,
                    actor_id=sc_actor,
                    observed_seq=sc_seq,
                    as_of=sc_clock + timedelta(minutes=15),
                    tool_name="reserve_warehouse_dock",
                    arguments={
                        "slot_id": "slot:DOCK_A_01",
                        "dock_id": "dock:bay_01",
                        "carrier_name": "Nordic Freight",
                        "start_at": dock_start.isoformat(),
                        "end_at": dock_end.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert r_dock.status == "committed" and r_dock.commit_seq is not None
            sc_final = sc_clock + timedelta(hours=1)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET sim_clock = %s, lifecycle_state = 'finished' "
                    "WHERE company_id = %s",
                    (sc_final, sc_cid),
                )
            create_logical_snapshot(
                conn, company_id=sc_cid, snapshot_kind="manual", sim_clock=sc_final
            )

            sc_arch = tmp_path / "sc_archive"
            dump_company_to_archive_dir(
                conn,
                company_id=sc_cid,
                output_dir=sc_arch,
                company_slug="sc-dock-org",
                include_embeddings=False,
            )
            sc_restored = restore_enterprise_archive(
                conn, sc_arch, remap_company_id=True, load_embeddings=False
            )
            created_companies.append(sc_restored.company_id)

            sc_cont_start = sc_final + timedelta(hours=1)
            sc_cont = continue_company(
                conn,
                parent_company_id=sc_restored.company_id,
                continuation_spec=ContinuationSpec(
                    new_org_name="Supply Chain Q2",
                    start_time=sc_cont_start,
                    horizon_end=sc_final + timedelta(days=3),
                    delta=ContinuationDelta(),
                ),
            )
            created_companies.append(sc_cont.child_company_id)

            # Cancel inherited warehouse dock slot & rebook exact same dock + window!
            r_sc_cancel = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=sc_cont.child_company_id,
                    command_id="tc25-sc-cancel-dock",
                    worker_epoch=1,
                    actor_id=sc_actor,
                    observed_seq=sc_cont.tick0_commit_seq,
                    as_of=sc_cont_start + timedelta(minutes=10),
                    tool_name="cancel_warehouse_dock",
                    arguments={"slot_id": "slot:DOCK_A_01", "reason": "Carrier swap"},
                ),
                registry=reg,
            )
            assert r_sc_cancel.status == "committed" and r_sc_cancel.commit_seq is not None
            r_sc_rebook = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=sc_cont.child_company_id,
                    command_id="tc25-sc-rebook-dock",
                    worker_epoch=1,
                    actor_id=sc_actor,
                    observed_seq=r_sc_cancel.commit_seq,
                    as_of=sc_cont_start + timedelta(minutes=20),
                    tool_name="reserve_warehouse_dock",
                    arguments={
                        "slot_id": "slot:DOCK_A_02",
                        "dock_id": "dock:bay_01",
                        "carrier_name": "Baltic Logistics",
                        "start_at": dock_start.isoformat(),
                        "end_at": dock_end.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert r_sc_rebook.status == "committed", (
                f"Supply-chain dock rebook failed: {r_sc_rebook.error_code} {r_sc_rebook.message}"
            )

            # --- 2. P1 #2 Probe 4a: Lease loss during parse MUST NOT double-count ref_count! ---
            race_dir = tmp_path / "race_corpus"
            race_dir.mkdir()
            race_bytes = f"Unique lease-race payload {uuid.uuid4()}".encode()
            race_sha = hashlib.sha256(race_bytes).hexdigest()
            created_blobs.add(race_sha)
            (race_dir / "only.txt").write_bytes(race_bytes)
            race_spec = [
                ExternalCorpusFileSpec(source_system="s3", source_id="race-1", rel_path="only.txt")
            ]
            race_prep = prepare_corpus_import(
                conn,
                corpus_dir=race_dir,
                files=race_spec,
                org_name="Lease Race Org",
                cas_store=cas_store,
                parser_version="race-pver-v1",
            )
            created_companies.append(race_prep.company_id)

            class _StealMidParse:
                @property
                def parser_version(self) -> str:
                    return "race-pver-v1"

                @property
                def supported_mime_types(self) -> frozenset[str]:
                    return frozenset({"text/plain"})

                def parse_bytes(
                    self, data: bytes, *, mime_type: str, filename: str
                ) -> ParsedDocumentResult:
                    # While Worker A is mid-parse, Worker B steals expired lease & completes!
                    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn_b:
                        b_res = run_corpus_parse_worker(
                            conn_b,
                            company_id=race_prep.company_id,
                            corpus_dir=race_dir,
                            cas_store=cas_store,
                            parser=_CountingTextParser("race-pver-v1"),
                            worker_id="worker-B-stealer",
                            lease_timeout_seconds=0.0,
                        )
                        assert b_res.completed == 1
                    txt = data.decode("utf-8")
                    return ParsedDocumentResult(
                        txt,
                        1,
                        ({"page": 1, "char_start": 0, "char_end": len(txt)},),
                        "race-pver-v1",
                    )

            a_res = run_corpus_parse_worker(
                conn,
                company_id=race_prep.company_id,
                corpus_dir=race_dir,
                cas_store=cas_store,
                parser=_StealMidParse(),
                worker_id="worker-A-slow",
                lease_timeout_seconds=60.0,
            )
            assert a_res.lost_leases == 1
            assert a_res.completed == 0
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT ref_count FROM blob_objects WHERE binary_sha256 = %s",
                    (race_sha,),
                )
                rc_row = cur.fetchone()
                assert rc_row is not None and int(rc_row[0]) == 1  # EXACT 1, never inflated to 2!

            # --- 3. Probe 4b: Two distinct source_ids sharing one rel_path -> 2 jobs, 1 parse ---
            dup_dir = tmp_path / "dup_rel_corpus"
            dup_dir.mkdir()
            dup_bytes = f"Shared policy file payload {uuid.uuid4()}".encode()
            dup_sha = hashlib.sha256(dup_bytes).hexdigest()
            created_blobs.add(dup_sha)
            (dup_dir / "shared.txt").write_bytes(dup_bytes)
            dup_specs = [
                ExternalCorpusFileSpec(
                    source_system="hr", source_id="alias-1", rel_path="shared.txt"
                ),
                ExternalCorpusFileSpec(
                    source_system="legal", source_id="alias-2", rel_path="shared.txt"
                ),
            ]
            dup_parser = _CountingTextParser("dup-rel-v1")
            dup_res = import_external_corpus(
                conn,
                corpus_dir=dup_dir,
                files=dup_specs,
                org_name="Duplicate RelPath Org",
                cas_store=cas_store,
                parser=dup_parser,
            )
            created_companies.append(dup_res.company_id)
            assert dup_res.entities_imported == 2
            assert dup_res.parser_invocations == 1  # 2nd job hits parsed_artifact_cache!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT ref_count FROM blob_objects WHERE binary_sha256 = %s",
                    (dup_sha,),
                )
                d_rc = cur.fetchone()
                assert d_rc is not None and int(d_rc[0]) == 2
    finally:
        for cid in reversed(created_companies):
            company_purger(cid)
        _purge_blobs_and_cache(db_cfg, created_blobs, used_pvers)
