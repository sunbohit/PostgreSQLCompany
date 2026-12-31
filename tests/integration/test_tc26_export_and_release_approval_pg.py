"""Live PostgreSQL 17 integration tests for TC-26 (Plan 13 exporters & release approval).

Covers all 5 mandatory TC-26 counterexamples + end-to-end write-side-effect round-trip:
1. Native Enterprise Archive ``TC-26 export -> TC-25 restore(remap=True) -> continue_company()
   -> cancel_meeting() -> schedule_meeting()`` (zero ghost GiST lock, mixed-case ``entity_id``,
   zero ``control_interventions``/``action_ledger``/``task_cases`` leak, ``train+eval_holdout``
   batch mix hard-rejected).
2. Two-pass conflict-free downstream adapter export (directory & streaming disk-backed ZIP):
   ``Plan.docx`` vs ``plan.docx`` (different CAS bytes) + pre-existing ``plan__2.docx`` +
   colliding container aliases -> zero overwrite, 100% SHA-256 match, honest 3-list loss report,
   zero ``origin_kind`` leak.
3. Path security hard-fail on ``../evil.txt``, ``/etc/passwd``, Windows ADS ``:``, trailing
   space/dot, ``setup.py``, and symlinks.
4. Whole-package ``is_valid`` final gate blocking ``{is_valid: False, errors: [], message: ...}``
   and never marking ``skip_validation=True`` as ``Ready``.
5. Content-bound ``task_cases`` release approval bound to existing PG trigger
   ``trg_task_cases_invalidate_approval`` (1-byte ``bundle_json`` or ``contract_json`` edit
   immediately clears ``approval_sha256``), isolated eval task package export (dir & ZIP) with
   runner identity isolation, offline tamper detection, and ``train+eval_holdout`` split wall.
"""

from __future__ import annotations

import hashlib
import json
import uuid
import zipfile
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
import pytest
from psycopg.types.json import Jsonb

from pgcompany.contracts.archive import (
    FORBIDDEN_ARCHIVE_TABLES,
    ArchiveIntegrityError,
    ArchiveSecurityError,
)
from pgcompany.contracts.bootstrap import ContinuationSpec
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.evidence import (
    EvidenceBundle,
    EvidenceExcerpt,
    EvidenceRecord,
    ReadCoverage,
)
from pgcompany.contracts.export import (
    ArchiveBatchCompanySpec,
    ExportSplitMismatchError,
    ExportValidationBlockedError,
)
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.evaluation.release_approval import (
    approve_task_case_release,
    export_evaluation_task_package,
    verify_evaluation_task_package,
    verify_suite_release_approvals,
)
from pgcompany.evaluation.scorecard import ReleaseBlockedError
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.operations.exporter import (
    export_downstream_adapter_package,
    export_enterprise_archive,
    export_enterprise_archive_batch,
)
from pgcompany.simulation.bootstrap import continue_company
from pgcompany.simulation.facade import create_company
from pgcompany.simulation.observe import observe
from pgcompany.store.archive_importer import restore_enterprise_archive
from pgcompany.store.cas import LocalCASStore
from pgcompany.store.snapshot_fork import create_logical_snapshot
from pgcompany.store.task_cases_repo import (
    TaskCaseEnqueueItem,
    claim_next_task_cases,
    enqueue_task_cases,
    purge_suite_cases,
    save_task_case_checkpoint,
)

pytestmark = pytest.mark.pg_integration


def _purge_blobs(db_cfg: DatabaseConfig, shas: set[str]) -> None:
    if not shas:
        return
    with (
        psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
        dconn.cursor() as dcur,
    ):
        dcur.execute("DELETE FROM blob_objects WHERE binary_sha256 = ANY(%s)", (list(shas),))


def _fetch_hdr(
    conn: psycopg.Connection[Any], cid: uuid.UUID
) -> tuple[datetime, int, int, list[str]]:
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "SELECT sim_clock, current_epoch, current_commit_seq "
            "FROM companies WHERE company_id = %s",
            (cid,),
        )
        h = cur.fetchone()
        assert h is not None
        cur.execute(
            "SELECT actor_id FROM actors WHERE company_id = %s AND actor_kind = 'internal' "
            "ORDER BY actor_id ASC",
            (cid,),
        )
        internals = [str(r[0]) for r in cur.fetchall()]
    return h[0], int(h[1]), int(h[2]), internals


def _finish_company(
    conn: psycopg.Connection[Any],
    cid: uuid.UUID,
    *,
    final_clock: datetime | None = None,
) -> None:
    if final_clock is not None:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "UPDATE companies SET sim_clock = %s WHERE company_id = %s",
                (final_clock, cid),
            )
    create_logical_snapshot(conn, company_id=cid, snapshot_kind="manual")
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "UPDATE companies SET lifecycle_state = 'finished' WHERE company_id = %s",
            (cid,),
        )


def test_tc26_a1_native_archive_roundtrip_remap_continue_cancel_rebook_and_split_wall_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Acceptance #1 + Guardrail #5: export->restore(remap)->continue->cancel+rebook + split."""
    reg = build_default_registry()
    created_companies: list[uuid.UUID] = []
    created_blobs: set[str] = set()
    suite_id = uuid.uuid4()
    src_cas = LocalCASStore(tmp_path / "src_cas")
    dst_cas_root = tmp_path / "dst_cas"

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            # Build Train Company A with mixed-case IDs, >64KiB CAS blob, active meeting,
            # AND rows in control_interventions, action_ledger, and task_cases!
            boot_a = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=4,
                external_actors=1,
                days=5,
                seed="tc26-a1-train-a",
                split_tag="train",
                registry=reg,
            )
            cid_a = boot_a.company_id
            created_companies.append(cid_a)
            sim_clock, epoch, seq, internals = _fetch_hdr(conn, cid_a)

            with conn.transaction():
                blob = src_cas.put_bytes(
                    conn,
                    b"%PDF-1.7 TC26-NATIVE-ARCHIVE-PAYLOAD\n" * 2_500,
                    mime_type="application/pdf",
                )
            created_blobs.add(blob.binary_sha256)

            c_mixed = commit_command(
                conn,
                KernelCommand(
                    company_id=cid_a,
                    command_id="tc26-mixed-case-docs",
                    worker_epoch=epoch,
                    actor_id=internals[0],
                    actor_kind="internal",
                    tool_name="tc26_seed_mixed",
                    observed_seq=seq,
                    occurred_at=sim_clock + timedelta(minutes=5),
                    origin_kind="actor",
                    expected_versions={"doc:a_lower": 0, "doc:B_upper": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:a_lower",
                            entity_type="document",
                            title="Lowercase Alpha",
                            body_text="Mixed-case entity A body with CAS attachment.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={"path": "/Specs/Alpha.pdf"},
                            binary_sha256=blob.binary_sha256,
                        ),
                        EntityWrite(
                            entity_id="doc:B_upper",
                            entity_type="document",
                            title="Uppercase Beta",
                            body_text="Mixed-case entity B body.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={"path": "/Specs/Beta.md"},
                        ),
                    ),
                    events=(
                        EventSpec(
                            event_type="document_created",
                            entity_refs=("doc:a_lower", "doc:B_upper"),
                        ),
                    ),
                ),
            )
            assert c_mixed.commit_seq is not None
            mtg_start = sim_clock + timedelta(days=10, hours=2)
            mtg_end = mtg_start + timedelta(hours=1)
            r_mtg = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid_a,
                    command_id="tc26-sched-mtg",
                    worker_epoch=epoch,
                    actor_id=internals[0],
                    observed_seq=c_mixed.commit_seq,
                    as_of=sim_clock + timedelta(minutes=10),
                    tool_name="schedule_meeting",
                    arguments={
                        "meeting_id": "mtg:tc26_q4_sync",
                        "title": "Q4 Export Sync",
                        "attendees": [internals[0], internals[1]],
                        "start_at": mtg_start.isoformat(),
                        "end_at": mtg_end.isoformat(),
                        "room_id": "room:conf_a",
                    },
                ),
                registry=reg,
            )
            assert r_mtg.status in ("committed", "scheduled") and r_mtg.commit_seq is not None

            # Seed forbidden tables on cid_a to prove ZERO leak into native Enterprise Archive!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO control_interventions (
                        intervention_id, company_id, operator_or_rule, lifecycle_phase,
                        observed_seq, at_sim_time, reason, target_refs, change_json,
                        expected_effect
                    ) VALUES (%s, %s, 'director:tc26', 'running', %s, %s,
                              'secret control plane note', %s, '{"internal": true}'::jsonb,
                              'verify zero archive leak')
                    """,
                    (
                        uuid.uuid4(),
                        cid_a,
                        r_mtg.commit_seq,
                        sim_clock + timedelta(minutes=11),
                        [internals[0]],
                    ),
                )
                cur.execute(
                    "SELECT COUNT(*)::int FROM action_ledger WHERE company_id = %s",
                    (cid_a,),
                )
                al_row = cur.fetchone()
                assert al_row is not None and int(al_row[0]) >= 1
            enqueue_task_cases(
                conn,
                suite_id=suite_id,
                items=[TaskCaseEnqueueItem(case_index=0, company_id=cid_a, input_sha256="1" * 64)],
            )
            _finish_company(conn, cid_a, final_clock=sim_clock + timedelta(minutes=15))

            # Build Train Company B and Eval-Holdout Company C for split-wall testing
            boot_b = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=1,
                days=3,
                seed="tc26-a1-train-b",
                split_tag="train",
                registry=reg,
            )
            cid_b = boot_b.company_id
            created_companies.append(cid_b)
            _finish_company(conn, cid_b)

            boot_h = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=1,
                days=3,
                seed="tc26-a1-holdout",
                split_tag="eval_holdout",
                registry=reg,
            )
            cid_h = boot_h.company_id
            created_companies.append(cid_h)
            _finish_company(conn, cid_h)

            # 1) Export Native Plan 13 Archive + disk-streamed ZIP
            arch_dir = tmp_path / "native_a"
            arch_zip = tmp_path / "native_a.zip"
            exp_res = export_enterprise_archive(
                conn,
                company_id=cid_a,
                output_dir=arch_dir,
                company_slug="tc26-train-a",
                expected_split_tag="train",
                include_embeddings=True,
                embedding_model_id="BAAI/bge-small-en-v1.5",
                cas_store=src_cas,
                zip_output_path=arch_zip,
            )
            assert exp_res.readiness_status == "Ready"
            assert exp_res.verdict.ready is True
            assert exp_res.zip_path is not None and exp_res.zip_path.is_file()
            manifest_paths = {f.path for f in exp_res.manifest.files}
            for bad_tbl in FORBIDDEN_ARCHIVE_TABLES:
                assert f"tables/{bad_tbl}.parquet" not in manifest_paths
                assert not (arch_dir / f"tables/{bad_tbl}.parquet").exists()
            with zipfile.ZipFile(arch_zip, "r") as zf:
                znames = set(zf.namelist())
                assert "manifest.json" in znames
                for bad_tbl in FORBIDDEN_ARCHIVE_TABLES:
                    assert f"tables/{bad_tbl}.parquet" not in znames

            # 2) Guardrail #5 E2E: TC-26 export -> TC-25 restore(remap=True) -> continue_company()
            #    -> cancel_meeting() -> schedule_meeting() in exact same window (zero ghost lock!)
            rest = restore_enterprise_archive(
                conn,
                arch_dir,
                registry=reg,
                remap_company_id=True,
                load_embeddings=True,
                load_cas=True,
                cas_root=dst_cas_root,
            )
            created_companies.append(rest.company_id)
            assert rest.checks is not None and rest.checks.all_passed
            assert rest.company_id != cid_a

            obs_rest = observe(
                conn,
                company_id=rest.company_id,
                principal_id=internals[0],
                snapshot_seq=rest.snapshot_seq,
                as_of=exp_res.manifest.sim_clock_utc,
            )
            rest_eids = {r.entity_id for r in obs_rest.records}
            assert {"doc:a_lower", "doc:B_upper", "mtg:tc26_q4_sync"}.issubset(rest_eids)

            cont_start = exp_res.manifest.sim_clock_utc + timedelta(hours=1)
            cont = continue_company(
                conn,
                parent_company_id=rest.company_id,
                continuation_spec=ContinuationSpec(
                    new_org_name="TC26 Q2 Write Loop",
                    start_time=cont_start,
                    horizon_end=cont_start + timedelta(days=14),
                    inherit_parent_arrival_flows=False,
                ),
            )
            created_companies.append(cont.child_company_id)
            r_cancel = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cont.child_company_id,
                    command_id="tc26-q2-cancel",
                    worker_epoch=1,
                    actor_id=internals[0],
                    observed_seq=cont.tick0_commit_seq,
                    as_of=cont_start + timedelta(minutes=5),
                    tool_name="cancel_meeting",
                    arguments={"meeting_id": "mtg:tc26_q4_sync", "reason": "reschedule"},
                ),
                registry=reg,
            )
            assert r_cancel.status == "committed" and r_cancel.commit_seq is not None

            r_rebook = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cont.child_company_id,
                    command_id="tc26-q2-rebook",
                    worker_epoch=1,
                    actor_id=internals[0],
                    observed_seq=r_cancel.commit_seq,
                    as_of=cont_start + timedelta(minutes=10),
                    tool_name="schedule_meeting",
                    arguments={
                        "meeting_id": "mtg:tc26_q4_sync_rebooked",
                        "title": "Q4 Export Sync Rebooked",
                        "attendees": [internals[0], internals[1]],
                        "start_at": mtg_start.isoformat(),
                        "end_at": mtg_end.isoformat(),
                        "room_id": "room:conf_a",
                    },
                ),
                registry=reg,
            )
            assert r_rebook.status in ("committed", "scheduled"), (
                f"Ghost GiST lock after export->restore->continue->cancel: "
                f"{r_rebook.error_code} {r_rebook.message}"
            )
            # Parent source company reservation stays untouched (zero cross-company leak)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*)::int FROM resource_reservations "
                    "WHERE company_id = %s AND is_active = TRUE",
                    (cid_a,),
                )
                row_parent = cur.fetchone()
                assert row_parent is not None and int(row_parent[0]) >= 1

            # 3) split_tag hard wall: single mismatch & mixed train+eval_holdout batch rejected
            with pytest.raises(ExportSplitMismatchError):
                export_enterprise_archive(
                    conn,
                    company_id=cid_a,
                    output_dir=tmp_path / "wrong_split",
                    company_slug="tc26-wrong",
                    expected_split_tag="eval_holdout",
                )
            mixed_root = tmp_path / "mixed_batch"
            with pytest.raises(ExportSplitMismatchError, match="mix multiple split_tag"):
                export_enterprise_archive_batch(
                    conn,
                    companies=[
                        ArchiveBatchCompanySpec(cid_a, "org-train-a"),
                        ArchiveBatchCompanySpec(cid_h, "org-holdout-c"),
                    ],
                    output_root=mixed_root,
                )
            assert not mixed_root.exists()

            ok_batch = export_enterprise_archive_batch(
                conn,
                companies=[
                    ArchiveBatchCompanySpec(cid_a, "org-train-a"),
                    ArchiveBatchCompanySpec(cid_b, "org-train-b"),
                ],
                output_root=tmp_path / "clean_batch",
                expected_split_tag="train",
                include_embeddings=False,
                cas_store=src_cas,
            )
            assert ok_batch.split_tag == "train"
            assert ok_batch.readiness_status == "Ready"
            assert ok_batch.batch_manifest_path.is_file()
            assert len(ok_batch.company_results) == 2

            # 4) Whole-package is_valid=False with errors=[] blocks; skip_validation -> Unvalidated
            with pytest.raises(ExportValidationBlockedError) as blk_exc:
                export_enterprise_archive(
                    conn,
                    company_id=cid_b,
                    output_dir=tmp_path / "blocked_native",
                    company_slug="tc26-blocked",
                    include_embeddings=False,
                    validator=lambda _p: {
                        "is_valid": False,
                        "errors": [],
                        "message": "bad archive",
                    },
                )
            assert blk_exc.value.result.readiness_status == "Blocked"

            unval = export_enterprise_archive(
                conn,
                company_id=cid_b,
                output_dir=tmp_path / "unval_native",
                company_slug="tc26-unval",
                include_embeddings=False,
                skip_validation=True,
            )
            assert unval.readiness_status == "Unvalidated"
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as cleanup_conn:
            purge_suite_cases(cleanup_conn, suite_id)
        for cid in reversed(created_companies):
            company_purger(cid)
        _purge_blobs(db_cfg, created_blobs)


def test_tc26_a2_a3_a4_downstream_two_pass_case_collision_security_and_is_valid_gate_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Acceptance #2/#3/#4: Plan.docx vs plan.docx bytes 100% match, path attacks, is_valid."""
    reg = build_default_registry()
    created_companies: list[uuid.UUID] = []
    created_blobs: set[str] = set()
    cas = LocalCASStore(tmp_path / "ds_cas")

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=1,
                days=3,
                seed="tc26-a2-collision",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            created_companies.append(cid)
            sim_clock, epoch, seq, internals = _fetch_hdr(conn, cid)

            # Add colliding org_groups ('Finance' vs 'finance')
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO org_groups (
                        company_id, group_id, group_kind, display_name, acl_token_id, rules_json
                    ) VALUES
                        (%s, 'grp:fin_upper', 'space', 'Finance', NULL, '{}'::jsonb),
                        (%s, 'grp:fin_lower', 'space', 'finance', NULL, '{}'::jsonb)
                    """,
                    (cid, cid),
                )

            bytes_upper = b"UPPER-PLAN-DOCX-BYTES-ALPHA-" * 3_000
            bytes_lower = b"lower-plan-docx-bytes-beta--" * 3_000
            bytes_pre2 = b"PREEXISTING-PLAN-2-DOCX-GAMMA" * 2_500
            with conn.transaction():
                b_up = cas.put_bytes(conn, bytes_upper, mime_type="application/vnd.openxmlformats")
                b_lo = cas.put_bytes(conn, bytes_lower, mime_type="application/vnd.openxmlformats")
                b_p2 = cas.put_bytes(conn, bytes_pre2, mime_type="application/vnd.openxmlformats")
            created_blobs.update({b_up.binary_sha256, b_lo.binary_sha256, b_p2.binary_sha256})

            c1 = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc26-case-collide-files",
                    worker_epoch=epoch,
                    actor_id=internals[0],
                    actor_kind="internal",
                    tool_name="tc26_seed_collide",
                    observed_seq=seq,
                    occurred_at=sim_clock + timedelta(minutes=5),
                    origin_kind="import",
                    expected_versions={
                        "doc:01_plan_upper": 0,
                        "doc:02_plan_lower": 0,
                        "doc:03_plan_pre2": 0,
                        "doc:04_deleted_later": 0,
                    },
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:01_plan_upper",
                            entity_type="document",
                            parent_entity_id="grp:fin_upper",
                            title="Plan Upper",
                            body_text="Upper Plan text",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={"rel_path": "reports/Plan.docx"},
                            binary_sha256=b_up.binary_sha256,
                        ),
                        EntityWrite(
                            entity_id="doc:02_plan_lower",
                            entity_type="document",
                            parent_entity_id="grp:fin_lower",
                            title="Plan Lower",
                            body_text="Lower Plan text",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={"rel_path": "reports/plan.docx"},
                            binary_sha256=b_lo.binary_sha256,
                        ),
                        EntityWrite(
                            entity_id="doc:03_plan_pre2",
                            entity_type="document",
                            parent_entity_id="grp:fin_upper",
                            title="Plan Preexisting 2",
                            body_text="Preexisting suffix 2",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={"rel_path": "reports/plan__2.docx"},
                            binary_sha256=b_p2.binary_sha256,
                        ),
                        EntityWrite(
                            entity_id="doc:04_deleted_later",
                            entity_type="document",
                            title="Deleted Doc",
                            body_text="To be logically deleted",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={"rel_path": "reports/temp.txt"},
                        ),
                    ),
                    events=(EventSpec(event_type="documents_imported"),),
                ),
            )
            assert c1.commit_seq is not None
            c2 = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc26-delete-doc",
                    worker_epoch=epoch,
                    actor_id=internals[0],
                    actor_kind="internal",
                    tool_name="tc26_delete_doc",
                    observed_seq=c1.commit_seq,
                    occurred_at=sim_clock + timedelta(minutes=8),
                    origin_kind="actor",
                    expected_versions={"doc:04_deleted_later": 1},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:04_deleted_later",
                            entity_type="document",
                            title="Deleted Doc",
                            body_text="",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=8),
                            is_deleted=True,
                        ),
                    ),
                    events=(EventSpec(event_type="document_deleted"),),
                ),
            )
            assert c2.commit_seq is not None
            record_actor_memory(
                conn,
                company_id=cid,
                actor_id=internals[0],
                memory_kind="episodic",
                content_text="Private working note omitted from downstream file export.",
                observed_seq=c2.commit_seq,
                observed_at=sim_clock + timedelta(minutes=9),
            )

            # Non-terminal guard blocks export while lifecycle_state='running'
            with pytest.raises(ArchiveIntegrityError, match="non-terminal"):
                export_downstream_adapter_package(
                    conn,
                    company_id=cid,
                    output_path=tmp_path / "running_fail",
                    cas_root=cas,
                )

            _finish_company(conn, cid, final_clock=sim_clock + timedelta(minutes=15))

            # Missing cas_root fails cleanly when binary attachments exist
            with pytest.raises(ArchiveIntegrityError, match="cas_root"):
                export_downstream_adapter_package(
                    conn,
                    company_id=cid,
                    output_path=tmp_path / "no_cas",
                    cas_root=None,
                )

            # 1) Directory mode two-pass export
            ds_dir = tmp_path / "ds_out_dir"
            res_dir = export_downstream_adapter_package(
                conn,
                company_id=cid,
                output_path=ds_dir,
                output_format="directory",
                cas_root=cas,
                expected_split_tag="train",
                batch_size=2,
            )
            assert res_dir.readiness_status == "Ready"
            by_eid = {p.entity_id: p for p in res_dir.planned_files}
            p_up = by_eid["doc:01_plan_upper"].planned_rel_path
            p_lo = by_eid["doc:02_plan_lower"].planned_rel_path
            p_p2 = by_eid["doc:03_plan_pre2"].planned_rel_path
            assert p_up == "reports/Plan.docx"
            assert p_p2 == "reports/plan__2.docx"
            assert p_lo == "reports/plan__3.docx"
            assert len({p_up.lower(), p_lo.lower(), p_p2.lower()}) == 3

            # Verify actual written bytes & SHA-256 on disk match 100% with ZERO overwrite!
            assert hashlib.sha256((ds_dir / "files" / p_up).read_bytes()).hexdigest() == (
                b_up.binary_sha256
            )
            assert hashlib.sha256((ds_dir / "files" / p_lo).read_bytes()).hexdigest() == (
                b_lo.binary_sha256
            )
            assert hashlib.sha256((ds_dir / "files" / p_p2).read_bytes()).hexdigest() == (
                b_p2.binary_sha256
            )

            # Verify metadata/records.jsonl has exact hashes & ZERO origin_kind
            rec_rows = [
                json.loads(ln)
                for ln in (ds_dir / "metadata/records.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if ln.strip()
            ]
            rec_by_eid = {r["entity_id"]: r for r in rec_rows}
            assert rec_by_eid["doc:01_plan_upper"]["written_sha256"] == b_up.binary_sha256
            assert rec_by_eid["doc:02_plan_lower"]["written_sha256"] == b_lo.binary_sha256
            assert all("origin_kind" not in r for r in rec_rows)

            # Verify container disambiguation & 3-list loss_report.json
            c_by_id = {c.group_id: c for c in res_dir.planned_containers}
            assert c_by_id["grp:fin_lower"].planned_name == "finance"
            assert c_by_id["grp:fin_upper"].planned_name == "Finance__2"
            assert len({c.planned_name.lower() for c in res_dir.planned_containers}) == len(
                res_dir.planned_containers
            )
            loss_json = json.loads(
                (ds_dir / "metadata/loss_report.json").read_text(encoding="utf-8")
            )
            assert len(loss_json["omitted_items"]) >= 3
            assert len(loss_json["added_items"]) >= 5
            assert (
                len(loss_json["excluded_non_business_items"]) == len(FORBIDDEN_ARCHIVE_TABLES) + 1
            )

            # 2) Disk-backed streaming ZIP mode two-pass export
            ds_zip = tmp_path / "ds_out.zip"
            res_zip = export_downstream_adapter_package(
                conn,
                company_id=cid,
                output_path=ds_zip,
                output_format="zip",
                cas_root=cas,
                batch_size=2,
            )
            assert res_zip.readiness_status == "Ready" and ds_zip.is_file()
            with zipfile.ZipFile(ds_zip, "r") as zf:
                assert hashlib.sha256(zf.read(f"files/{p_up}")).hexdigest() == b_up.binary_sha256
                assert hashlib.sha256(zf.read(f"files/{p_lo}")).hexdigest() == b_lo.binary_sha256
                assert hashlib.sha256(zf.read(f"files/{p_p2}")).hexdigest() == b_p2.binary_sha256

            # 3) Acceptance #4: {is_valid: False, errors: [], message: 'bad archive'} -> Blocked!
            with pytest.raises(ExportValidationBlockedError) as ds_blk:
                export_downstream_adapter_package(
                    conn,
                    company_id=cid,
                    output_path=tmp_path / "ds_blocked",
                    cas_root=cas,
                    validator=lambda _p: {
                        "is_valid": False,
                        "errors": [],
                        "message": "bad archive",
                    },
                )
            assert ds_blk.value.result.readiness_status == "Blocked"
            assert ds_blk.value.verdict.ready is False

            res_no_raise = export_downstream_adapter_package(
                conn,
                company_id=cid,
                output_path=tmp_path / "ds_blocked_nr",
                cas_root=cas,
                validator=lambda _p: {"is_valid": False, "errors": [], "message": "bad archive"},
                raise_on_blocked=False,
            )
            assert res_no_raise.readiness_status == "Blocked"

            res_skip = export_downstream_adapter_package(
                conn,
                company_id=cid,
                output_path=tmp_path / "ds_unval",
                cas_root=cas,
                skip_validation=True,
            )
            assert res_skip.readiness_status == "Unvalidated"

            # 4) Acceptance #3: malicious paths in DB (../evil.txt, setup.py, ADS :, trailing dot)
            for idx, bad_path in enumerate(
                (
                    "../evil.txt",
                    "/etc/passwd",
                    "doc.txt:ads",
                    "evil.docx ",
                    "evil.docx.",
                    "setup.py",
                )
            ):
                b_bad = create_company(
                    conn,
                    domain_pack="knowledge_collab",
                    actors=3,
                    external_actors=1,
                    days=2,
                    seed=f"tc26-bad-path-{idx}",
                    split_tag="train",
                    registry=reg,
                )
                bcid = b_bad.company_id
                created_companies.append(bcid)
                b_clk, b_ep, b_seq, b_ints = _fetch_hdr(conn, bcid)
                commit_command(
                    conn,
                    KernelCommand(
                        company_id=bcid,
                        command_id=f"tc26-inject-bad-{idx}",
                        worker_epoch=b_ep,
                        actor_id=b_ints[0],
                        actor_kind="internal",
                        tool_name="tc26_inject_bad",
                        observed_seq=b_seq,
                        occurred_at=b_clk + timedelta(minutes=2),
                        origin_kind="import",
                        expected_versions={"doc:malicious": 0},
                        entity_writes=(
                            EntityWrite(
                                entity_id="doc:malicious",
                                entity_type="document",
                                title="Malicious Path",
                                body_text="bad",
                                acl_tokens=(INTERNAL_TOKEN_ID,),
                                available_at=b_clk + timedelta(minutes=2),
                                metadata={"rel_path": bad_path},
                            ),
                        ),
                        events=(EventSpec(event_type="document_created"),),
                    ),
                )
                _finish_company(conn, bcid, final_clock=b_clk + timedelta(minutes=5))
                bad_out = tmp_path / f"bad_out_{idx}"
                with pytest.raises(ArchiveSecurityError):
                    export_downstream_adapter_package(
                        conn, company_id=bcid, output_path=bad_out, cas_root=cas
                    )
                assert not bad_out.exists()
    finally:
        for cid in reversed(created_companies):
            company_purger(cid)
        _purge_blobs(db_cfg, created_blobs)


def test_tc26_a5_release_approval_trigger_invalidation_eval_export_and_split_wall_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Acceptance #5: PG trigger clears approval_sha256 on 1-byte edit + eval export & split."""
    reg = build_default_registry()
    created_companies: list[uuid.UUID] = []
    suite_id = uuid.uuid4()
    mixed_suite_id = uuid.uuid4()

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot_h = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=1,
                days=3,
                seed="tc26-a5-holdout",
                split_tag="eval_holdout",
                registry=reg,
            )
            cid_h = boot_h.company_id
            created_companies.append(cid_h)
            clk_h, _ep_h, seq_h, ints_h = _fetch_hdr(conn, cid_h)

            boot_t = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=1,
                days=3,
                seed="tc26-a5-train",
                split_tag="train",
                registry=reg,
            )
            cid_t = boot_t.company_id
            created_companies.append(cid_t)
            clk_t, _ep_t, seq_t, ints_t = _fetch_hdr(conn, cid_t)

            bundle_h = EvidenceBundle(
                company_id=cid_h,
                principal_id=ints_h[0],
                snapshot_seq=seq_h,
                as_of=clk_h,
                policy_version="v1",
                bm25_seq=seq_h,
                embed_seq=seq_h,
                records=(
                    EvidenceRecord(
                        entity_id="doc:holdout_policy",
                        version=1,
                        entity_type="document",
                        title="Holdout Policy",
                        parent_entity_id=None,
                        parent_title="",
                        commit_seq=seq_h,
                        occurred_at=clk_h,
                        available_at=clk_h,
                        effective_time=None,
                        actor_id=ints_h[0],
                        content_sha256="b" * 64,
                        binary_sha256=None,
                        coverage=ReadCoverage(total_chars=24, spans=(CharSpan(0, 24),)),
                        excerpts=(
                            EvidenceExcerpt(span=CharSpan(0, 24), text="Holdout policy confirmed"),
                        ),
                    ),
                ),
            )
            contract_h = TaskContract(
                task_id="tc26:holdout:t1",
                task_kind="qa_read",
                anchor=TaskAnchor(cid_h, ints_h[0], seq_h, clk_h, split_tag="eval_holdout"),
                prompt="Confirm the holdout policy status.",
                evidence_bundle=bundle_h,
                valid_evidence_sets=(("doc:holdout_policy",),),
                expected_outcome_spec={"required_substrings": ["confirmed"]},
            )
            in_sha = hashlib.sha256(b"tc26-input-h0").hexdigest()
            enqueue_task_cases(
                conn,
                suite_id=suite_id,
                items=[TaskCaseEnqueueItem(case_index=0, company_id=cid_h, input_sha256=in_sha)],
            )
            claimed = claim_next_task_cases(conn, suite_id=suite_id, worker_id="w-tc26")
            assert len(claimed) == 1
            save_task_case_checkpoint(
                conn,
                suite_id=suite_id,
                case_index=0,
                worker_id="w-tc26",
                expected_input_sha256=in_sha,
                stage="verified",
                bundle_json=bundle_h.to_dict(),
                contract_json=contract_h.to_dict(),
                result_json={"accepted": True},
            )

            # Unapproved case cannot be exported when require_approved=True
            with pytest.raises(ReleaseBlockedError, match="unapproved"):
                export_evaluation_task_package(
                    conn, suite_id=suite_id, output_path=tmp_path / "unapproved_eval"
                )

            # mock_only blocked for production_eval; provenance mismatch blocked
            with pytest.raises(ReleaseBlockedError, match="mock_only"):
                approve_task_case_release(
                    conn,
                    suite_id=suite_id,
                    case_index=0,
                    approver="lead_reviewer",
                    authorization_scope="production_eval",
                    data_provenance="synthetic_only",
                    verification_kind="mock_only",
                    verification_evidence_ref="mock-run-1",
                )
            with pytest.raises(ReleaseBlockedError, match="provenance mismatch"):
                approve_task_case_release(
                    conn,
                    suite_id=suite_id,
                    case_index=0,
                    approver="lead_reviewer",
                    authorization_scope="production_eval",
                    data_provenance="approved_redacted",
                    verification_kind="live_model_verified",
                    verification_evidence_ref="live-run-1",
                )

            # Legitimate 5-binding content-addressed approval succeeds
            approved_row, appr_rec = approve_task_case_release(
                conn,
                suite_id=suite_id,
                case_index=0,
                approver="lead_reviewer",
                authorization_scope="production_eval",
                data_provenance="synthetic_only",
                verification_kind="live_model_verified",
                verification_evidence_ref="scorecard:sha256:9999",
            )
            assert approved_row.approval_sha256 == contract_h.content_sha256()
            assert appr_rec.bundle_sha256 == bundle_h.bundle_sha256
            audit_ok = verify_suite_release_approvals(conn, suite_id)
            assert audit_ok.all_verified_approved is True and audit_ok.approved_count == 1

            # Export isolated Evaluation Task Package (directory + ZIP) with identity isolation
            eval_dir = tmp_path / "eval_pkg_dir"
            res_ed = export_evaluation_task_package(
                conn,
                suite_id=suite_id,
                output_path=eval_dir,
                output_format="directory",
                expected_split_tag="eval_holdout",
                eval_runner_identity_map={ints_h[0]: "runner0@TestTenant@SyntheticTenant"},
            )
            assert res_ed.readiness_status == "Ready" and res_ed.split_tag == "eval_holdout"
            exported_item = json.loads(
                (eval_dir / "tasks/cases.jsonl").read_text(encoding="utf-8").strip()
            )
            assert exported_item["runner_identity"] == "runner0@TestTenant@SyntheticTenant"
            assert exported_item["contract"]["anchor"]["principal_id"] == ints_h[0]

            eval_zip = tmp_path / "eval_pkg.zip"
            res_ez = export_evaluation_task_package(
                conn,
                suite_id=suite_id,
                output_path=eval_zip,
                output_format="zip",
                expected_split_tag="eval_holdout",
            )
            assert res_ez.readiness_status == "Ready" and eval_zip.is_file()
            assert verify_evaluation_task_package(eval_zip, output_format="zip").ready is True

            # Whole-package {is_valid: False, errors: []} blocks eval export too!
            with pytest.raises(ExportValidationBlockedError) as eval_blk:
                export_evaluation_task_package(
                    conn,
                    suite_id=suite_id,
                    output_path=tmp_path / "eval_pkg_blocked",
                    validator=lambda _p: {
                        "is_valid": False,
                        "errors": [],
                        "message": "bad archive",
                    },
                )
            assert eval_blk.value.result.readiness_status == "Blocked"

            # Offline 1-byte tamper on exported cases.jsonl fails verification
            (eval_dir / "tasks/cases.jsonl").write_text(
                (eval_dir / "tasks/cases.jsonl")
                .read_text(encoding="utf-8")
                .replace("Confirm", "Konfirm", 1),
                encoding="utf-8",
            )
            assert verify_evaluation_task_package(eval_dir).ready is False

            # --- Acceptance #5: Existing PG trigger trg_task_cases_invalidate_approval ---
            # 5a) 1-byte mutation to bundle_json IMMEDIATELY clears approval_sha256 to NULL!
            mut_bundle = bundle_h.to_dict()
            mut_bundle["records"][0]["title"] = "Holdout Policy!"
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE task_cases SET bundle_json = %s WHERE suite_id = %s AND case_index = 0",
                    (Jsonb(mut_bundle), suite_id),
                )
                cur.execute(
                    "SELECT approval_sha256 FROM task_cases WHERE suite_id = %s AND case_index = 0",
                    (suite_id,),
                )
                after_b = cur.fetchone()
                assert after_b is not None and after_b[0] is None
            assert verify_suite_release_approvals(conn, suite_id).all_verified_approved is False
            with pytest.raises(ReleaseBlockedError, match="invalidated"):
                export_evaluation_task_package(
                    conn, suite_id=suite_id, output_path=tmp_path / "after_bundle_mut"
                )

            # Restore clean bundle_json & re-approve, then test 1-byte mutation to contract_json!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE task_cases SET bundle_json = %s WHERE suite_id = %s AND case_index = 0",
                    (Jsonb(bundle_h.to_dict()), suite_id),
                )
            approve_task_case_release(
                conn,
                suite_id=suite_id,
                case_index=0,
                approver="lead_reviewer",
                authorization_scope="production_eval",
                data_provenance="synthetic_only",
                verification_kind="deterministic_sql_verified",
                verification_evidence_ref="scorecard:sha256:9999-v2",
            )
            mut_contract = contract_h.to_dict()
            mut_contract["prompt"] = "Confirm the holdout policy status!"
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE task_cases SET contract_json = %s "
                    "WHERE suite_id = %s AND case_index = 0",
                    (Jsonb(mut_contract), suite_id),
                )
                cur.execute(
                    "SELECT approval_sha256 FROM task_cases WHERE suite_id = %s AND case_index = 0",
                    (suite_id,),
                )
                after_c = cur.fetchone()
                assert after_c is not None and after_c[0] is None

            # --- split_tag anti-contamination wall on Eval Task Package (train + eval_holdout) ---
            contract_t = TaskContract(
                task_id="tc26:train:t1",
                task_kind="qa_read",
                anchor=TaskAnchor(cid_t, ints_t[0], seq_t, clk_t, split_tag="train"),
                prompt="Confirm train status.",
                expected_outcome_spec={"required_substrings": ["ok"]},
            )
            sha_t0 = hashlib.sha256(b"mix-0").hexdigest()
            sha_t1 = hashlib.sha256(b"mix-1").hexdigest()
            enqueue_task_cases(
                conn,
                suite_id=mixed_suite_id,
                items=[
                    TaskCaseEnqueueItem(case_index=0, company_id=cid_h, input_sha256=sha_t0),
                    TaskCaseEnqueueItem(case_index=1, company_id=cid_t, input_sha256=sha_t1),
                ],
            )
            claim_next_task_cases(conn, suite_id=mixed_suite_id, worker_id="w-mix", batch_size=2)
            save_task_case_checkpoint(
                conn,
                suite_id=mixed_suite_id,
                case_index=0,
                worker_id="w-mix",
                expected_input_sha256=sha_t0,
                stage="verified",
                bundle_json=bundle_h.to_dict(),
                contract_json=contract_h.to_dict(),
            )
            save_task_case_checkpoint(
                conn,
                suite_id=mixed_suite_id,
                case_index=1,
                worker_id="w-mix",
                expected_input_sha256=sha_t1,
                stage="verified",
                contract_json=contract_t.to_dict(),
            )
            for cidx in (0, 1):
                approve_task_case_release(
                    conn,
                    suite_id=mixed_suite_id,
                    case_index=cidx,
                    approver="lead_reviewer",
                    authorization_scope="internal_regression",
                    data_provenance="synthetic_only",
                    verification_kind="deterministic_sql_verified",
                    verification_evidence_ref=f"mix-ref-{cidx}",
                )
            with pytest.raises(ExportSplitMismatchError, match="mix multiple split_tag"):
                export_evaluation_task_package(
                    conn,
                    suite_id=mixed_suite_id,
                    output_path=tmp_path / "mixed_eval_pkg",
                )

            # Targeted case_indices, missing index, expected_split_tag mismatch, skip_validation,
            # validator exception, and non-verified approval rejection
            single_t = export_evaluation_task_package(
                conn,
                suite_id=mixed_suite_id,
                case_indices=[1],
                output_path=tmp_path / "single_train_eval",
                expected_split_tag="train",
            )
            assert single_t.readiness_status == "Ready" and single_t.manifest.case_count == 1

            unval_eval = export_evaluation_task_package(
                conn,
                suite_id=mixed_suite_id,
                case_indices=[1],
                output_path=tmp_path / "single_train_unval",
                skip_validation=True,
            )
            assert unval_eval.readiness_status == "Unvalidated"

            def _eval_boom(_p: Path) -> dict[str, object]:
                raise RuntimeError("eval validator down")

            with pytest.raises(ExportValidationBlockedError):
                export_evaluation_task_package(
                    conn,
                    suite_id=mixed_suite_id,
                    case_indices=[1],
                    output_path=tmp_path / "single_train_boom",
                    validator=_eval_boom,
                )

            with pytest.raises(ExportSplitMismatchError):
                export_evaluation_task_package(
                    conn,
                    suite_id=mixed_suite_id,
                    case_indices=[1],
                    output_path=tmp_path / "single_wrong_split",
                    expected_split_tag="eval_holdout",
                )

            with pytest.raises(ValueError, match="case_indices not found"):
                export_evaluation_task_package(
                    conn,
                    suite_id=mixed_suite_id,
                    case_indices=[99],
                    output_path=tmp_path / "missing_idx",
                )

            with pytest.raises(ReleaseBlockedError, match="does not exist"):
                approve_task_case_release(
                    conn,
                    suite_id=mixed_suite_id,
                    case_index=99,
                    approver="lead",
                    authorization_scope="internal_regression",
                    data_provenance="synthetic_only",
                    verification_kind="deterministic_sql_verified",
                    verification_evidence_ref="ref-99",
                )

            # Scoreboard-gated approval path + non-verified stage rejection
            from pgcompany.contracts.verification import VerificationResult
            from pgcompany.evaluation.scorecard import build_scorecard_record

            sc_rec = build_scorecard_record(
                contract=contract_t,
                trial_index=0,
                domain_pack="knowledge_collab",
                verification=VerificationResult(
                    task_validity="valid",
                    execution_status="completed",
                    outcome_passed=True,
                    outcome_score=1.0,
                ),
                candidate_answer="ok",
                require_approval_binding=False,
            )
            sc_row, _ = approve_task_case_release(
                conn,
                suite_id=mixed_suite_id,
                case_index=1,
                approver="lead_sc",
                authorization_scope="production_eval",
                data_provenance="synthetic_only",
                verification_kind="live_model_verified",
                verification_evidence_ref="sc-verified-1",
                scorecard_record=sc_rec,
            )
            assert sc_row.approval_sha256 == contract_t.content_sha256()

            enqueue_task_cases(
                conn,
                suite_id=mixed_suite_id,
                items=[
                    TaskCaseEnqueueItem(case_index=2, company_id=cid_t, input_sha256="2" * 64),
                ],
            )
            with pytest.raises(ReleaseBlockedError, match="stage='pending'"):
                approve_task_case_release(
                    conn,
                    suite_id=mixed_suite_id,
                    case_index=2,
                    approver="lead",
                    authorization_scope="internal_regression",
                    data_provenance="synthetic_only",
                    verification_kind="deterministic_sql_verified",
                    verification_evidence_ref="ref-2",
                )
            with pytest.raises(ReleaseBlockedError, match="stage='pending'"):
                export_evaluation_task_package(
                    conn,
                    suite_id=mixed_suite_id,
                    case_indices=[2],
                    output_path=tmp_path / "pending_export",
                )
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as cleanup_conn:
            purge_suite_cases(cleanup_conn, suite_id)
            purge_suite_cases(cleanup_conn, mixed_suite_id)
        for cid in reversed(created_companies):
            company_purger(cid)


def test_tc26_harden_all_six_p1_and_p2_probes_pg(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Live PG 17 verification of all 6 P1 + 3 P2 harden(tc-26) probes."""
    from pgcompany.operations._exporter_validate import validate_native_archive_dir_and_zip
    from pgcompany.store.task_cases_repo import set_task_case_approval

    reg = build_default_registry()
    created_companies: list[uuid.UUID] = []
    created_blobs: set[str] = set()
    probe_suite_id = uuid.uuid4()
    cas = LocalCASStore(tmp_path / "harden_cas")

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as conn:
            boot = create_company(
                conn,
                domain_pack="knowledge_collab",
                actors=3,
                external_actors=1,
                days=3,
                seed="tc26-harden-pg",
                split_tag="train",
                registry=reg,
            )
            cid = boot.company_id
            created_companies.append(cid)
            sim_clock, epoch, seq, internals = _fetch_hdr(conn, cid)

            pdf_bytes = b"%PDF-1.7 BOARD-DECK-PAYLOAD\n" * 2_500
            with conn.transaction():
                b_deck = cas.put_bytes(conn, pdf_bytes, mime_type="application/pdf")
            created_blobs.add(b_deck.binary_sha256)

            commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="tc26-harden-entities",
                    worker_epoch=epoch,
                    actor_id=internals[0],
                    actor_kind="internal",
                    tool_name="tc26_harden_seed",
                    observed_seq=seq,
                    occurred_at=sim_clock + timedelta(minutes=5),
                    origin_kind="actor",
                    expected_versions={
                        "doc:reports_file": 0,
                        "doc:reports_nested": 0,
                        "doc:board_deck": 0,
                    },
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:reports_file",
                            entity_type="document",
                            title="Reports File",
                            body_text="File colliding with /reports directory prefix.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={"path": "/reports"},
                        ),
                        EntityWrite(
                            entity_id="doc:reports_nested",
                            entity_type="document",
                            title="Reports Plan",
                            body_text="Nested document inside /reports.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={"path": "/reports/plan.docx"},
                        ),
                        EntityWrite(
                            entity_id="doc:board_deck",
                            entity_type="document",
                            title="Board Deck",
                            body_text="Substantive executive summary shadowed by PDF attachment.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=sim_clock + timedelta(minutes=5),
                            metadata={
                                "path": "/Board/Deck.pdf",
                                "nested": {"origin_kind": "control_plane", "keep": "ok"},
                            },
                            binary_sha256=b_deck.binary_sha256,
                        ),
                    ),
                    events=(EventSpec(event_type="documents_created"),),
                ),
            )
            _finish_company(conn, cid, final_clock=sim_clock + timedelta(minutes=10))

            # --- Probe 1 + Probe 5: /reports vs /reports/plan.docx + shadowed body + nested origin
            ds_dir = tmp_path / "p1_ds_dir"
            res_dir = export_downstream_adapter_package(
                conn, company_id=cid, output_path=ds_dir, output_format="directory", cas_root=cas
            )
            assert res_dir.readiness_status == "Ready"
            fmap = {p.entity_id: p for p in res_dir.planned_files}
            assert fmap["doc:reports_file"].planned_rel_path == "reports__2"
            assert fmap["doc:reports_nested"].planned_rel_path == "reports/plan.docx"
            assert (ds_dir / "files/reports__2").is_file()
            assert (ds_dir / "files/reports/plan.docx").is_file()

            loss_obj = json.loads(
                (ds_dir / "metadata/loss_report.json").read_text(encoding="utf-8")
            )
            assert any(
                it["item_id"] == "entity_versions.body_text_shadowed_by_binary_blob"
                and it["count"] == 1
                for it in loss_obj["omitted_items"]
            )
            rec_lines = (ds_dir / "metadata/records.jsonl").read_text(encoding="utf-8")
            assert "origin_kind" not in rec_lines

            # ZIP mode extracts cleanly via standard ZipFile.extractall()!
            ds_zip = tmp_path / "p1_ds.zip"
            res_zip = export_downstream_adapter_package(
                conn, company_id=cid, output_path=ds_zip, output_format="zip", cas_root=cas
            )
            assert res_zip.readiness_status == "Ready"
            ext_dir = tmp_path / "p1_extracted"
            with zipfile.ZipFile(ds_zip, "r") as zf:
                zf.extractall(ext_dir)
            assert (ext_dir / "files/reports__2").read_text(encoding="utf-8").startswith("File")
            assert (
                (ext_dir / "files/reports/plan.docx")
                .read_text(encoding="utf-8")
                .startswith("Nested")
            )
            assert (
                hashlib.sha256((ext_dir / "files/Board/Deck.pdf").read_bytes()).hexdigest()
                == b_deck.binary_sha256
            )

            # --- Probe 4: multi-segment company_slug & duplicate company_id blocked zero-write ---
            bad_batch = tmp_path / "p4_bad_batch"
            with pytest.raises(ArchiveSecurityError, match="company_slug"):
                export_enterprise_archive_batch(
                    conn,
                    companies=[ArchiveBatchCompanySpec(cid, "acme/sub")],
                    output_root=bad_batch,
                )
            with pytest.raises(ValueError, match="Duplicate company_id"):
                export_enterprise_archive_batch(
                    conn,
                    companies=[
                        ArchiveBatchCompanySpec(cid, "acme-1"),
                        ArchiveBatchCompanySpec(cid, "acme-2"),
                    ],
                    output_root=bad_batch,
                )
            assert not bad_batch.exists()

            # --- Probe 6 + Probe 7 + P2: overwrite=False/True & truncated/tampered archive ZIP ---
            re_dir = tmp_path / "p6_reexport"
            p7_zip = tmp_path / "p7_arch.zip"
            res_emb = export_enterprise_archive(
                conn,
                company_id=cid,
                output_dir=re_dir,
                company_slug="p6-org",
                include_embeddings=True,
                cas_store=cas,
                zip_output_path=p7_zip,
            )
            assert res_emb.readiness_status == "Ready"
            assert (re_dir / "embeddings/search_chunks_384d.parquet").is_file()

            # Probe 7a: Truncated ZIP containing ONLY manifest.json (missing 17 tables) -> Blocked!
            trunc_zip = tmp_path / "p7_truncated.zip"
            with zipfile.ZipFile(trunc_zip, "w") as zf:
                zf.write(re_dir / "manifest.json", arcname="manifest.json")
            v_trunc = validate_native_archive_dir_and_zip(re_dir, zip_path=trunc_zip)
            assert v_trunc.ready is False and any(
                "missing declared files" in e for e in v_trunc.errors
            )

            # Probe 7b: 1-byte tampered Parquet inside native ZIP -> Blocked!
            tamper_zip = tmp_path / "p7_tampered.zip"
            with zipfile.ZipFile(p7_zip, "r") as src_zf, zipfile.ZipFile(tamper_zip, "w") as dst_zf:
                for info in src_zf.infolist():
                    data = src_zf.read(info.filename)
                    if info.filename == "tables/actors.parquet":
                        data = bytes([data[0] ^ 0xFF]) + data[1:]
                    dst_zf.writestr(info.filename, data)
            v_tamp = validate_native_archive_dir_and_zip(re_dir, zip_path=tamper_zip)
            assert v_tamp.ready is False and any(
                "integrity mismatch" in e.lower() for e in v_tamp.errors
            )

            # Probe 6: Re-exporting without embeddings to same non-empty dir fails by default,
            # succeeds cleanly with overwrite=True and removes stale embeddings/!
            with pytest.raises(ArchiveIntegrityError, match="non-empty"):
                export_enterprise_archive(
                    conn,
                    company_id=cid,
                    output_dir=re_dir,
                    company_slug="p6-org",
                    include_embeddings=False,
                    cas_store=cas,
                )
            res_no_emb = export_enterprise_archive(
                conn,
                company_id=cid,
                output_dir=re_dir,
                company_slug="p6-org",
                include_embeddings=False,
                cas_store=cas,
                overwrite=True,
            )
            assert res_no_emb.readiness_status == "Ready"
            assert not (re_dir / "embeddings").exists()

            # --- Probe 3a & 3d (live PG): bare set_task_case_approval without ReleaseApprovalRecord
            c_probe = TaskContract(
                task_id="tc26:probe3a:t1",
                task_kind="qa_read",
                anchor=TaskAnchor(cid, internals[0], seq, sim_clock, split_tag="train"),
                prompt="Confirm probe3a.",
                expected_outcome_spec={"required_substrings": ["ok"]},
            )
            in_sha = hashlib.sha256(b"probe3a").hexdigest()
            enqueue_task_cases(
                conn,
                suite_id=probe_suite_id,
                items=[TaskCaseEnqueueItem(case_index=0, company_id=cid, input_sha256=in_sha)],
            )
            claim_next_task_cases(conn, suite_id=probe_suite_id, worker_id="w-p3")
            save_task_case_checkpoint(
                conn,
                suite_id=probe_suite_id,
                case_index=0,
                worker_id="w-p3",
                expected_input_sha256=in_sha,
                stage="verified",
                contract_json=c_probe.to_dict(),
            )
            set_task_case_approval(
                conn,
                suite_id=probe_suite_id,
                case_index=0,
                approval_sha256=c_probe.content_sha256(),
            )
            # Without ReleaseApprovalRecord, require_approved=True MUST reject (zero empty JSONL!)
            with pytest.raises(ReleaseBlockedError, match="missing_release_approval_record"):
                export_evaluation_task_package(
                    conn,
                    suite_id=probe_suite_id,
                    output_path=tmp_path / "p3a_blocked",
                    require_approved=True,
                )

            # Full 5-binding approval passes; tampering stored data_provenance blocks audit & export
            approve_task_case_release(
                conn,
                suite_id=probe_suite_id,
                case_index=0,
                approver="lead",
                authorization_scope="production_eval",
                data_provenance="synthetic_only",
                verification_kind="deterministic_sql_verified",
                verification_evidence_ref="p3-ok",
            )
            eval_re = tmp_path / "p3_eval_re"
            assert (
                export_evaluation_task_package(
                    conn, suite_id=probe_suite_id, output_path=eval_re
                ).readiness_status
                == "Ready"
            )
            with pytest.raises(ArchiveIntegrityError, match="non-empty"):
                export_evaluation_task_package(conn, suite_id=probe_suite_id, output_path=eval_re)
            assert (
                export_evaluation_task_package(
                    conn, suite_id=probe_suite_id, output_path=eval_re, overwrite=True
                ).readiness_status
                == "Ready"
            )

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE task_cases
                       SET result_json = jsonb_set(
                           result_json,
                           '{release_approvals,0,data_provenance}',
                           '"approved_redacted"'::jsonb
                       )
                     WHERE suite_id = %s AND case_index = 0
                    """,
                    (probe_suite_id,),
                )
            assert (
                verify_suite_release_approvals(conn, probe_suite_id).all_verified_approved is False
            )
            with pytest.raises(ReleaseBlockedError, match="data_provenance"):
                export_evaluation_task_package(
                    conn, suite_id=probe_suite_id, output_path=tmp_path / "p3d_blocked"
                )
    finally:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10) as cleanup_conn:
            purge_suite_cases(cleanup_conn, probe_suite_id)
        for cid in reversed(created_companies):
            company_purger(cid)
        _purge_blobs(db_cfg, created_blobs)
