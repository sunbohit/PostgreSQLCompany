"""Offline unit tests for TC-26 export contracts, two-pass planner, ZIP security & approval."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pgcompany.contracts.archive import (
    FORBIDDEN_ARCHIVE_TABLES,
    ArchiveIntegrityError,
    ArchiveSecurityError,
)
from pgcompany.contracts.evidence import (
    EvidenceBundle,
    EvidenceExcerpt,
    EvidenceRecord,
    ReadCoverage,
)
from pgcompany.contracts.export import (
    DownstreamValidatorVerdict,
    EvalPackageCaseFingerprint,
    EvalPackageManifest,
    ExportSplitMismatchError,
    ReleaseApprovalRecord,
    combine_validator_verdicts,
    normalize_validator_verdict,
)
from pgcompany.contracts.hashing import canonical_sha256
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.contracts.verification import SplitTag, TaskAnchor, TaskContract
from pgcompany.evaluation.release_approval import (
    verify_evaluation_task_package,
    verify_task_case_release_approval,
)
from pgcompany.operations._exporter_downstream import (
    build_conflict_free_plan,
    stream_directory_to_zip,
    validate_downstream_package,
    validate_zip_members_safe,
)
from pgcompany.operations.exporter import run_final_validation_gate
from pgcompany.store._archive_parquet import (
    resolve_cas_blob_path_readonly,
    stream_copy_and_verify_file,
)
from pgcompany.store.export_queries import (
    CompanyExportHeader,
    DownstreamPlanSnapshot,
    RawDownstreamContainerRow,
    RawDownstreamEntityRow,
)
from pgcompany.store.task_cases_repo import TaskCaseRow

T0 = datetime(2026, 10, 5, 14, 30, tzinfo=UTC)


def _mk_header(cid: uuid.UUID, split_tag: SplitTag = "train") -> CompanyExportHeader:
    return CompanyExportHeader(
        company_id=cid,
        org_name="Unit Org",
        domain_pack="knowledge_collab",
        domain_pack_ver="0.1.0",
        policy_version="v1",
        lifecycle_state="finished",
        current_commit_seq=5,
        sim_clock=T0,
        split_tag=split_tag,
        split_tag_explicit=True,
    )


def _mk_raw_entity(
    eid: str,
    raw_path: str,
    *,
    path_source: str = "rel_path",
    rank: int = 1,
    group_size: int = 1,
    parent_id: str | None = None,
    binary_sha256: str | None = None,
) -> RawDownstreamEntityRow:
    return RawDownstreamEntityRow(
        entity_id=eid,
        version=1,
        entity_type="document",
        parent_entity_id=parent_id,
        commit_seq=2,
        occurred_at=T0,
        available_at=T0,
        acl_tokens=(1,),
        actor_id="actor:emp_00",
        title=f"Title {eid}",
        body_byte_size=32,
        blob_byte_size=128 if binary_sha256 else None,
        blob_mime_type="application/octet-stream" if binary_sha256 else None,
        metadata={"origin_kind": "synthetic_sim", "tag": "ok"},
        binary_sha256=binary_sha256,
        content_sha256="a" * 64,
        path_source=path_source,
        raw_rel_path=raw_path,
        lower_rel_path_key=raw_path.lower().lstrip("/"),
        path_rank=rank,
        path_group_size=group_size,
    )


def test_validator_verdict_blocks_empty_errors_is_valid_false_skipped_and_exceptions(
    tmp_path: Path,
) -> None:
    """Acceptance #4: {is_valid: False, errors: [], message: 'bad archive'} is NEVER Ready."""
    raw_bad = {"is_valid": False, "errors": [], "message": "bad archive"}
    v = normalize_validator_verdict(raw_bad, default_validator_name="downstream_check")
    assert v.is_valid is False
    assert v.ready is False
    assert v.readiness_status == "Blocked"
    assert any("bad archive" in e for e in v.errors)
    assert v.to_dict()["readiness_status"] == "Blocked"

    # Missing is_valid or truthy non-bool ("yes") must also fail closed
    assert normalize_validator_verdict({"errors": []}).ready is False
    assert normalize_validator_verdict({"is_valid": "yes", "errors": []}).ready is False
    assert normalize_validator_verdict({"is_valid": True, "errors": ["x"]}).ready is False

    # Typed DownstreamValidatorVerdict with is_valid=False, errors=() still blocks in combiner
    typed_bad = DownstreamValidatorVerdict(is_valid=False, errors=(), message="rejected header")
    assert typed_bad.ready is False and typed_bad.readiness_status == "Blocked"
    combined = combine_validator_verdicts(
        (DownstreamValidatorVerdict(is_valid=True, validator_name="builtin"), typed_bad)
    )
    assert combined.ready is False and combined.readiness_status == "Blocked"
    assert any("rejected header" in e for e in combined.errors)
    assert combine_validator_verdicts(()).readiness_status == "Unvalidated"

    # run_final_validation_gate: skipped -> Unvalidated; exception -> Blocked; bad raw -> Blocked
    v_skip = run_final_validation_gate(
        tmp_path,
        builtin_validator=lambda _p: DownstreamValidatorVerdict(is_valid=True),
        skip_validation=True,
    )
    assert v_skip.readiness_status == "Unvalidated" and v_skip.ready is False

    v_ext_bad = run_final_validation_gate(
        tmp_path,
        builtin_validator=lambda _p: DownstreamValidatorVerdict(is_valid=True),
        external_validator=lambda _p: {"is_valid": False, "errors": [], "message": "bad archive"},
    )
    assert v_ext_bad.readiness_status == "Blocked" and v_ext_bad.ready is False

    def _boom(_p: Path) -> DownstreamValidatorVerdict:
        raise RuntimeError("validator crashed")

    v_exc = run_final_validation_gate(
        tmp_path,
        builtin_validator=lambda _p: DownstreamValidatorVerdict(is_valid=True),
        external_validator=_boom,
    )
    assert v_exc.readiness_status == "Blocked"
    assert any("validator crashed" in e for e in v_exc.errors)

    v_builtin_exc = run_final_validation_gate(tmp_path, builtin_validator=_boom)
    assert v_builtin_exc.readiness_status == "Blocked"


def test_two_pass_planner_disambiguates_paths_and_containers_and_strips_origin_kind() -> None:
    """Pass-1 handles Plan.docx vs plan.docx even when plan__2.docx already exists + containers."""
    cid = uuid.uuid4()
    snap = DownstreamPlanSnapshot(
        header=_mk_header(cid),
        snapshot_seq=5,
        as_of=T0,
        containers=(
            RawDownstreamContainerRow("grp:a", "space", "Finance", 1, 2),
            RawDownstreamContainerRow("grp:b", "space", "finance", 2, 2),
            RawDownstreamContainerRow("grp:c", "space", "finance__2", 1, 1),
        ),
        entities=(
            _mk_raw_entity("doc:1", "docs/Plan.docx", rank=1, group_size=2, parent_id="grp:a"),
            _mk_raw_entity("doc:2", "docs/plan.docx", rank=2, group_size=2, parent_id="grp:b"),
            _mk_raw_entity("doc:3", "docs/plan__2.docx", rank=1, group_size=1, parent_id="grp:c"),
            _mk_raw_entity("doc:4", "/Meridian/Notes.md", path_source="path", rank=1, group_size=1),
        ),
        omitted_counts={
            "deleted_entity_heads": 1,
            "non_exported_entity_versions": 3,
            "actor_memories": 2,
            "sim_event_queue": 1,
            "command_receipts": 4,
            "visibility_receipts": 5,
        },
    )
    containers, files, loss = build_conflict_free_plan(snap)

    # Container collision skips pre-reserved finance__2 -> allocates finance__3!
    c_map = {c.group_id: c for c in containers}
    assert c_map["grp:a"].planned_name == "Finance" and not c_map["grp:a"].renamed
    assert c_map["grp:b"].planned_name == "finance__3" and c_map["grp:b"].renamed
    assert c_map["grp:c"].planned_name == "finance__2" and not c_map["grp:c"].renamed

    # Path collision skips pre-reserved docs/plan__2.docx -> allocates docs/plan__3.docx!
    f_map = {f.entity_id: f for f in files}
    assert f_map["doc:1"].planned_rel_path == "docs/Plan.docx" and not f_map["doc:1"].path_renamed
    assert f_map["doc:2"].planned_rel_path == "docs/plan__3.docx" and f_map["doc:2"].path_renamed
    assert f_map["doc:3"].planned_rel_path == "docs/plan__2.docx"
    assert f_map["doc:4"].planned_rel_path == "Meridian/Notes.md"
    assert len({f.planned_rel_path.lower() for f in files}) == len(files)

    # Metadata dict strictly strips internal origin_kind
    meta_dict = f_map["doc:1"].to_metadata_dict(written_sha256="b" * 64, written_bytes=12)
    assert "origin_kind" not in meta_dict
    assert "origin_kind" not in meta_dict["metadata"]

    # Honest 3-list loss report accounts for omitted, added, and all 9 forbidden tables + logs
    loss_d = loss.to_dict()
    assert len(loss_d["omitted_items"]) >= 7
    assert len(loss_d["renamed_files"]) == 1
    assert len(loss_d["renamed_containers"]) == 1
    excl_names = {x["artifact_name"] for x in loss_d["excluded_non_business_items"]}
    assert FORBIDDEN_ARCHIVE_TABLES.issubset(excl_names)
    assert "log_segments/" in excl_names


@pytest.mark.parametrize(
    ("raw_path", "source"),
    [
        ("../evil.txt", "rel_path"),
        ("docs/../../evil.txt", "rel_path"),
        ("/etc/passwd", "rel_path"),
        ("/etc/passwd", "path"),
        ("/Meridian/Plan.md", "rel_path"),
        ("//server/share/a.txt", "path"),
        ("\\Windows\\win.ini", "path"),
        ("C:\\evil.txt", "rel_path"),
        ("docs/plan.docx:hidden_ads", "rel_path"),
        ("docs/plan.docx ", "rel_path"),
        ("docs/plan.docx.", "rel_path"),
        ("setup.py", "rel_path"),
        ("scripts/deploy.sh", "rel_path"),
        ("bad\x00name.txt", "rel_path"),
    ],
)
def test_two_pass_planner_rejects_traversal_absolute_ads_trailing_and_scripts(
    raw_path: str, source: str
) -> None:
    """Acceptance #3: Zip Slip, absolute paths, ADS, trailing dot/ws, and scripts hard-fail."""
    cid = uuid.uuid4()
    snap = DownstreamPlanSnapshot(
        header=_mk_header(cid),
        snapshot_seq=1,
        as_of=T0,
        containers=(),
        entities=(_mk_raw_entity("doc:bad", raw_path, path_source=source),),
        omitted_counts={},
    )
    with pytest.raises(ArchiveSecurityError):
        build_conflict_free_plan(snap)


def test_zip_and_directory_validators_catch_zip_slip_symlink_origin_kind_and_tamper(
    tmp_path: Path,
) -> None:
    """Built-in validators catch Zip Slip, symlink mode bits, tampered bytes, and origin_kind."""
    # 1. ZIP with ../evil.txt and Unix symlink mode bits
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", b"escape")
        zi = zipfile.ZipInfo("files/link.txt")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, b"/etc/passwd")
        zf.writestr("files/Plan.txt", b"a")
        zf.writestr("files/plan.txt", b"b")
    _members, errs = validate_zip_members_safe(bad_zip)
    assert any("traversal" in e.lower() for e in errs)
    assert any("symlink" in e.lower() for e in errs)
    assert any("duplicate" in e.lower() for e in errs)

    # 2. Valid directory -> stream_directory_to_zip -> tamper 1 byte -> validator fails
    good_dir = tmp_path / "good_ds"
    (good_dir / "files").mkdir(parents=True)
    (good_dir / "metadata").mkdir(parents=True)
    f_bytes = b"hello world"
    f_sha = hashlib.sha256(f_bytes).hexdigest()
    (good_dir / "files/a.txt").write_bytes(f_bytes)
    rec_bytes = json.dumps({"entity_id": "doc:1", "written_sha256": f_sha}).encode("utf-8") + b"\n"
    (good_dir / "metadata/records.jsonl").write_bytes(rec_bytes)
    entries = [
        {"path": "files/a.txt", "sha256": f_sha, "bytes": len(f_bytes)},
        {
            "path": "metadata/records.jsonl",
            "sha256": hashlib.sha256(rec_bytes).hexdigest(),
            "bytes": len(rec_bytes),
        },
    ]
    body = {"package_format_version": 1, "files": entries}
    body["manifest_sha256"] = canonical_sha256(body)
    (good_dir / "export_manifest.json").write_text(json.dumps(body), encoding="utf-8")

    assert validate_downstream_package(good_dir, output_format="directory").ready is True
    good_zip = tmp_path / "good_ds.zip"
    stream_directory_to_zip(good_dir, good_zip)
    assert validate_downstream_package(good_zip, output_format="zip").ready is True

    # Inject origin_kind into records.jsonl and re-sign -> still caught by origin_kind guard!
    bad_rec = json.dumps({"entity_id": "doc:1", "origin_kind": "sim"}).encode("utf-8") + b"\n"
    (good_dir / "metadata/records.jsonl").write_bytes(bad_rec)
    entries[1] = {
        "path": "metadata/records.jsonl",
        "sha256": hashlib.sha256(bad_rec).hexdigest(),
        "bytes": len(bad_rec),
    }
    body2 = {"package_format_version": 1, "files": entries}
    body2["manifest_sha256"] = canonical_sha256(body2)
    (good_dir / "export_manifest.json").write_text(json.dumps(body2), encoding="utf-8")
    v_leak = validate_downstream_package(good_dir, output_format="directory")
    assert v_leak.ready is False and any("origin_kind" in e for e in v_leak.errors)

    # 3. CAS streaming helper catches hash mismatch & missing blob
    cas_root = tmp_path / "cas_root"
    payload = b"streamed-binary-payload"
    sha = hashlib.sha256(payload).hexdigest()
    blob_path = cas_root / "blobs" / sha[:2] / sha[2:4] / sha
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    blob_path.write_bytes(payload)
    resolved = resolve_cas_blob_path_readonly(cas_root, sha)
    assert resolved == blob_path.resolve()
    copied_n = stream_copy_and_verify_file(resolved, tmp_path / "out_blob", expected_sha256=sha)
    assert copied_n == len(payload)
    with pytest.raises(ArchiveIntegrityError, match="SHA-256 mismatch"):
        stream_copy_and_verify_file(resolved, tmp_path / "bad_blob", expected_sha256="0" * 64)
    with pytest.raises(ArchiveIntegrityError, match="missing on disk"):
        resolve_cas_blob_path_readonly(cas_root, "f" * 64)

    # 4. Symlink file inside directory rejected by validate_downstream_package (when OS permits)
    link_target = tmp_path / "outside.txt"
    link_target.write_text("secret", encoding="utf-8")
    sym_dir = tmp_path / "sym_ds"
    sym_dir.mkdir()
    try:
        os.symlink(link_target, sym_dir / "leak.txt")
    except (OSError, NotImplementedError):
        pytest.skip("OS policy disallows creating symlinks without elevated privileges")
    v_sym = validate_downstream_package(sym_dir, output_format="directory")
    assert v_sym.ready is False and any("symlink" in e.lower() for e in v_sym.errors)


def test_release_approval_record_and_eval_package_manifest_guards(tmp_path: Path) -> None:
    """ReleaseApprovalRecord blocks mock_only for production_eval; EvalPackageManifest blocks
    mixed splits and offline verifier catches 1-byte evidence/contract tamper."""
    cid = uuid.uuid4()
    sid = uuid.uuid4()
    anchor = TaskAnchor(cid, "actor:emp_00", 4, T0, split_tag="eval_holdout")
    bundle = EvidenceBundle(
        company_id=cid,
        principal_id="actor:emp_00",
        snapshot_seq=4,
        as_of=T0,
        policy_version="v1",
        bm25_seq=4,
        embed_seq=4,
        records=(
            EvidenceRecord(
                entity_id="doc:ev_1",
                version=1,
                entity_type="document",
                title="Policy",
                parent_entity_id=None,
                parent_title="",
                commit_seq=2,
                occurred_at=T0,
                available_at=T0,
                effective_time=None,
                actor_id="actor:emp_00",
                content_sha256="c" * 64,
                binary_sha256=None,
                coverage=ReadCoverage(total_chars=24, spans=(CharSpan(0, 24),)),
                excerpts=(EvidenceExcerpt(span=CharSpan(0, 24), text="Policy text twenty-four."),),
            ),
        ),
    )
    contract = TaskContract(
        task_id="eval:t1",
        task_kind="qa_read",
        anchor=anchor,
        prompt="Summarize Policy.",
        evidence_bundle=bundle,
        valid_evidence_sets=(("doc:ev_1",),),
        expected_outcome_spec={"required_substrings": ["policy"]},
    )
    csha = contract.content_sha256()

    # mock_only rejected for production_eval, allowed for internal_regression
    with pytest.raises(ValueError, match="mock_only"):
        ReleaseApprovalRecord(
            approval_id="appr-1",
            suite_id=sid,
            case_index=0,
            task_id=contract.task_id,
            company_id=cid,
            approval_sha256=csha,
            bundle_sha256=bundle.bundle_sha256,
            approver="alice",
            authorization_scope="production_eval",
            data_provenance="synthetic_only",
            verification_kind="mock_only",
            verification_evidence_ref="run-0",
            approved_at_utc=T0,
        )

    good_rec = ReleaseApprovalRecord(
        approval_id="appr-2",
        suite_id=sid,
        case_index=0,
        task_id=contract.task_id,
        company_id=cid,
        approval_sha256=csha,
        bundle_sha256=bundle.bundle_sha256,
        approver="alice",
        authorization_scope="production_eval",
        data_provenance="synthetic_only",
        verification_kind="deterministic_sql_verified",
        verification_evidence_ref="scorecard:sha256",
        approved_at_utc=T0,
    )

    # verify_task_case_release_approval detects missing approval, stage!=verified, & bundle drift
    row_ok = TaskCaseRow(
        suite_id=sid,
        case_index=0,
        company_id=cid,
        input_sha256="d" * 64,
        stage="verified",
        claimed_by=None,
        claimed_at=None,
        bundle_json=bundle.to_dict(),
        contract_json=contract.to_dict(),
        result_json={"release_approvals": [good_rec.model_dump(mode="json")]},
        approval_sha256=csha,
    )
    assert verify_task_case_release_approval(row_ok).approved is True

    row_cleared = TaskCaseRow(**{**row_ok.__dict__, "approval_sha256": None})
    audit_cleared = verify_task_case_release_approval(row_cleared)
    assert audit_cleared.approved is False and "trigger" in audit_cleared.reason

    row_dropped = TaskCaseRow(**{**row_ok.__dict__, "stage": "dropped"})
    assert verify_task_case_release_approval(row_dropped).approved is False

    # EvalPackageManifest refuses mixed split_tag in case_fingerprints
    with pytest.raises(ExportSplitMismatchError):
        EvalPackageManifest(
            suite_id=sid,
            split_tag="train",
            company_ids=(cid,),
            case_count=1,
            cases_jsonl_sha256="e" * 64,
            cases_jsonl_bytes=10,
            approvals_jsonl_sha256="f" * 64,
            approvals_jsonl_bytes=0,
            exported_at_utc=T0,
            case_fingerprints=(
                EvalPackageCaseFingerprint(
                    case_index=0,
                    task_id="eval:t1",
                    company_id=cid,
                    split_tag="eval_holdout",
                    contract_content_sha256=csha,
                    bundle_sha256=bundle.bundle_sha256,
                    approval_sha256=csha,
                ),
            ),
        )

    # Offline verify_evaluation_task_package passes clean dir, catches 1-byte evidence tamper
    pkg_dir = tmp_path / "eval_pkg"
    (pkg_dir / "tasks").mkdir(parents=True)
    (pkg_dir / "approvals").mkdir(parents=True)
    wrapper = {
        "suite_id": str(sid),
        "case_index": 0,
        "task_id": contract.task_id,
        "company_id": str(cid),
        "split_tag": "eval_holdout",
        "runner_identity": "emp_00@TestTenant@SyntheticTenant",
        "contract_content_sha256": csha,
        "bundle_sha256": bundle.bundle_sha256,
        "approval_sha256": csha,
        "contract": contract.to_dict(),
        "evidence_bundle": bundle.to_dict(),
    }
    cases_b = (json.dumps(wrapper, sort_keys=True) + "\n").encode("utf-8")
    appr_b = (json.dumps(good_rec.model_dump(mode="json"), sort_keys=True) + "\n").encode("utf-8")
    (pkg_dir / "tasks/cases.jsonl").write_bytes(cases_b)
    (pkg_dir / "approvals/approval_records.jsonl").write_bytes(appr_b)
    man = EvalPackageManifest(
        suite_id=sid,
        split_tag="eval_holdout",
        company_ids=(cid,),
        case_count=1,
        cases_jsonl_sha256=hashlib.sha256(cases_b).hexdigest(),
        cases_jsonl_bytes=len(cases_b),
        approvals_jsonl_sha256=hashlib.sha256(appr_b).hexdigest(),
        approvals_jsonl_bytes=len(appr_b),
        approval_binding_required=True,
        exported_at_utc=T0,
        case_fingerprints=(
            EvalPackageCaseFingerprint(
                case_index=0,
                task_id=contract.task_id,
                company_id=cid,
                split_tag="eval_holdout",
                contract_content_sha256=csha,
                bundle_sha256=bundle.bundle_sha256,
                approval_sha256=csha,
            ),
        ),
    ).with_computed_sha256()
    (pkg_dir / "eval_manifest.json").write_text(
        json.dumps(man.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8"
    )
    assert verify_evaluation_task_package(pkg_dir).ready is True

    # Tamper 1 byte inside evidence title even if cases.jsonl hash in manifest is updated!
    tampered_wrapper = json.loads(cases_b.decode("utf-8"))
    tampered_wrapper["evidence_bundle"]["records"][0]["title"] = "PolicX"
    t_bytes = (json.dumps(tampered_wrapper, sort_keys=True) + "\n").encode("utf-8")
    (pkg_dir / "tasks/cases.jsonl").write_bytes(t_bytes)
    t_man = man.model_copy(
        update={
            "cases_jsonl_sha256": hashlib.sha256(t_bytes).hexdigest(),
            "cases_jsonl_bytes": len(t_bytes),
        }
    ).with_computed_sha256()
    (pkg_dir / "eval_manifest.json").write_text(
        json.dumps(t_man.model_dump(mode="json"), indent=2, sort_keys=True), encoding="utf-8"
    )
    v_tamper = verify_evaluation_task_package(pkg_dir)
    assert v_tamper.ready is False
    assert any("bundle_sha256" in e or "EvidenceBundle" in e for e in v_tamper.errors)

    # Additional failure branches in release approval & evaluation package verifiers
    row_no_contract = TaskCaseRow(**{**row_ok.__dict__, "contract_json": None})
    assert "missing contract_json" in verify_task_case_release_approval(row_no_contract).reason
    row_bad_contract = TaskCaseRow(**{**row_ok.__dict__, "contract_json": {"bad": 1}})
    assert "invalid contract_json" in verify_task_case_release_approval(row_bad_contract).reason
    row_wrong_cid = TaskCaseRow(**{**row_ok.__dict__, "company_id": uuid.uuid4()})
    assert "company_id mismatch" in verify_task_case_release_approval(row_wrong_cid).reason
    row_bad_bundle = TaskCaseRow(**{**row_ok.__dict__, "bundle_json": {"bad": 1}})
    assert "invalid bundle_json" in verify_task_case_release_approval(row_bad_bundle).reason
    other_bundle = EvidenceBundle(
        company_id=cid,
        principal_id="actor:emp_00",
        snapshot_seq=4,
        as_of=T0,
        policy_version="v1",
        bm25_seq=4,
        embed_seq=4,
        records=(),
    )
    row_bundle_disagree = TaskCaseRow(**{**row_ok.__dict__, "bundle_json": other_bundle.to_dict()})
    assert "disagrees" in verify_task_case_release_approval(row_bundle_disagree).reason
    row_wrong_sha = TaskCaseRow(**{**row_ok.__dict__, "approval_sha256": "0" * 64})
    assert verify_task_case_release_approval(row_wrong_sha).reason == "approval_sha256_mismatch"
    row_corrupt_appr = TaskCaseRow(
        **{**row_ok.__dict__, "result_json": {"release_approvals": [{"bad": True}]}}
    )
    assert (
        "corrupt_release_approval_record"
        in verify_task_case_release_approval(row_corrupt_appr).reason
    )
    drifted_rec = good_rec.model_copy(update={"bundle_sha256": "f" * 64})
    row_drift = TaskCaseRow(
        **{
            **row_ok.__dict__,
            "result_json": {"release_approvals": [drifted_rec.model_dump(mode="json")]},
        }
    )
    assert verify_task_case_release_approval(row_drift).reason == (
        "approval_record_binding_mismatch:bundle_or_contract_sha256"
    )

    # Probe 3a & 3d: missing ReleaseApprovalRecord & tampered task_id/data_provenance blocked!
    row_no_rec = TaskCaseRow(**{**row_ok.__dict__, "result_json": None})
    assert verify_task_case_release_approval(row_no_rec).reason == "missing_release_approval_record"
    assert (
        verify_task_case_release_approval(row_no_rec, require_approval_record=False).approved
        is True
    )
    tampered_prov = good_rec.model_copy(
        update={
            "task_id": "wrong:task:id",
            "data_provenance": "approved_redacted",
            "suite_id": uuid.uuid4(),
            "case_index": 7,
            "company_id": uuid.uuid4(),
        }
    )
    row_tampered_meta = TaskCaseRow(
        **{
            **row_ok.__dict__,
            "result_json": {"release_approvals": [tampered_prov.model_dump(mode="json")]},
        }
    )
    aud_tm = verify_task_case_release_approval(row_tampered_meta)
    assert aud_tm.approved is False
    for field_name in ("suite_id", "case_index", "task_id", "company_id", "data_provenance"):
        assert field_name in aud_tm.reason

    # Probe 3c: EvalPackageManifest locks cases_jsonl_path & approvals_jsonl_path literals
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        EvalPackageManifest.model_validate(
            {**man.model_dump(mode="json"), "cases_jsonl_path": "../../etc/passwd"}
        )
    with pytest.raises(ValidationError):
        EvalPackageManifest.model_validate(
            {**man.model_dump(mode="json"), "approvals_jsonl_path": "../evil.jsonl"}
        )

    # Corrupt directory / undeclared script / missing files / bad ZIP entries / NaN manifest
    assert verify_evaluation_task_package(tmp_path / "does_not_exist").ready is False
    extra_dir = tmp_path / "eval_extra"
    (extra_dir / "tasks").mkdir(parents=True)
    (extra_dir / "approvals").mkdir(parents=True)
    (extra_dir / "setup.py").write_text("evil", encoding="utf-8")
    (extra_dir / "extra.txt").write_text("x", encoding="utf-8")
    v_extra = verify_evaluation_task_package(extra_dir)
    assert v_extra.ready is False
    assert any("Undeclared" in e or "Missing" in e for e in v_extra.errors)

    nan_dir = tmp_path / "eval_nan"
    (nan_dir / "tasks").mkdir(parents=True)
    (nan_dir / "approvals").mkdir(parents=True)
    (nan_dir / "tasks/cases.jsonl").write_bytes(b"")
    (nan_dir / "approvals/approval_records.jsonl").write_bytes(b"")
    (nan_dir / "eval_manifest.json").write_text('{"x": NaN}', encoding="utf-8")
    assert verify_evaluation_task_package(nan_dir).ready is False

    # Bad evaluation ZIP: missing file, symlink entry, Zip Slip, duplicate CI member, corrupt ZIP
    assert verify_evaluation_task_package(tmp_path / "no.zip", output_format="zip").ready is False
    bad_ez = tmp_path / "bad_eval.zip"
    with zipfile.ZipFile(bad_ez, "w") as zf:
        zf.writestr("../escape.txt", b"x")
        zi = zipfile.ZipInfo("tasks/link.jsonl")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, b"/etc/passwd")
        zf.writestr("tasks/Cases.jsonl", b"a")
        zf.writestr("tasks/cases.jsonl", b"b")
        zf.writestr("extra.txt", b"c")
    v_bez = verify_evaluation_task_package(bad_ez, output_format="zip")
    assert v_bez.ready is False
    assert any("Symlink" in e for e in v_bez.errors)
    assert any("Duplicate" in e for e in v_bez.errors)
    assert any("Undeclared" in e for e in v_bez.errors)

    # Approval hash mismatch & contract tamper inside valid-manifest eval package
    appr_bad_dir = tmp_path / "eval_bad_appr"
    (appr_bad_dir / "tasks").mkdir(parents=True)
    (appr_bad_dir / "approvals").mkdir(parents=True)
    bad_w = dict(wrapper)
    bad_w["approval_sha256"] = "0" * 64
    cb2 = (json.dumps(bad_w, sort_keys=True) + "\n").encode("utf-8")
    (appr_bad_dir / "tasks/cases.jsonl").write_bytes(cb2)
    (appr_bad_dir / "approvals/approval_records.jsonl").write_bytes(appr_b)
    m2 = man.model_copy(
        update={
            "cases_jsonl_sha256": hashlib.sha256(cb2).hexdigest(),
            "cases_jsonl_bytes": len(cb2),
        }
    ).with_computed_sha256()
    (appr_bad_dir / "eval_manifest.json").write_text(
        json.dumps(m2.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
    )
    v_bad_appr = verify_evaluation_task_package(appr_bad_dir)
    assert v_bad_appr.ready is False
    assert any("Approval fingerprint mismatch" in e for e in v_bad_appr.errors)

    # Approvals JSONL byte mismatch + cases.jsonl line-count mismatch
    (appr_bad_dir / "approvals/approval_records.jsonl").write_bytes(b"tampered")
    (appr_bad_dir / "tasks/cases.jsonl").write_bytes(b"")
    v_lc = verify_evaluation_task_package(appr_bad_dir)
    assert v_lc.ready is False
    assert any("approvals/approval_records.jsonl" in e for e in v_lc.errors)
    assert any("line count" in e for e in v_lc.errors)

    # Probe 3b: garbage / forged mock_only / empty approval_records.jsonl with re-signed manifest!
    def _resign_approvals(target_dir: Path, new_appr_bytes: bytes) -> None:
        (target_dir / "tasks").mkdir(parents=True, exist_ok=True)
        (target_dir / "approvals").mkdir(parents=True, exist_ok=True)
        (target_dir / "tasks/cases.jsonl").write_bytes(cases_b)
        (target_dir / "approvals/approval_records.jsonl").write_bytes(new_appr_bytes)
        rm = man.model_copy(
            update={
                "approvals_jsonl_sha256": hashlib.sha256(new_appr_bytes).hexdigest(),
                "approvals_jsonl_bytes": len(new_appr_bytes),
            }
        ).with_computed_sha256()
        (target_dir / "eval_manifest.json").write_text(
            json.dumps(rm.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
        )

    for label, bad_appr_payload, expected_err in (
        ("empty_approvals", b"", "Missing ReleaseApprovalRecord"),
        ("garbage_non_json", b"NOT-JSON-GARBAGE\n", "Invalid ReleaseApprovalRecord"),
        (
            "forged_mock_prod",
            (
                json.dumps(
                    {
                        **good_rec.model_dump(mode="json"),
                        "verification_kind": "mock_only",
                        "authorization_scope": "production_eval",
                    }
                )
                + "\n"
            ).encode("utf-8"),
            "Invalid ReleaseApprovalRecord",
        ),
        (
            "wrong_provenance_in_file",
            (
                json.dumps(
                    {**good_rec.model_dump(mode="json"), "data_provenance": "approved_redacted"}
                )
                + "\n"
            ).encode("utf-8"),
            "data_provenance mismatch",
        ),
        (
            "duplicate_and_orphan",
            (
                json.dumps(good_rec.model_dump(mode="json"))
                + "\n"
                + json.dumps(good_rec.model_dump(mode="json"))
                + "\n"
                + json.dumps({**good_rec.model_dump(mode="json"), "case_index": 99})
                + "\n"
            ).encode("utf-8"),
            "Duplicate approval record",
        ),
    ):
        d_sub = tmp_path / f"probe3b_{label}"
        _resign_approvals(d_sub, bad_appr_payload)
        v_sub = verify_evaluation_task_package(d_sub)
        assert v_sub.ready is False, f"{label} should have failed"
        assert any(expected_err in e for e in v_sub.errors), f"{label} got {v_sub.errors}"


def test_harden_tc26_p1_prefix_collision_slug_nested_origin_symlink_and_overwrite_unit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unit proofs for Harden P1 #1, #2, #4, #5, #6 and P2 #1, #2."""
    from pgcompany.contracts.archive import (
        default_pgcompany_version,
        validate_company_slug,
    )
    from pgcompany.contracts.export import (
        contains_forbidden_key_recursive,
        strip_forbidden_keys_recursive,
    )
    from pgcompany.operations._exporter_validate import (
        check_file_directory_prefix_collisions,
    )
    from pgcompany.store._archive_parquet import (
        assert_export_dir_ready,
        commit_staged_export_dir,
        create_staging_export_dir,
    )

    # P1 #1: File vs directory prefix collision ("/reports" vs "/reports/plan.docx")
    cid = uuid.uuid4()
    snap_dir_col = DownstreamPlanSnapshot(
        header=_mk_header(cid),
        snapshot_seq=2,
        as_of=T0,
        containers=(),
        entities=(
            _mk_raw_entity("doc:f1", "/reports", path_source="path"),
            _mk_raw_entity("doc:f2", "/reports/plan.docx", path_source="path"),
            _mk_raw_entity("doc:f3", "/reports__2/nested.txt", path_source="path"),
            _mk_raw_entity(
                "doc:bin_body",
                "docs/board.pdf",
                binary_sha256="e" * 64,
            ),
        ),
        omitted_counts={},
    )
    _c, planned, loss = build_conflict_free_plan(snap_dir_col)
    fmap = {p.entity_id: p for p in planned}
    # Skips reports (dir prefix) AND reports__2 (also dir prefix) -> allocates reports__3!
    assert fmap["doc:f1"].planned_rel_path == "reports__3"
    assert fmap["doc:f1"].path_renamed is True
    assert fmap["doc:f1"].rename_reason == "file_vs_directory_prefix_collision"
    assert fmap["doc:f2"].planned_rel_path == "reports/plan.docx"
    assert check_file_directory_prefix_collisions([p.planned_rel_path for p in planned]) == []
    assert check_file_directory_prefix_collisions(["files/reports", "files/reports/plan.docx"])

    # P1 #1 validator: ZIP containing both files/reports and files/reports/plan.docx is rejected!
    col_zip = tmp_path / "dir_col.zip"
    with zipfile.ZipFile(col_zip, "w") as zf:
        zf.writestr("files/reports", b"file-bytes")
        zf.writestr("files/reports/plan.docx", b"nested-bytes")
    _m, z_errs = validate_zip_members_safe(col_zip)
    assert any("prefix collision" in e.lower() for e in z_errs)

    # P1 #5: Shadowed body_text honestly recorded & recursive origin_kind stripping/detection
    assert any(
        it.item_id == "entity_versions.body_text_shadowed_by_binary_blob" and it.count == 1
        for it in loss.omitted_items
    )
    nested_meta = {
        "safe": 1,
        "origin_kind": "top",
        "nested": {"origin_kind": "control_plane", "ok": [{"origin_kind": "deep", "v": 2}]},
    }
    assert contains_forbidden_key_recursive(nested_meta) is True
    cleaned = strip_forbidden_keys_recursive(nested_meta)
    assert contains_forbidden_key_recursive(cleaned) is False
    assert cleaned == {"safe": 1, "nested": {"ok": [{"v": 2}]}}

    # Verify validate_downstream_package catches nested metadata.nested.origin_kind!
    nested_dir = tmp_path / "nested_origin_ds"
    (nested_dir / "metadata").mkdir(parents=True)
    bad_rec = (
        json.dumps({"entity_id": "doc:1", "metadata": {"nested": {"origin_kind": "secret"}}}) + "\n"
    ).encode("utf-8")
    (nested_dir / "metadata/records.jsonl").write_bytes(bad_rec)
    m_entries = [
        {
            "path": "metadata/records.jsonl",
            "sha256": hashlib.sha256(bad_rec).hexdigest(),
            "bytes": len(bad_rec),
        }
    ]
    m_body: dict[str, object] = {"package_format_version": 1, "files": m_entries}
    m_body["manifest_sha256"] = canonical_sha256(m_body)
    (nested_dir / "export_manifest.json").write_text(json.dumps(m_body), encoding="utf-8")
    v_nested = validate_downstream_package(nested_dir, output_format="directory")
    assert v_nested.ready is False and any("origin_kind" in e for e in v_nested.errors)

    # P1 #4: Single-segment validate_company_slug blocks multi-segment & scripts
    assert validate_company_slug("acme-software-500-q1") == "acme-software-500-q1"
    for bad_slug in (
        "",
        "acme/sub",
        "acme\\sub",
        ".hidden",
        "acme.",
        "acme ",
        "a:b",
        "setup.py",
        "run.sh",
    ):
        with pytest.raises(ArchiveSecurityError):
            validate_company_slug(bad_slug)

    # P1 #2: resolve_cas_blob_path_readonly checks is_symlink() BEFORE .resolve()!
    real_cas = tmp_path / "real_cas"
    payload = b"cas-symlink-probe-bytes"
    sha = hashlib.sha256(payload).hexdigest()
    bpath = real_cas / "blobs" / sha[:2] / sha[2:4] / sha
    bpath.parent.mkdir(parents=True, exist_ok=True)
    bpath.write_bytes(payload)

    sym_cas = tmp_path / "sym_cas"
    try:
        os.symlink(real_cas, sym_cas, target_is_directory=True)
        with pytest.raises(ArchiveSecurityError, match="must not be a symlink"):
            resolve_cas_blob_path_readonly(sym_cas, sha)
    except (OSError, NotImplementedError):
        # Fallback deterministic verification when OS policy blocks symlink creation
        orig_is_symlink = Path.is_symlink

        def _fake_root_sym(self: Path) -> bool:
            return self == real_cas or orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake_root_sym)
        with pytest.raises(ArchiveSecurityError, match="must not be a symlink"):
            resolve_cas_blob_path_readonly(real_cas, sha)
        monkeypatch.undo()

    # Also test intermediate directory symlink check (blobs/<aa>) deterministically
    blobs_aa = real_cas / "blobs" / sha[:2]
    orig_is_sym = Path.is_symlink

    def _fake_mid_sym(self: Path) -> bool:
        return self == blobs_aa or orig_is_sym(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_mid_sym)
    with pytest.raises(ArchiveSecurityError, match="must not be a symlink"):
        resolve_cas_blob_path_readonly(real_cas, sha)
    monkeypatch.undo()

    # P2 #1 & #2: dynamic version + safe non-empty directory overwrite
    assert default_pgcompany_version()
    out_dir = tmp_path / "reexport_dir"
    out_dir.mkdir()
    (out_dir / "stale.txt").write_text("old", encoding="utf-8")
    with pytest.raises(ArchiveIntegrityError, match="non-empty"):
        assert_export_dir_ready(out_dir, overwrite=False)
    stage = create_staging_export_dir(out_dir)
    (stage / "fresh.txt").write_text("new", encoding="utf-8")
    commit_staged_export_dir(stage, out_dir, overwrite=True)
    assert (out_dir / "fresh.txt").is_file() and not (out_dir / "stale.txt").exists()

    # Additional real failure branches in _exporter_validate & _eval_package_verify
    from pgcompany.operations._exporter_validate import validate_native_archive_dir_and_zip

    not_a_zip = tmp_path / "corrupt.zip"
    not_a_zip.write_bytes(b"not-a-zip-header")
    assert validate_downstream_package(not_a_zip, output_format="zip").ready is False
    assert verify_evaluation_task_package(not_a_zip, output_format="zip").ready is False

    no_man_zip = tmp_path / "no_man.zip"
    with zipfile.ZipFile(no_man_zip, "w") as zf:
        zf.writestr("files/hello.txt", b"hi")
    assert validate_downstream_package(no_man_zip, output_format="zip").ready is False
    assert (
        validate_native_archive_dir_and_zip(tmp_path / "missing_arch", zip_path=no_man_zip).ready
        is False
    )

    # Corrupt downstream manifest (NaN + sha mismatch + missing/corrupt records.jsonl)
    bad_ds = tmp_path / "bad_ds_dir"
    (bad_ds / "metadata").mkdir(parents=True)
    (bad_ds / "export_manifest.json").write_text('{"x": NaN}', encoding="utf-8")
    assert validate_downstream_package(bad_ds, output_format="directory").ready is False

    bad_ds2 = tmp_path / "bad_ds_dir2"
    (bad_ds2 / "metadata").mkdir(parents=True)
    (bad_ds2 / "metadata/records.jsonl").write_text("{not-json\n", encoding="utf-8")
    (bad_ds2 / "export_manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": "metadata/records.jsonl",
                        "sha256": "0" * 64,
                        "bytes": 1,
                    },
                    {"path": "files/missing.txt", "sha256": "0" * 64, "bytes": 1},
                ],
                "manifest_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    v_bd2 = validate_downstream_package(bad_ds2, output_format="directory")
    assert v_bd2.ready is False
    assert any("manifest_sha256 mismatch" in e for e in v_bd2.errors)
    assert any("Corrupt JSON line" in e for e in v_bd2.errors)

    # Native archive ZIP with forbidden table & undeclared file
    forb_zip = tmp_path / "forb_native.zip"
    with zipfile.ZipFile(forb_zip, "w") as zf:
        zf.writestr("tables/task_cases.parquet", b"leak")
    v_fz = validate_native_archive_dir_and_zip(tmp_path / "missing_arch2", zip_path=forb_zip)
    assert v_fz.ready is False and any("Forbidden table" in e for e in v_fz.errors)

    # Eval package: non-UTF8 approvals, wrong suite_id approval, and approval_binding_required=False
    bad_utf8_dir = tmp_path / "eval_bad_utf8"
    (bad_utf8_dir / "tasks").mkdir(parents=True)
    (bad_utf8_dir / "approvals").mkdir(parents=True)
    bad_u8 = b"\xff\xfe\x00"
    anchor2 = TaskAnchor(cid, "actor:emp_00", 2, T0, split_tag="train")
    c2 = TaskContract(
        task_id="eval:u8",
        task_kind="qa_read",
        anchor=anchor2,
        prompt="Check u8.",
        expected_outcome_spec={"required_substrings": ["ok"]},
    )
    c2_sha = c2.content_sha256()
    w2 = {
        "suite_id": str(cid),
        "case_index": 0,
        "task_id": c2.task_id,
        "company_id": str(cid),
        "split_tag": "train",
        "runner_identity": "actor:emp_00",
        "contract_content_sha256": c2_sha,
        "bundle_sha256": None,
        "approval_sha256": c2_sha,
        "contract": c2.to_dict(),
        "evidence_bundle": None,
    }
    cb_u8 = (json.dumps(w2, sort_keys=True) + "\n").encode("utf-8")
    (bad_utf8_dir / "tasks/cases.jsonl").write_bytes(cb_u8)
    (bad_utf8_dir / "approvals/approval_records.jsonl").write_bytes(bad_u8)
    m_u8 = EvalPackageManifest(
        suite_id=cid,
        split_tag="train",
        company_ids=(cid,),
        case_count=1,
        cases_jsonl_sha256=hashlib.sha256(cb_u8).hexdigest(),
        cases_jsonl_bytes=len(cb_u8),
        approvals_jsonl_sha256=hashlib.sha256(bad_u8).hexdigest(),
        approvals_jsonl_bytes=len(bad_u8),
        approval_binding_required=False,
        exported_at_utc=T0,
        case_fingerprints=(
            EvalPackageCaseFingerprint(
                case_index=0,
                task_id=c2.task_id,
                company_id=cid,
                split_tag="train",
                contract_content_sha256=c2_sha,
            ),
        ),
    ).with_computed_sha256()
    (bad_utf8_dir / "eval_manifest.json").write_text(
        json.dumps(m_u8.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
    )
    v_u8 = verify_evaluation_task_package(bad_utf8_dir)
    assert v_u8.ready is False and any("UTF-8" in e for e in v_u8.errors)

    # Wrong suite_id + inconsistent approval when approval_binding_required=False
    wrong_suite_appr = (
        json.dumps(
            ReleaseApprovalRecord(
                approval_id="appr-ws",
                suite_id=uuid.uuid4(),
                case_index=0,
                task_id=c2.task_id,
                company_id=cid,
                approval_sha256=c2_sha,
                bundle_sha256=None,
                approver="alice",
                authorization_scope="internal_regression",
                data_provenance="synthetic_only",
                verification_kind="deterministic_sql_verified",
                verification_evidence_ref="ref-ws",
                approved_at_utc=T0,
            ).model_dump(mode="json")
        )
        + "\n"
        + json.dumps(
            ReleaseApprovalRecord(
                approval_id="appr-incons",
                suite_id=cid,
                case_index=0,
                task_id=c2.task_id,
                company_id=uuid.uuid4(),
                approval_sha256=c2_sha,
                bundle_sha256=None,
                approver="alice",
                authorization_scope="internal_regression",
                data_provenance="synthetic_only",
                verification_kind="deterministic_sql_verified",
                verification_evidence_ref="ref-incons",
                approved_at_utc=T0,
            ).model_dump(mode="json")
        )
        + "\n"
    ).encode("utf-8")
    (bad_utf8_dir / "approvals/approval_records.jsonl").write_bytes(wrong_suite_appr)
    m_u8_2 = m_u8.model_copy(
        update={
            "approvals_jsonl_sha256": hashlib.sha256(wrong_suite_appr).hexdigest(),
            "approvals_jsonl_bytes": len(wrong_suite_appr),
        }
    ).with_computed_sha256()
    (bad_utf8_dir / "eval_manifest.json").write_text(
        json.dumps(m_u8_2.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
    )
    v_ws = verify_evaluation_task_package(bad_utf8_dir)
    assert v_ws.ready is False
    assert any("suite_id=" in e for e in v_ws.errors)
    assert any("Inconsistent ReleaseApprovalRecord" in e for e in v_ws.errors)
