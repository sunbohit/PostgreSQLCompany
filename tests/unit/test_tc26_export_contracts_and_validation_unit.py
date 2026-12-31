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
        "approval_record_bundle_or_contract_drift"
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
