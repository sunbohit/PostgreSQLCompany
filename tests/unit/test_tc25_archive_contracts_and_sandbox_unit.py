"""Offline unit tests for TC-25 archive contracts, monotonicity, security, & parser sandbox."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from pgcompany.contracts.archive import (
    AUTHORITATIVE_ARCHIVE_TABLES,
    BUILTIN_DOMAIN_PACK_VERSIONS,
    ArchiveCompatibilityError,
    ArchiveFileEntry,
    ArchiveIntegrityError,
    ArchiveSecurityError,
    BulkCopyMonotonicityError,
    CasPackMeta,
    EmbeddingSidecarMeta,
    EnterpriseArchiveManifest,
    validate_archive_member_path,
    validate_safe_relative_path,
)
from pgcompany.domains import build_default_registry
from pgcompany.store._archive_verify import (
    check_domain_pack_compatibility,
    iter_remapped_rows,
    resolve_installed_pack_versions,
)
from pgcompany.store._parser_sandbox import (
    BuiltinTextDocumentParser,
    IsolatedParserSandbox,
    ParserSandboxError,
    _load_trusted_parser_factory,
    _read_frame,
    _worker_main,
    _write_frame,
    get_process_rss_bytes,
)
from pgcompany.store.archive_importer import verify_enterprise_archive
from pgcompany.store.bulk_copy import (
    HalfvecValue,
    _coerce_tstzrange,
    _coerce_value,
    iter_validated_entity_versions,
)


def _make_ev_row(
    cid: uuid.UUID,
    eid: str,
    ver: int,
    seq: int,
    avail: datetime,
) -> tuple[object, ...]:
    sha = hashlib.sha256(f"{eid}:{ver}".encode()).hexdigest()
    return (
        cid,
        eid,
        ver,
        "document",
        None,
        seq,
        avail,
        avail,
        None,
        None,
        None,
        [1],
        "import",
        "actor:a",
        "internal",
        f"Title {eid}",
        "Body text",
        {},
        None,
        sha,
        f"cmd:{eid}:{ver}",
        False,
    )


def _write_minimal_fake_archive(root: Path) -> EnterpriseArchiveManifest:
    root.mkdir(parents=True, exist_ok=True)
    (root / "tables").mkdir(exist_ok=True)
    entries: list[ArchiveFileEntry] = []
    for tbl in AUTHORITATIVE_ARCHIVE_TABLES:
        rel = f"tables/{tbl}.parquet"
        payload = f"stub-parquet-{tbl}".encode()
        (root / rel).write_bytes(payload)
        entries.append(
            ArchiveFileEntry(
                path=rel,
                sha256=hashlib.sha256(payload).hexdigest(),
                bytes=len(payload),
                rows=0,
            )
        )
    blob_data = b"hello binary attachment bytes"
    blob_sha = hashlib.sha256(blob_data).hexdigest()
    blob_rel = f"cas/blobs/{blob_sha[:2]}/{blob_sha[2:4]}/{blob_sha}"
    (root / blob_rel).parent.mkdir(parents=True, exist_ok=True)
    (root / blob_rel).write_bytes(blob_data)
    entries.append(
        ArchiveFileEntry(path=blob_rel, sha256=blob_sha, bytes=len(blob_data), rows=None)
    )

    manifest = EnterpriseArchiveManifest(
        pgcompany_version="0.1.1",
        alembic_revision="0011_overlay_truncate_lock",
        company_id=uuid.uuid4(),
        company_slug="unit-stub-org",
        org_name="Unit Stub Org",
        domain_pack="knowledge_collab",
        domain_pack_ver="0.1.0",
        policy_version="v1",
        lifecycle_state="finished",
        split_tag="train",
        final_snapshot_seq=10,
        sim_clock_utc=datetime(2026, 9, 15, 13, 0, tzinfo=UTC),
        actor_counts={"internal": 2, "external": 0},
        entity_version_count=0,
        files=tuple(sorted(entries, key=lambda e: e.path)),
    ).with_computed_sha256()
    (root / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest


def test_path_and_archive_member_security_whitelist() -> None:
    assert validate_safe_relative_path("docs/report_q4.pdf") == "docs/report_q4.pdf"
    assert validate_archive_member_path("manifest.json") == "manifest.json"
    assert validate_archive_member_path("tables/entity_versions.parquet") == (
        "tables/entity_versions.parquet"
    )
    assert validate_archive_member_path("embeddings/search_chunks_384d.parquet") == (
        "embeddings/search_chunks_384d.parquet"
    )
    sha = "a1b2" + ("0" * 60)
    assert validate_archive_member_path(f"cas/blobs/a1/b2/{sha}") == f"cas/blobs/a1/b2/{sha}"

    bad_paths = (
        "",
        "../evil.txt",
        "docs/../../etc/passwd",
        "/etc/passwd",
        "C:/Windows/win.ini",
        "docs/file.txt:evil_ads",
        "setup.py ",
        "evil.bat.",
        "dir /note.txt",
        "shortcut.lnk",
        "exploit.hta",
        "registry.reg",
        "applet.jar",
        "docs/foo\x00bar.txt",
        "setup.py",
        "subdir/setup.py",
        "scripts/exploit.sh",
        "payload.bat",
        "malware.exe",
        "tables/task_cases.parquet",
        "tables/control_interventions.parquet",
        "tables/action_ledger.parquet",
        "tables/unknown_table.parquet",
        f"cas/blobs/ff/ee/{sha}",  # prefix mismatch
        "random_extra_file.txt",
    )
    for bp in bad_paths:
        with pytest.raises(ArchiveSecurityError):
            validate_archive_member_path(bp)

    # Also verify BUILTIN_DOMAIN_PACK_VERSIONS stays in lockstep with build_default_registry()
    reg = build_default_registry()
    assert {pid: reg.get(pid).pack_version for pid in reg.list_packs()} == dict(
        BUILTIN_DOMAIN_PACK_VERSIONS
    )


def test_manifest_sha256_verify_and_tamper_detection() -> None:
    sha = "a" * 64
    manifest = EnterpriseArchiveManifest(
        pgcompany_version="0.1.1",
        alembic_revision="0011_overlay_truncate_lock",
        company_id=uuid.uuid4(),
        company_slug="test-co",
        org_name="Test Co",
        domain_pack="knowledge_collab",
        domain_pack_ver="0.1.0",
        policy_version="v1",
        split_tag="train",
        final_snapshot_seq=5,
        sim_clock_utc=datetime(2026, 9, 15, 13, 0, tzinfo=UTC),
        actor_counts={"internal": 4, "external": 1},
        entity_version_count=10,
        files=(ArchiveFileEntry(path="tables/companies.parquet", sha256=sha, bytes=12, rows=1),),
    ).with_computed_sha256()

    manifest.verify_manifest_sha256()
    manifest.verify_manifest_sha256(expected_sha256=manifest.manifest_sha256)

    tampered = manifest.model_copy(update={"final_snapshot_seq": 999})
    with pytest.raises(ArchiveIntegrityError, match="manifest_sha256 mismatch"):
        tampered.verify_manifest_sha256()

    with pytest.raises(ArchiveIntegrityError, match="registry digest"):
        manifest.verify_manifest_sha256(expected_sha256="b" * 64)


def test_verify_enterprise_archive_rejects_scripts_traversal_and_1byte_tamper(
    tmp_path: Path,
) -> None:
    # 1. Valid archive passes
    valid_dir = tmp_path / "valid"
    manifest = _write_minimal_fake_archive(valid_dir)
    verified = verify_enterprise_archive(
        valid_dir, expected_manifest_sha256=manifest.manifest_sha256
    )
    assert verified.company_id == manifest.company_id

    # 2. Planting unknown setup.py script -> ArchiveSecurityError
    script_dir = tmp_path / "with_setup"
    _write_minimal_fake_archive(script_dir)
    (script_dir / "setup.py").write_text("print('pwned')\n", encoding="utf-8")
    with pytest.raises(ArchiveSecurityError, match="script"):
        verify_enterprise_archive(script_dir)

    # 3. Manifest declaring ../evil -> ArchiveSecurityError
    trav_dir = tmp_path / "with_traversal"
    _write_minimal_fake_archive(trav_dir)
    m_obj = json.loads((trav_dir / "manifest.json").read_text(encoding="utf-8"))
    m_obj["files"].append({"path": "../evil.parquet", "sha256": "a" * 64, "bytes": 1, "rows": 0})
    (trav_dir / "manifest.json").write_text(json.dumps(m_obj), encoding="utf-8")
    with pytest.raises(ArchiveSecurityError, match="traversal"):
        verify_enterprise_archive(trav_dir)

    # 4. 1-byte tamper in Parquet file -> ArchiveIntegrityError
    pq_tamper = tmp_path / "pq_tamper"
    _write_minimal_fake_archive(pq_tamper)
    ev_file = pq_tamper / "tables/entity_versions.parquet"
    orig = bytearray(ev_file.read_bytes())
    orig[0] ^= 0x01
    ev_file.write_bytes(bytes(orig))
    with pytest.raises(ArchiveIntegrityError, match="SHA-256 tamper"):
        verify_enterprise_archive(pq_tamper)

    # 5. 1-byte tamper in CAS blob file -> ArchiveIntegrityError
    cas_tamper = tmp_path / "cas_tamper"
    m_cas = _write_minimal_fake_archive(cas_tamper)
    cas_entry = next(e for e in m_cas.files if e.path.startswith("cas/blobs/"))
    cas_file = cas_tamper / cas_entry.path
    c_bytes = bytearray(cas_file.read_bytes())
    c_bytes[-1] ^= 0x01
    cas_file.write_bytes(bytes(c_bytes))
    with pytest.raises(ArchiveIntegrityError, match="SHA-256 tamper"):
        verify_enterprise_archive(cas_tamper)


def test_iter_validated_entity_versions_enforces_strict_monotonicity() -> None:
    cid = uuid.uuid4()
    t0 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1 = t0 + timedelta(minutes=5)

    good = [
        _make_ev_row(cid, "doc:a_lower", 1, 1, t0),
        _make_ev_row(cid, "doc:a_lower", 2, 3, t1),
        # PG en_US.utf8 orders 'doc:a_lower' < 'doc:B_upper' even though Python ASCII has 'B' < 'a'
        _make_ev_row(cid, "doc:B_upper", 1, 2, t0),
    ]
    assert len(list(iter_validated_entity_versions(good))) == 3

    # Out-of-order version (v2 before v1)
    with pytest.raises(BulkCopyMonotonicityError, match="starts at version=2"):
        list(iter_validated_entity_versions([_make_ev_row(cid, "doc:a", 2, 2, t1)]))

    # Non-contiguous / interleaved entity_id versions MUST still be rejected!
    with pytest.raises(BulkCopyMonotonicityError, match="non-contiguous"):
        list(
            iter_validated_entity_versions(
                [
                    _make_ev_row(cid, "doc:a", 1, 1, t0),
                    _make_ev_row(cid, "doc:B", 1, 2, t0),
                    _make_ev_row(cid, "doc:a", 2, 3, t1),
                ]
            )
        )

    # Non-increasing commit_seq
    with pytest.raises(BulkCopyMonotonicityError, match="commit_seq"):
        list(
            iter_validated_entity_versions(
                [_make_ev_row(cid, "doc:a", 1, 5, t0), _make_ev_row(cid, "doc:a", 2, 5, t1)]
            )
        )

    # Regressing available_at
    with pytest.raises(BulkCopyMonotonicityError, match="available_at"):
        list(
            iter_validated_entity_versions(
                [_make_ev_row(cid, "doc:a", 1, 1, t1), _make_ev_row(cid, "doc:a", 2, 2, t0)]
            )
        )


def test_isolated_parser_sandbox_reuses_worker_and_recycles_on_rss_high_watermark() -> None:
    builtin = BuiltinTextDocumentParser()
    assert builtin.parser_version == "builtin-text-v1"

    # 1. Resident worker reuses same child PID across multiple files when below RSS ceiling
    with IsolatedParserSandbox(max_rss_bytes=405 * 1024 * 1024) as sb:
        r1, tel1 = sb.parse_bytes_with_telemetry(
            b"Quarterly revenue memo\r\nLine 2", mime_type="text/plain", filename="q4.txt"
        )
        r2, tel2 = sb.parse_bytes_with_telemetry(
            b"Second document body", mime_type="text/markdown", filename="spec.md"
        )
        assert r1.extracted_text == "Quarterly revenue memo\nLine 2"
        assert r2.extracted_text == "Second document body"
        assert tel1.worker_pid == tel2.worker_pid
        assert sb.spawn_count == 1
        assert sb.recycle_count == 0

    # 2. Low max_rss_bytes (1 byte) deterministically triggers automatic child process recycle!
    with IsolatedParserSandbox(max_rss_bytes=1) as sb_low:
        _p1, t_first = sb_low.parse_bytes_with_telemetry(
            b"File A", mime_type="text/plain", filename="a.txt"
        )
        assert t_first.recycled_after is True
        assert sb_low.recycle_count == 1
        _p2, t_second = sb_low.parse_bytes_with_telemetry(
            b"File B", mime_type="text/plain", filename="b.txt"
        )
        assert t_second.worker_pid != t_first.worker_pid
        assert sb_low.spawn_count == 2
        assert sb_low.recycle_count == 2

    # 3. Untrusted factory spec fails closed
    with pytest.raises(ValueError, match="parser_factory_spec"):
        IsolatedParserSandbox(parser_factory_spec="os.system('evil')")

    # 4. Non-existent factory fails handshake cleanly with ParserSandboxError
    with (
        IsolatedParserSandbox(parser_factory_spec="pgcompany.store._nonexistent:fn") as sb_bad,
        pytest.raises(ParserSandboxError, match="handshake"),
    ):
        sb_bad.parse_bytes(b"x", mime_type="text/plain", filename="x.txt")


def test_core_modules_import_without_pyarrow_installed() -> None:
    """Subprocess proof: TC-25 store/contracts modules import cleanly with pyarrow absent."""
    code = (
        "import sys; sys.modules['pyarrow'] = None; "
        "import pgcompany.contracts.archive, pgcompany.store.bulk_copy, "
        "pgcompany.store.archive_importer, pgcompany.store._parser_sandbox, "
        "pgcompany.store.corpus_importer"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Core zero-pyarrow import failed: {proc.stderr}"


def test_iter_remapped_rows_blocks_cross_company_row_smuggling() -> None:
    src_cid = uuid.uuid4()
    other_cid = uuid.uuid4()
    dst_cid = uuid.uuid4()
    smuggled_actor: tuple[object, ...] = (
        other_cid,
        "actor:evil",
        "internal",
        "Evil",
        "",
        "UTC",
        {},
        {},
        True,
    )
    with pytest.raises(ArchiveIntegrityError, match="Cross-company row smuggling"):
        list(
            iter_remapped_rows(
                "actors",
                [smuggled_actor],
                source_company_id=src_cid,
                target_company_id=dst_cid,
                remapped=True,
            )
        )
    # Also blocked even when remapped=False!
    with pytest.raises(ArchiveIntegrityError, match="Cross-company row smuggling"):
        list(
            iter_remapped_rows(
                "actors",
                [smuggled_actor],
                source_company_id=src_cid,
                target_company_id=src_cid,
                remapped=False,
            )
        )


def test_bulk_copy_coercion_and_sandbox_framing_edges() -> None:
    import io

    t0 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1 = t0 + timedelta(hours=1)
    rg_tuple = _coerce_tstzrange((t0, t1))
    assert rg_tuple is not None and rg_tuple.lower == t0 and rg_tuple.upper == t1
    rg_map = _coerce_tstzrange({"lower": t0.isoformat(), "upper": t1.isoformat(), "bounds": "[)"})
    assert rg_map is not None and rg_map.lower == t0
    rg_str = _coerce_tstzrange(f"[{t0.isoformat()},{t1.isoformat()})")
    assert rg_str is not None and rg_str.upper == t1
    rg_empty = _coerce_tstzrange("empty")
    assert rg_empty is not None and rg_empty.isempty
    rg_unb_hi = _coerce_tstzrange(f"[{t0.isoformat()},)")
    assert rg_unb_hi is not None and rg_unb_hi.lower == t0 and rg_unb_hi.upper is None
    rg_unb_lo = _coerce_tstzrange(f"(,{t1.isoformat()}]")
    assert rg_unb_lo is not None and rg_unb_lo.lower is None and rg_unb_lo.upper == t1
    with pytest.raises(TypeError, match="tstzrange"):
        _coerce_tstzrange(12345)

    hv = _coerce_value("halfvec", "[0.1, -0.2, 0.3]")
    assert isinstance(hv, HalfvecValue) and len(hv.values) == 3
    hv_empty = _coerce_value("halfvec", "[]")
    assert isinstance(hv_empty, HalfvecValue) and hv_empty.values == ()
    with pytest.raises(ValueError, match="Unsupported COPY BINARY"):
        _coerce_value("xml", "<a/>")

    # Sandbox framing roundtrip & EOF/bad-factory checks
    buf = io.BytesIO()
    _write_frame(buf, {"op": "hello", "n": 1})
    buf.seek(0)
    assert _read_frame(buf) == {"op": "hello", "n": 1}
    with pytest.raises(EOFError):
        _read_frame(io.BytesIO(b""))

    plugin = _load_trusted_parser_factory(
        "pgcompany.store._parser_sandbox:builtin_text_parser_factory"
    )
    assert plugin.parser_version == "builtin-text-v1"
    with pytest.raises(ValueError, match="Invalid parser_factory_spec"):
        _load_trusted_parser_factory("not_a_factory_spec")


def test_parser_sandbox_worker_main_in_process_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import io

    assert _worker_main([]) == 2

    in_buf = io.BytesIO()
    _write_frame(in_buf, {"op": "hello"})
    _write_frame(
        in_buf,
        {
            "op": "parse",
            "mime_type": "text/plain",
            "filename": "hello.txt",
            "data_b64": base64.b64encode(b"Hello from in-process worker").decode("ascii"),
        },
    )
    _write_frame(in_buf, {"op": "bogus_op"})
    in_buf.seek(0)
    out_buf = io.BytesIO()

    class _FakePipe:
        def __init__(self, b: io.BytesIO) -> None:
            self.buffer = b

    monkeypatch.setattr(sys, "stdin", _FakePipe(in_buf))
    monkeypatch.setattr(sys, "stdout", _FakePipe(out_buf))
    rc = _worker_main(["--factory", "pgcompany.store._parser_sandbox:builtin_text_parser_factory"])
    assert rc == 0
    out_buf.seek(0)
    r_hello = _read_frame(out_buf)
    r_parse = _read_frame(out_buf)
    r_bogus = _read_frame(out_buf)
    assert r_hello["ok"] is True and r_hello["parser_version"] == "builtin-text-v1"
    assert r_parse["ok"] is True and r_parse["extracted_text"] == "Hello from in-process worker"
    assert r_bogus["ok"] is False and "Unknown op" in r_bogus["error"]


def test_p0_parser_sandbox_timeout_stderr_flood_stdout_print_and_crash_recovery() -> None:
    """P0 #1: HungParser times out cleanly (<3.5s, 0 deadlock); 144KiB stderr & print() safe."""
    # 1. HungParser with 0.8s timeout MUST NOT deadlock parent & MUST respawn cleanly!
    with IsolatedParserSandbox(
        parser_factory_spec="tests.unit._tc25_noisy_parsers:hung_parser_factory",
        per_file_timeout_seconds=0.8,
    ) as sb_hang:
        t0 = time.monotonic()
        with pytest.raises(ParserSandboxError, match="timed out"):
            sb_hang.parse_bytes(b"slow", mime_type="text/plain", filename="hang.txt")
        elapsed = time.monotonic() - t0
        assert elapsed < 3.5, f"HungParser kill took {elapsed:.2f}s (deadlock risk!)"
        assert sb_hang.recycle_count >= 1
        # Fresh worker respawns and succeeds immediately on next non-hanging file
        ok_res = sb_hang.parse_bytes(b"recovered!", mime_type="text/plain", filename="ok.txt")
        assert ok_res.extracted_text == "recovered!"
        assert sb_hang.spawn_count == 2

    # 2. 144 KiB stderr flood (> OS pipe buffer) completes cleanly with bounded stderr_tail!
    with IsolatedParserSandbox(
        parser_factory_spec="tests.unit._tc25_noisy_parsers:stderr_flood_parser_factory",
        per_file_timeout_seconds=5.0,
    ) as sb_err:
        res_err = sb_err.parse_bytes(b"clean payload", mime_type="text/plain", filename="noisy.txt")
        assert res_err.extracted_text == "clean payload"
        assert "WARNING pdfminer" in sb_err.stderr_tail

    # 3. Python print() + C-level os.write(1, ...) never corrupts binary protocol frames!
    with IsolatedParserSandbox(
        parser_factory_spec="tests.unit._tc25_noisy_parsers:stdout_print_parser_factory",
        per_file_timeout_seconds=5.0,
    ) as sb_out:
        res_out = sb_out.parse_bytes(b"1234567890", mime_type="text/plain", filename="banner.txt")
        assert res_out.extracted_text == "1234567890"
    assert "PDF library banner notice" in sb_out.stderr_tail
    assert "C-EXTENSION FD1 BANNER NOTICE" in sb_out.stderr_tail

    # 4. Hard child crash (os._exit(9)) surfaces cleanly and respawns fresh worker on retry!
    with IsolatedParserSandbox(
        parser_factory_spec="tests.unit._tc25_noisy_parsers:crashing_parser_factory",
        per_file_timeout_seconds=5.0,
    ) as sb_crash:
        with pytest.raises(ParserSandboxError, match="crashed"):
            sb_crash.parse_bytes(b"boom", mime_type="text/plain", filename="segfault.txt")
        res_after = sb_crash.parse_bytes(b"alive", mime_type="text/plain", filename="good.txt")
        assert res_after.extracted_text == "alive"
        assert sb_crash.spawn_count == 2


def test_p1_manifest_rejects_null_parquet_rows_and_inconsistent_sidecar_or_cas() -> None:
    """P1 #3: Parquet rows=None, missing sidecar when included=True, or CAS count drift fail."""
    sha = "a" * 64
    with pytest.raises(ValueError, match="non-null rows count"):
        ArchiveFileEntry(path="tables/actors.parquet", sha256=sha, bytes=10, rows=None)

    base_files = (ArchiveFileEntry(path="tables/companies.parquet", sha256=sha, bytes=10, rows=1),)
    # embedding_sidecar.included=True without embeddings/*.parquet -> ValueError
    with pytest.raises(ValueError, match="search_chunks_384d.parquet"):
        EnterpriseArchiveManifest(
            pgcompany_version="0.1.1",
            alembic_revision="0011_overlay_truncate_lock",
            company_id=uuid.uuid4(),
            company_slug="bad-sidecar",
            org_name="Bad Sidecar",
            domain_pack="knowledge_collab",
            domain_pack_ver="0.1.0",
            policy_version="v1",
            split_tag="train",
            final_snapshot_seq=1,
            sim_clock_utc=datetime(2026, 9, 15, 13, 0, tzinfo=UTC),
            actor_counts={"internal": 1, "external": 0},
            entity_version_count=0,
            embedding_sidecar=EmbeddingSidecarMeta(included=True, chunk_count=1),
            files=base_files,
        )

    # cas_pack.included=True with blob_count mismatch -> ValueError
    with pytest.raises(ValueError, match="cas_pack.blob_count"):
        EnterpriseArchiveManifest(
            pgcompany_version="0.1.1",
            alembic_revision="0011_overlay_truncate_lock",
            company_id=uuid.uuid4(),
            company_slug="bad-cas",
            org_name="Bad CAS",
            domain_pack="knowledge_collab",
            domain_pack_ver="0.1.0",
            policy_version="v1",
            split_tag="train",
            final_snapshot_seq=1,
            sim_clock_utc=datetime(2026, 9, 15, 13, 0, tzinfo=UTC),
            actor_counts={"internal": 1, "external": 0},
            entity_version_count=0,
            cas_pack=CasPackMeta(included=True, blob_count=2, total_bytes=100),
            files=base_files,
        )


def test_archive_verify_and_sandbox_error_edge_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover fail-closed error paths in _archive_verify & _parser_sandbox (per-file >= 85%)."""
    import io
    import struct

    # --- _archive_verify error paths ---
    with pytest.raises(ArchiveIntegrityError, match="does not exist"):
        verify_enterprise_archive(tmp_path / "missing_dir")

    a_file = tmp_path / "not_a_dir.txt"
    a_file.write_text("x", encoding="utf-8")
    with pytest.raises(ArchiveSecurityError, match="real directory"):
        verify_enterprise_archive(a_file)

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(ArchiveIntegrityError, match="missing required manifest.json"):
        verify_enterprise_archive(empty_dir)

    (empty_dir / "manifest.json").write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ArchiveIntegrityError, match="Non-finite JSON"):
        verify_enterprise_archive(empty_dir)

    (empty_dir / "manifest.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ArchiveIntegrityError, match="JSON object"):
        verify_enterprise_archive(empty_dir)

    # Size mismatch & missing file on disk & undeclared whitelisted file
    arch_edge = tmp_path / "arch_edge"
    m_edge = _write_minimal_fake_archive(arch_edge)
    (arch_edge / "embeddings").mkdir()
    (arch_edge / "embeddings/company_index_watermarks.parquet").write_bytes(b"extra")
    with pytest.raises(ArchiveSecurityError, match="Undeclared files"):
        verify_enterprise_archive(arch_edge)
    (arch_edge / "embeddings/company_index_watermarks.parquet").unlink()

    (arch_edge / "tables/actors.parquet").unlink()
    with pytest.raises(ArchiveIntegrityError, match="missing from archive"):
        verify_enterprise_archive(arch_edge)

    (arch_edge / "tables/actors.parquet").write_bytes(b"wrong-length-payload-1234567890")
    with pytest.raises(ArchiveIntegrityError, match="byte size mismatch"):
        verify_enterprise_archive(arch_edge)

    # Pack version drift policy (strict vs allow_minor_pack_version_drift)
    assert resolve_installed_pack_versions(
        registry=None, installed_pack_versions={"custom": "1.2.0"}
    ) == {"custom": "1.2.0"}
    with pytest.raises(ArchiveCompatibilityError, match="domain_pack_ver mismatch"):
        check_domain_pack_compatibility(m_edge, pack_versions={"knowledge_collab": "0.2.0"})
    check_domain_pack_compatibility(
        m_edge,
        pack_versions={"knowledge_collab": "0.2.0"},
        allow_minor_pack_version_drift=True,
    )
    with pytest.raises(ArchiveCompatibilityError, match="Major domain_pack_ver"):
        check_domain_pack_compatibility(
            m_edge,
            pack_versions={"knowledge_collab": "2.0.0"},
            allow_minor_pack_version_drift=True,
        )

    # --- _parser_sandbox validation, framing, & in-process error paths ---
    with pytest.raises(ValueError, match="max_rss_bytes"):
        IsolatedParserSandbox(max_rss_bytes=0)
    with pytest.raises(ValueError, match="per_file_timeout_seconds"):
        IsolatedParserSandbox(per_file_timeout_seconds=0.0)
    with pytest.raises(ValueError, match="max_requests_per_worker"):
        IsolatedParserSandbox(max_requests_per_worker=0)

    # Oversized frame & non-dict frame
    with pytest.raises(ParserSandboxError, match="too large"):
        _read_frame(io.BytesIO(struct.pack("!I", 200 * 1024 * 1024)))
    non_dict = b"[1,2]"
    with pytest.raises(ParserSandboxError, match="JSON object"):
        _read_frame(io.BytesIO(struct.pack("!I", len(non_dict)) + non_dict))

    # _worker_main bad factory + parse error branch in-process
    class _FakePipe:
        def __init__(self, b: io.BytesIO) -> None:
            self.buffer = b

    in_bad = io.BytesIO()
    _write_frame(in_bad, {"op": "hello"})
    in_bad.seek(0)
    out_bad = io.BytesIO()
    monkeypatch.setattr(sys, "stdin", _FakePipe(in_bad))
    monkeypatch.setattr(sys, "stdout", _FakePipe(out_bad))
    assert _worker_main(["--factory", "pgcompany.store._nonexistent:fn"]) == 1
    out_bad.seek(0)
    assert _read_frame(out_bad)["ok"] is False

    in_perr = io.BytesIO()
    _write_frame(in_perr, {"op": "parse", "data_b64": "!!!NOT-VALID-BASE64!!!"})
    in_perr.seek(0)
    out_perr = io.BytesIO()
    monkeypatch.setattr(sys, "stdin", _FakePipe(in_perr))
    monkeypatch.setattr(sys, "stdout", _FakePipe(out_perr))
    assert (
        _worker_main(["--factory", "pgcompany.store._parser_sandbox:builtin_text_parser_factory"])
        == 0
    )
    out_perr.seek(0)
    assert _read_frame(out_perr)["ok"] is False

    # Linux /proc RSS parsing branch verified cross-platform via monkeypatch
    fake_proc = tmp_path / "status"
    fake_proc.write_text("Name:\tpython\nVmRSS:\t   10240 kB\n", encoding="utf-8")
    monkeypatch.setattr(sys, "platform", "linux")
    real_open = open

    def _fake_open(path: str, encoding: str = "utf-8") -> object:
        if path == "/proc/99999/status":
            return real_open(fake_proc, encoding=encoding)
        return real_open(path, encoding=encoding)

    monkeypatch.setattr("builtins.open", _fake_open)
    assert get_process_rss_bytes(99999) == 10240 * 1024
    assert get_process_rss_bytes(88888) is None
