"""PG 17 integration tests for TC-20 record_reader, EvidenceBundle & visible-only graph BFS."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.evidence import EvidenceBundle, PartialReadProofError
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    UnsupportedBranchError,
)
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.retrieval import CharSpan
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbedWorker,
    build_evidence_bundle,
    certify_bundle_absence,
    read_record_page,
    read_record_spans,
    substring_predicate,
)

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
T1545 = datetime(2026, 9, 15, 15, 45, tzinfo=UTC)
T1600 = datetime(2026, 9, 15, 16, 0, tzinfo=UTC)


@pytest.mark.pg_integration
def test_record_reader_28k_long_doc_continuation_utf8_boundaries_and_partial_proof_refusal(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2: 28k-char partial read blocks negative proof; multi-span reaches full."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        # Build a 28,000+ char multi-section UTF-8 contract with breach clause near the end!
        part1 = "# Section 1: General Terms\n" + ("Standard compliance clause 中文条款说明. " * 220)
        part2 = "\n# Section 2: Operations\n" + ("Operational SLA obligations 🚀 metrics. " * 520)
        part3 = (
            "\n# Section 3: Remedies\n"
            + ("Standard notice period terms. " * 80)
            + "CRITICAL BREACH CLAUSE: automatic penalty ¥250,000 upon delay.\n"
        )
        long_body = part1 + part2 + part3
        total_len = len(long_body)
        assert total_len >= 28_000

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="rr-1",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:contract_28k": 0, "doc:short": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:contract_28k",
                            "document",
                            "Master Service Agreement",
                            long_body,
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                        EntityWrite(
                            "doc:short",
                            "document",
                            "Short Memo",
                            "Concise approved memo.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:contract_28k", "doc:short")),),
                ),
            )
            EmbedWorker(DeterministicHashEmbeddingProvider()).run_once(conn, company_id=wid)

            # 1. Short record returns full body and leaves conn IDLE
            short_page = read_record_page(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="doc:short",
                snapshot_seq=1,
                as_of=T1300,
            )
            assert short_page.read_scope == "full"
            assert short_page.is_long_document is False
            assert short_page.has_more is False
            assert short_page.text == "Concise approved memo."
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # 2. Reading ONLY first 2,000 chars of 28k+ doc -> partial read_scope & full outline
            p0 = read_record_page(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="doc:contract_28k",
                snapshot_seq=1,
                as_of=T1300,
                at=(0, 2_000),
            )
            assert p0.is_long_document is True
            assert p0.total_chars == total_len
            assert p0.read_scope == f"partial(0..2000/{total_len})"
            assert p0.has_more is True
            assert p0.next_char_start == 2_000
            assert len(p0.outline) == 3
            assert p0.text == long_body[0:2_000]
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE

            # 3. Freezing partial page into EvidenceBundle -> negative proof MUST BE REFUSED!
            partial_bundle = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=T1300,
                seed_pages=(p0,),
            )
            rec_partial = partial_bundle.get_record("doc:contract_28k")
            assert rec_partial is not None
            assert rec_partial.read_scope == f"partial(0..2000/{total_len})"
            with pytest.raises(PartialReadProofError, match="partial"):
                certify_bundle_absence(
                    partial_bundle,
                    entity_ids=("doc:contract_28k",),
                    predicate=substring_predicate("BREACH CLAUSE"),
                    predicate_description="prove no breach clause in full MSA",
                )

            # 4. Strict boundary rejections: reversed span, OOB end, isolated BranchScope
            with pytest.raises(ValueError):
                read_record_page(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id="doc:contract_28k",
                    snapshot_seq=1,
                    as_of=T1300,
                    at=(5_000, 1_000),
                )
            with pytest.raises(ValueError, match="exceeds total_chars"):
                read_record_page(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id="doc:contract_28k",
                    snapshot_seq=1,
                    as_of=T1300,
                    at=(2_000, total_len + 10),
                )
            with pytest.raises(UnsupportedBranchError):
                read_record_page(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id="doc:short",
                    snapshot_seq=1,
                    as_of=T1300,
                    branch=BranchScope(uuid.uuid4(), 1, branch_id="iso-mismatch"),
                )

            # 5. Multi-segment UTF-8 continuation covering [0..total_len) merges to 'full'!
            pages, cov = read_record_spans(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="doc:contract_28k",
                snapshot_seq=1,
                as_of=T1300,
                spans=((0, 10_000), (10_000, 20_000), (20_000, total_len)),
            )
            assert cov.is_full is True
            assert cov.read_scope == "full"
            assert "".join(pg.text for pg in pages) == long_body

            full_bundle = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=T1300,
                seed_pages=pages,
            )
            # Now full-document check ACTUALLY catches the breach clause near char 28,000!
            breach_rcpt = certify_bundle_absence(
                full_bundle,
                entity_ids=("doc:contract_28k",),
                predicate=substring_predicate("BREACH CLAUSE"),
                predicate_description="check breach clause",
                require_exhaustive=True,
            )
            assert breach_rcpt.exhaustive is True
            assert breach_rcpt.matched_entity_ids == ("doc:contract_28k",)
            assert breach_rcpt.proves_absence is False

            # Checking a genuinely absent term yields proves_absence=True!
            absent_rcpt = certify_bundle_absence(
                full_bundle,
                entity_ids=("doc:contract_28k",),
                predicate=substring_predicate("NON_EXISTENT_ARBITRATION_CLAUSE_999"),
                predicate_description="check nonexistent arbitration clause",
                require_exhaustive=True,
            )
            assert absent_rcpt.proves_absence is True
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_evidence_bundle_bitemporal_1430_blocks_1545_1600_revocation_and_private_v1_chain(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1: 14:30 blocks 15:45/16:00, revocation never falls back, private v1 hidden."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_company_factory(conn)

    try:
        priya_tok = toks["actor:priya"]
        maya_tok = toks["actor:maya"]
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="space:secret_ma",
                    group_kind="space",
                    display_name="Secret M&A Vault",
                )
            # seq=1 (12:00): doc:revoked v1 (public), doc:drafted v1 (PRIYA PRIVATE ONLY!),
            #                doc:shared_in_secret (shared w/ Maya, inside secret space!)
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="ev-1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={
                        "doc:revoked": 0,
                        "doc:drafted": 0,
                        "doc:shared_in_secret": 0,
                    },
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "space:secret_ma",
                            "actor:priya",
                            "actor",
                            is_active=True,
                            available_at=T1200,
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:revoked",
                            "document",
                            "Public v1 Draft",
                            "Initially public draft.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                        EntityWrite(
                            "doc:drafted",
                            "document",
                            "Private Finance Draft $145,000",
                            "Secret v1 draft before publication.",
                            (priya_tok,),
                            T1200,
                        ),
                        EntityWrite(
                            "doc:shared_in_secret",
                            "document",
                            "Public Summary",
                            "Shared child doc.",
                            (priya_tok, maya_tok),
                            T1200,
                            parent_entity_id="space:secret_ma",
                            parent_title="Secret M&A Vault",
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:revoked", "doc:drafted")),),
                ),
            )
            # seq=2 (13:00): revoke doc:revoked to Priya-only; publish doc:drafted v2 publicly
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="ev-2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:revoked": 1, "doc:drafted": 1},
                    entity_writes=(
                        EntityWrite(
                            "doc:revoked",
                            "document",
                            "Restricted v2",
                            "Revoked from Maya.",
                            (priya_tok,),
                            T1300,
                        ),
                        EntityWrite(
                            "doc:drafted",
                            "document",
                            "Published Policy v2",
                            "Clean public policy v2.",
                            (INTERNAL_TOKEN_ID,),
                            T1300,
                        ),
                    ),
                    events=(EventSpec("updated", ("doc:revoked", "doc:drafted")),),
                ),
            )
            # seq=3: 15:45 transcript & 16:00 budget approval linked to doc:drafted
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="ev-3",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=2,
                    occurred_at=T1430,
                    tool_name="seed",
                    expected_versions={"minutes:1545": 0, "req:1600_approval": 0},
                    entity_writes=(
                        EntityWrite(
                            "minutes:1545",
                            "minutes",
                            "15:45 Transcript",
                            "Meeting concluded at 15:45.",
                            (INTERNAL_TOKEN_ID,),
                            T1545,
                        ),
                        EntityWrite(
                            "req:1600_approval",
                            "approval_request",
                            "16:00 Approval",
                            "Budget approved at 16:00.",
                            (INTERNAL_TOKEN_ID,),
                            T1600,
                        ),
                    ),
                    edge_writes=(
                        EdgeWrite("minutes:1545", "minutes_of", "doc:drafted", T1545),
                        EdgeWrite("req:1600_approval", "references", "doc:drafted", T1600),
                    ),
                    events=(EventSpec("future", ("minutes:1545", "req:1600_approval")),),
                ),
            )
            EmbedWorker(DeterministicHashEmbeddingProvider()).run_once(conn, company_id=wid)

            # Build bundle for Maya at (seq=3, as_of=14:30) requesting ALL entities as seeds!
            bundle_1430 = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=3,
                as_of=T1430,
                seed_entity_ids=(
                    "doc:revoked",
                    "doc:drafted",
                    "doc:shared_in_secret",
                    "minutes:1545",
                    "req:1600_approval",
                ),
                expand_edges=True,
                include_version_chain=True,
            )
            assert [r.entity_id for r in bundle_1430.records] == [
                "doc:drafted",
                "doc:shared_in_secret",
            ]
            # 1. Revoked doc NEVER falls back to public v1; 15:45 & 16:00 NEVER enter!
            assert bundle_1430.get_record("doc:revoked") is None
            assert bundle_1430.get_record("minutes:1545") is None
            assert bundle_1430.get_record("req:1600_approval") is None

            # 2. Private v1 draft NEVER leaks in Maya's version_chain (only v2 visible)!
            drafted_maya = bundle_1430.get_record("doc:drafted")
            assert drafted_maya is not None
            assert [vc.version for vc in drafted_maya.version_chain] == [2]
            assert "$145,000" not in json.dumps(bundle_1430.to_dict())

            # 3. Secret parent container pruned for Maya!
            shared_maya = bundle_1430.get_record("doc:shared_in_secret")
            assert shared_maya is not None
            assert shared_maya.parent_entity_id is None
            assert shared_maya.parent_title == ""

            # 4. Lossless JSON serialization & integrity check
            roundtripped = EvidenceBundle.from_dict(json.loads(json.dumps(bundle_1430.to_dict())))
            assert roundtripped == bundle_1430
            assert roundtripped.verify_integrity() is True

            # 5. strict_seeds=True raises neutral AccessDeniedError on unauthorized/future seeds
            with pytest.raises(AccessDeniedError):
                build_evidence_bundle(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    snapshot_seq=3,
                    as_of=T1430,
                    seed_entity_ids=("doc:revoked",),
                    strict_seeds=True,
                )

            # 6. Priya at (seq=3, as_of=16:00) sees v1->v2 chain, secret parent, 15:45 & 16:00!
            bundle_priya = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:priya",
                snapshot_seq=3,
                as_of=T1600,
                seed_entity_ids=("doc:drafted", "doc:shared_in_secret"),
                expand_edges=True,
            )
            assert {r.entity_id for r in bundle_priya.records} == {
                "doc:drafted",
                "doc:shared_in_secret",
                "minutes:1545",
                "req:1600_approval",
            }
            drafted_priya = bundle_priya.get_record("doc:drafted")
            assert drafted_priya is not None
            assert [vc.version for vc in drafted_priya.version_chain] == [1, 2]
            shared_priya = bundle_priya.get_record("doc:shared_in_secret")
            assert shared_priya is not None
            assert shared_priya.parent_entity_id == "space:secret_ma"
            assert shared_priya.parent_title == "Secret M&A Vault"
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_evidence_bundle_visible_bfs_blocks_a_priv_b_c_handles_cycles_and_retracted_edges(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #3: A -> Private B -> Public C blocked at B; cycles safe; retracted edge exact."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_company_factory(conn)

    try:
        priya_tok = toks["actor:priya"]
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # seq=1 (12:00):
            #   - Chain: msg:A (public) -> msg:B (PRIYA PRIVATE) -> msg:C (public)
            #   - Cycle: doc:X (public) <-> doc:Y (public)
            #   - Retractable link: msg:A -> doc:D (public)
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="bfs-1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={
                        "msg:A": 0,
                        "msg:B_priv": 0,
                        "msg:C": 0,
                        "doc:D": 0,
                        "doc:X": 0,
                        "doc:Y": 0,
                    },
                    entity_writes=(
                        EntityWrite("msg:A", "message", "Msg A", "A", (INTERNAL_TOKEN_ID,), T1200),
                        EntityWrite(
                            "msg:B_priv", "message", "Secret B", "Secret", (priya_tok,), T1200
                        ),
                        EntityWrite("msg:C", "message", "Msg C", "C", (INTERNAL_TOKEN_ID,), T1200),
                        EntityWrite("doc:D", "document", "Doc D", "D", (INTERNAL_TOKEN_ID,), T1200),
                        EntityWrite("doc:X", "document", "Doc X", "X", (INTERNAL_TOKEN_ID,), T1200),
                        EntityWrite("doc:Y", "document", "Doc Y", "Y", (INTERNAL_TOKEN_ID,), T1200),
                    ),
                    edge_writes=(
                        EdgeWrite("msg:A", "replies_to", "msg:B_priv", T1200),
                        EdgeWrite("msg:B_priv", "replies_to", "msg:C", T1200),
                        EdgeWrite("msg:A", "attaches", "doc:D", T1200),
                        EdgeWrite("doc:X", "references", "doc:Y", T1200),
                        EdgeWrite("doc:Y", "references", "doc:X", T1200),
                    ),
                    events=(EventSpec("seeded_graph", ("msg:A", "doc:X")),),
                ),
            )
            # seq=2 (14:30): retract edge msg:A --attaches--> doc:D
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="bfs-2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1430,
                    tool_name="seed",
                    expected_versions={},
                    edge_writes=(
                        EdgeWrite(
                            "msg:A",
                            "attaches",
                            "doc:D",
                            T1430,
                            is_active=False,
                            supersede_prior=True,
                        ),
                    ),
                    events=(EventSpec("retracted_edge", ("msg:A",)),),
                ),
            )

            # 1. Maya at (seq=2, 13:00 — BEFORE 14:30 retraction):
            #    MUST see {msg:A, doc:D}, MUST NOT traverse msg:B_priv to expose msg:C!
            b_maya_1300 = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1300,
                seed_entity_ids=("msg:A",),
                max_hops=4,
            )
            assert [r.entity_id for r in b_maya_1300.records] == ["doc:D", "msg:A"]
            assert [(e.src_entity_id, e.edge_kind, e.dst_entity_id) for e in b_maya_1300.edges] == [
                ("msg:A", "attaches", "doc:D")
            ]
            assert b_maya_1300.get_record("msg:B_priv") is None
            assert b_maya_1300.get_record("msg:C") is None

            # 2. Maya at (seq=2, 15:45 — AFTER 14:30 retraction): doc:D edge is GONE!
            b_maya_1545 = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1545,
                seed_entity_ids=("msg:A",),
                max_hops=4,
            )
            assert [r.entity_id for r in b_maya_1545.records] == ["msg:A"]
            assert b_maya_1545.edges == ()

            # 3. Priya (authorized on msg:B_priv) at (seq=2, 15:45) DOES traverse A -> B -> C!
            b_priya = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:priya",
                snapshot_seq=2,
                as_of=T1545,
                seed_entity_ids=("msg:A",),
                max_hops=4,
            )
            assert [r.entity_id for r in b_priya.records] == ["msg:A", "msg:B_priv", "msg:C"]
            assert {(e.src_entity_id, e.dst_entity_id) for e in b_priya.edges} == {
                ("msg:A", "msg:B_priv"),
                ("msg:B_priv", "msg:C"),
            }

            # 4. Cycle doc:X <-> doc:Y terminates cleanly without infinite loop
            b_cycle = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1545,
                seed_entity_ids=("doc:X",),
                max_hops=6,
                seed_spans={"doc:X": (CharSpan(0, 1),)},
            )
            assert [r.entity_id for r in b_cycle.records] == ["doc:X", "doc:Y"]
            assert {(e.src_entity_id, e.dst_entity_id) for e in b_cycle.edges} == {
                ("doc:X", "doc:Y"),
                ("doc:Y", "doc:X"),
            }
    finally:
        company_purger(wid)
