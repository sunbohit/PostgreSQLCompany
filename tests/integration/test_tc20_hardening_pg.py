"""High-adversarial PG 17 regression tests for TC-20 hardening (P1 #1-#5 & P2 #1-#4)."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.evidence import EvidenceError, IncompleteScopeProofError
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
)
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbedWorker,
    build_evidence_bundle,
    certify_group_hierarchy_scope,
    certify_org_reporting_tree_scope,
    certify_project_graph_scope,
    read_record_page,
    substring_predicate,
)

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)


@pytest.mark.pg_integration
def test_project_graph_depth_truncation_detected_even_under_type_and_zero_row_filters(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #1: entity_types / time_window filter MUST NOT hide depth_truncated -> no false proof."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Chain: doc:A (doc, d=0) -> msg:B (msg, d=1) -> msg:C (msg, d=2) -> doc:D (doc, d=3)
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="pg-depth-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:A": 0, "msg:B": 0, "msg:C": 0, "doc:D": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:A", "document", "A", "Clean A.", (INTERNAL_TOKEN_ID,), T1200
                        ),
                        EntityWrite(
                            "msg:B", "message", "B", "Clean B.", (INTERNAL_TOKEN_ID,), T1200
                        ),
                        EntityWrite(
                            "msg:C", "message", "C", "Clean C.", (INTERNAL_TOKEN_ID,), T1200
                        ),
                        EntityWrite(
                            "doc:D",
                            "document",
                            "D",
                            "HIDDEN BREACH CLAUSE penalty.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    edge_writes=(
                        EdgeWrite("doc:A", "references", "msg:B", T1200),
                        EdgeWrite("msg:B", "replies_to", "msg:C", T1200),
                        EdgeWrite("msg:C", "references", "doc:D", T1200),
                    ),
                    events=(EventSpec("seeded_chain", ("doc:A", "doc:D")),),
                ),
            )
            EmbedWorker(DeterministicHashEmbeddingProvider()).run_once(conn, company_id=wid)

            # 1. entity_types=('document',), max_depth=1 filters out msg:C (d=2), yet MUST flag
            #    truncated=True & exhaustive=False (NEVER falsely prove BREACH CLAUSE absent!)
            rcpt_filtered = certify_project_graph_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=T1300,
                root_ids=("doc:A",),
                entity_types=("document",),
                max_depth=1,
                predicate=substring_predicate("BREACH CLAUSE"),
                predicate_description="find breach clause in docs",
            )
            assert rcpt_filtered.truncated is True
            assert rcpt_filtered.exhaustive is False
            assert rcpt_filtered.proves_absence is False
            assert "hierarchy_depth_truncated_at_1" in rcpt_filtered.non_exhaustive_reasons

            # 2. Even when outer filter matches ZERO rows (entity_types=('approval_request',)),
            #    depth_truncated MUST still be True!
            rcpt_zero = certify_project_graph_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=T1300,
                root_ids=("doc:A",),
                entity_types=("approval_request",),
                max_depth=1,
                predicate=substring_predicate("BREACH CLAUSE"),
                predicate_description="zero-match filtered probe",
            )
            assert rcpt_zero.scanned_scope_ids == ()
            assert rcpt_zero.truncated is True
            assert rcpt_zero.exhaustive is False

            # 3. Sufficient depth (max_depth=4) reaches doc:D and detects BREACH CLAUSE cleanly!
            rcpt_full = certify_project_graph_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=T1300,
                root_ids=("doc:A",),
                entity_types=("document",),
                max_depth=4,
                predicate=substring_predicate("BREACH CLAUSE"),
                predicate_description="full depth doc scan",
                require_exhaustive=True,
            )
            assert rcpt_full.exhaustive is True
            assert rcpt_full.matched_entity_ids == ("doc:D",)
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_group_hierarchy_blocks_unauthorized_subgroup_traversal_depth_leak_and_handles_cycles(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #2 & P2 #4: invisible subgroup blocks member/depth leak; cycles & authors work."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                register_group_acl(
                    cur, company_id=wid, group_id="dept:eng", group_kind="team", display_name="Eng"
                )
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="team:exec_secret",
                    group_kind="team",
                    display_name="Exec Secret",
                )
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="team:deep_secret",
                    group_kind="team",
                    display_name="Deep Secret",
                )
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="team:cyc_a",
                    group_kind="team",
                    display_name="Cycle A",
                )
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="team:cyc_b",
                    group_kind="team",
                    display_name="Cycle B",
                )

            # Maya is in dept:eng ONLY (NOT team:exec_secret or team:deep_secret).
            # Priya is ONLY in team:deep_secret and authored public doc:priya_pub.
            # Daniel is in team:cyc_b; Maya is in team:cyc_a <-> team:cyc_b cycle!
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="gh-sec-1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:priya_pub": 0},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "dept:eng", "actor:maya", "actor", is_active=True, available_at=T1200
                        ),
                        GroupMembershipWrite(
                            "dept:eng",
                            "team:exec_secret",
                            "group",
                            is_active=True,
                            available_at=T1200,
                        ),
                        GroupMembershipWrite(
                            "team:exec_secret",
                            "team:deep_secret",
                            "group",
                            is_active=True,
                            available_at=T1200,
                        ),
                        GroupMembershipWrite(
                            "team:deep_secret",
                            "actor:priya",
                            "actor",
                            is_active=True,
                            available_at=T1200,
                        ),
                        GroupMembershipWrite(
                            "team:cyc_a", "actor:maya", "actor", is_active=True, available_at=T1200
                        ),
                        GroupMembershipWrite(
                            "team:cyc_a",
                            "team:cyc_b",
                            "group",
                            is_active=True,
                            available_at=T1200,
                        ),
                        GroupMembershipWrite(
                            "team:cyc_b",
                            "team:cyc_a",
                            "group",
                            is_active=True,
                            available_at=T1200,
                        ),
                        GroupMembershipWrite(
                            "team:cyc_b",
                            "actor:daniel",
                            "actor",
                            is_active=True,
                            available_at=T1200,
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:priya_pub",
                            "document",
                            "Priya Public Note",
                            "SECRET_SUBGROUP_MARKER authored by Priya.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("seeded", ("doc:priya_pub",)),),
                ),
            )
            # Daniel authors doc:daniel_cyc in authorized cycle group
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="gh-sec-2",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:daniel_cyc": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:daniel_cyc",
                            "document",
                            "Daniel Cycle Note",
                            "CYCLE_AUTHOR_MARKER",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("seeded_daniel", ("doc:daniel_cyc",)),),
                ),
            )
            EmbedWorker(DeterministicHashEmbeddingProvider()).run_once(conn, company_id=wid)

            # 1. include_member_authored=True, max_depth=10: MUST NOT traverse team:exec_secret
            #    -> actor:priya & doc:priya_pub MUST NOT appear!
            r1 = certify_group_hierarchy_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1300,
                root_group_ids=("dept:eng",),
                include_member_authored=True,
                max_depth=10,
                predicate=substring_predicate("SECRET_SUBGROUP_MARKER"),
                predicate_description="check unauthorized subgroup member isolation",
                require_exhaustive=True,
            )
            assert r1.scanned_scope_ids == ("actor:maya", "dept:eng")
            assert r1.matched_entity_ids == ()
            assert r1.proves_absence is True

            # 2. include_member_authored=False, max_depth=1: unauthorized deep_secret MUST NOT
            #    leak depth via truncated=True!
            r2 = certify_group_hierarchy_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1300,
                root_group_ids=("dept:eng",),
                include_member_authored=False,
                max_depth=1,
                predicate=substring_predicate("anything"),
                predicate_description="check zero depth side-channel",
                require_exhaustive=True,
            )
            assert r2.scanned_scope_ids == ("dept:eng",)
            assert r2.truncated is False
            assert r2.exhaustive is True

            # 3. Authorized cyclic group nesting (team:cyc_a <-> team:cyc_b) with
            #    include_member_authored=True terminates cleanly and finds Daniel's doc!
            #    Give Maya membership in team:cyc_b too so both cycle groups are authorized.
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="gh-sec-3",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=2,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "team:cyc_b", "actor:maya", "actor", is_active=True, available_at=T1300
                        ),
                    ),
                    events=(EventSpec("add_maya_cycb", ("team:cyc_b",)),),
                ),
            )
            r_cyc = certify_group_hierarchy_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=3,
                as_of=T1300,
                root_group_ids=("team:cyc_a",),
                include_member_authored=True,
                max_depth=8,
                predicate=substring_predicate("CYCLE_AUTHOR_MARKER"),
                predicate_description="find member-authored doc in cyclic groups",
                require_exhaustive=True,
            )
            assert r_cyc.scanned_scope_ids == (
                "actor:daniel",
                "actor:maya",
                "team:cyc_a",
                "team:cyc_b",
            )
            assert r_cyc.matched_entity_ids == ("doc:daniel_cyc",)
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_logical_delete_watermark_catchup_and_private_write_non_interference(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #3: logical delete never deadlocks embed_seq; private unembedded doc never blocks Maya."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_company_factory(conn)

    try:
        priya_tok = toks["actor:priya"]
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # seq=1: Maya creates doc:temp, then EmbedWorker drains -> bm25=1, embed=1
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="del-wm-1",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:temp": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:temp",
                            "document",
                            "Temp",
                            "Penalty draft.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:temp",)),),
                ),
            )
            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)

            # seq=2: Pure logical delete of doc:temp (0 new search_chunks, 0 search_embed outbox!)
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="del-wm-2",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1300,
                    tool_name="seed",
                    expected_versions={"doc:temp": 1},
                    entity_writes=(
                        EntityWrite(
                            "doc:temp",
                            "document",
                            "Temp",
                            "",
                            (INTERNAL_TOKEN_ID,),
                            T1300,
                            is_deleted=True,
                        ),
                    ),
                    events=(EventSpec("deleted", ("doc:temp",)),),
                ),
            )
            # Even with 0 EmbedWorker work to do, watermarks MUST be caught up & exhaustive=True!
            assert EmbedWorker(emb).run_once(conn, company_id=wid).chunks_embedded == 0
            after_del = certify_org_reporting_tree_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1300,
                root_actor_id="actor:maya",
                predicate=substring_predicate("Penalty"),
                predicate_description="prove deleted doc absent",
                require_embed_watermark=True,
                require_exhaustive=True,
            )
            assert after_del.bm25_seq == 2
            assert after_del.embed_seq == 2
            assert after_del.watermarks_caught_up is True
            assert after_del.proves_absence is True

            # seq=3: Priya creates a strictly PRIVATE unembedded doc (do NOT run EmbedWorker!)
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="del-wm-3",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=2,
                    occurred_at=T1400,
                    tool_name="seed",
                    expected_versions={"doc:priya_unembedded": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:priya_unembedded",
                            "document",
                            "Private Finance",
                            "Unembedded private penalty memo.",
                            (priya_tok,),
                            T1400,
                        ),
                    ),
                    events=(EventSpec("created_private", ("doc:priya_unembedded",)),),
                ),
            )
            # Maya's completeness proof at seq=3 is NOT blocked by Priya's unembedded private doc!
            maya_seq3 = certify_org_reporting_tree_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=3,
                as_of=T1400,
                root_actor_id="actor:maya",
                predicate=substring_predicate("Penalty"),
                predicate_description="maya unaffected by priya private embed lag",
                require_embed_watermark=True,
                require_exhaustive=True,
            )
            assert maya_seq3.watermarks_caught_up is True
            assert maya_seq3.proves_absence is True

            # Priya herself DOES honestly see embed_watermark_lagging (2 < 3)!
            priya_seq3 = certify_org_reporting_tree_scope(
                conn,
                company_id=wid,
                principal_id="actor:priya",
                snapshot_seq=3,
                as_of=T1400,
                root_actor_id="actor:priya",
                predicate=substring_predicate("Penalty"),
                predicate_description="priya honestly sees own embed lag",
                require_embed_watermark=True,
                require_exhaustive=False,
            )
            assert priya_seq3.watermarks_caught_up is False
            assert priya_seq3.exhaustive is False
            with pytest.raises(IncompleteScopeProofError):
                certify_org_reporting_tree_scope(
                    conn,
                    company_id=wid,
                    principal_id="actor:priya",
                    snapshot_seq=3,
                    as_of=T1400,
                    root_actor_id="actor:priya",
                    predicate=substring_predicate("Penalty"),
                    predicate_description="priya strict",
                    require_exhaustive=True,
                )
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_typo_root_actor_outer_read_committed_search_term_stale_seed_and_bfs_graph_truncated(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1 #5 & P2 #1/#3/#4: typo root, outer RC, search_term, stale seed, and BFS cap."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            long_utf8 = (
                ("前缀说明段落 " * 60)
                + "核心目标：合同 HP-2601 违约金 ¥180,000 条款。"
                + ("后续附注说明 " * 60)
            )
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="misc-1",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:n0": 0, "doc:n1": 0, "doc:n2": 0, "doc:n3": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:n0", "document", "N0", long_utf8, (INTERNAL_TOKEN_ID,), T1200
                        ),
                        EntityWrite("doc:n1", "document", "N1", "B1", (INTERNAL_TOKEN_ID,), T1200),
                        EntityWrite("doc:n2", "document", "N2", "B2", (INTERNAL_TOKEN_ID,), T1200),
                        EntityWrite("doc:n3", "document", "N3", "B3", (INTERNAL_TOKEN_ID,), T1200),
                    ),
                    edge_writes=(
                        EdgeWrite("doc:n0", "references", "doc:n1", T1200),
                        EdgeWrite("doc:n0", "references", "doc:n2", T1200),
                        EdgeWrite("doc:n0", "references", "doc:n3", T1200),
                    ),
                    events=(EventSpec("seeded", ("doc:n0",)),),
                ),
            )
            EmbedWorker(DeterministicHashEmbeddingProvider()).run_once(conn, company_id=wid)

            # 1. P1 #5: Misspelled root_actor_id MUST raise AccessDeniedError (no false absence!)
            with pytest.raises(AccessDeniedError):
                certify_org_reporting_tree_scope(
                    conn,
                    company_id=wid,
                    principal_id="actor:helena",
                    snapshot_seq=1,
                    as_of=T1300,
                    root_actor_id="actor:helena_TYPO",
                    predicate=substring_predicate("anything"),
                    predicate_description="typo root",
                )

            # 2. P2 #1: Active READ COMMITTED outer txn fails closed on bundle & completeness!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT 1")
                with pytest.raises(EvidenceError, match="REPEATABLE READ"):
                    build_evidence_bundle(
                        conn,
                        company_id=wid,
                        principal_id="actor:maya",
                        snapshot_seq=1,
                        as_of=T1300,
                        seed_entity_ids=("doc:n0",),
                    )
                with pytest.raises(EvidenceError, match="REPEATABLE READ"):
                    certify_org_reporting_tree_scope(
                        conn,
                        company_id=wid,
                        principal_id="actor:helena",
                        snapshot_seq=1,
                        as_of=T1300,
                        root_actor_id="actor:helena",
                        predicate=substring_predicate("anything"),
                        predicate_description="outer RC",
                    )

            # Active REPEATABLE READ READ ONLY outer txn succeeds cleanly!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                cur.execute("SELECT 1")
                ok_bundle = build_evidence_bundle(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    snapshot_seq=1,
                    as_of=T1300,
                    seed_entity_ids=("doc:n0",),
                    expand_edges=False,
                )
                assert [r.entity_id for r in ok_bundle.records] == ["doc:n0"]

            # 3. P2 #4: read_record_page(search_term=...) centers around UTF-8 term cleanly
            hit_page = read_record_page(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="doc:n0",
                snapshot_seq=1,
                as_of=T1300,
                search_term="¥180,000",
                page_chars=80,
            )
            assert "¥180,000" in hit_page.text
            assert hit_page.read_scope.startswith("partial(")

            # 4. P2 #4: Stale/tampered seed_page content_sha256 rejected by build_evidence_bundle!
            tampered_page = replace(hit_page, content_sha256="0" * 64)
            with pytest.raises(ValueError, match="does not match snapshot head"):
                build_evidence_bundle(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    snapshot_seq=1,
                    as_of=T1300,
                    seed_pages=(tampered_page,),
                )

            # 5. P2 #3: BFS hitting max_entities sets graph_truncated=True; exact-fit stays False!
            capped = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=T1300,
                seed_entity_ids=("doc:n0",),
                max_hops=2,
                max_entities=3,
            )
            assert len(capped.records) == 3
            assert capped.graph_truncated is True

            exact_fit = build_evidence_bundle(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=T1300,
                seed_entity_ids=("doc:n0",),
                max_hops=2,
                max_entities=4,
            )
            assert len(exact_fit.records) == 4
            assert exact_fit.graph_truncated is False
    finally:
        company_purger(wid)
