"""PG 17 integration tests for TC-20 WITH RECURSIVE completeness proofs, stop rule & EXPLAIN."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.evidence import IncompleteScopeProofError, ScopeCompletenessReceipt
from pgcompany.contracts.kernel import (
    EdgeWrite,
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
    UnsupportedBranchError,
)
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID, register_group_acl
from pgcompany.kernel.commit import commit_command
from pgcompany.retrieval import (
    DeterministicHashEmbeddingProvider,
    EmbedWorker,
    PgHybridRetriever,
    certify_group_hierarchy_scope,
    certify_org_reporting_tree_scope,
    certify_project_graph_scope,
    receipt_from_keyword_search,
    substring_predicate,
)

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
T1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)


@pytest.mark.pg_integration
def test_with_recursive_historical_org_reporting_tree_obeys_stop_condition_and_cycles(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """STOP CONDITION: historical WITH RECURSIVE reads (S, T) reporting line, NEVER latest reorg."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # seq=1 (12:00): Daniel -> reports_to -> Maya -> reports_to -> Helena!
            #                Daniel authors doc:travel_expense
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="org-1",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:travel_expense": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:travel_expense",
                            "document",
                            "Q3 Travel Expense",
                            "Submitted travel expense receipt for Berlin trip.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    edge_writes=(
                        EdgeWrite("actor:maya", "reports_to", "actor:helena", T1200),
                        EdgeWrite("actor:daniel", "reports_to", "actor:maya", T1200),
                    ),
                    events=(EventSpec("org_init", ("doc:travel_expense",)),),
                ),
            )
            # seq=2 (14:00): REORG! Maya transfers from Helena to Lucas (supersede_by_src_kind!)
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="org-2",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1400,
                    tool_name="seed",
                    expected_versions={},
                    edge_writes=(
                        EdgeWrite(
                            "actor:maya",
                            "reports_to",
                            "actor:lucas",
                            T1400,
                            supersede_by_src_kind=True,
                        ),
                    ),
                    events=(EventSpec("reorg", ("actor:maya",)),),
                ),
            )
            EmbedWorker(DeterministicHashEmbeddingProvider()).run_once(conn, company_id=wid)

            pred = substring_predicate("travel expense")

            # 1. Historical slice (seq=1, 13:00) AND time-split (seq=2, 13:00 BEFORE 14:00 reorg):
            #    Helena's reporting tree MUST still be {daniel, helena, maya} & find Daniel's doc!
            for snap_s in (1, 2):
                hist_rcpt = certify_org_reporting_tree_scope(
                    conn,
                    company_id=wid,
                    principal_id="actor:helena",
                    snapshot_seq=snap_s,
                    as_of=T1300,
                    root_actor_id="actor:helena",
                    predicate=pred,
                    predicate_description="any travel expense in Helena org",
                    require_exhaustive=True,
                )
                assert hist_rcpt.scanned_scope_ids == (
                    "actor:daniel",
                    "actor:helena",
                    "actor:maya",
                )
                assert hist_rcpt.matched_entity_ids == ("doc:travel_expense",)
                assert hist_rcpt.exhaustive is True
                assert hist_rcpt.proves_absence is False

            # 2. Post-reorg (seq=2, 15:00): Helena's org is ONLY {helena} -> proves_absence=True!
            post_helena = certify_org_reporting_tree_scope(
                conn,
                company_id=wid,
                principal_id="actor:helena",
                snapshot_seq=2,
                as_of=T1500,
                root_actor_id="actor:helena",
                predicate=pred,
                predicate_description="any travel expense in Helena org",
                require_exhaustive=True,
            )
            assert post_helena.scanned_scope_ids == ("actor:helena",)
            assert post_helena.matched_entity_ids == ()
            assert post_helena.proves_absence is True
            assert ScopeCompletenessReceipt.from_dict(post_helena.to_dict()) == post_helena

            # 3. Post-reorg (seq=2, 15:00): Lucas now owns {daniel, lucas, maya} & sees the expense!
            post_lucas = certify_org_reporting_tree_scope(
                conn,
                company_id=wid,
                principal_id="actor:lucas",
                snapshot_seq=2,
                as_of=T1500,
                root_actor_id="actor:lucas",
                predicate=pred,
                predicate_description="any travel expense in Lucas org",
                require_exhaustive=True,
            )
            assert post_lucas.scanned_scope_ids == ("actor:daniel", "actor:lucas", "actor:maya")
            assert post_lucas.matched_entity_ids == ("doc:travel_expense",)

            # 4. max_depth=1 truncates 2-hop tree -> honestly sets truncated=True, exhaustive=False!
            shallow = certify_org_reporting_tree_scope(
                conn,
                company_id=wid,
                principal_id="actor:lucas",
                snapshot_seq=2,
                as_of=T1500,
                root_actor_id="actor:lucas",
                predicate=pred,
                predicate_description="shallow check",
                max_depth=1,
            )
            assert shallow.truncated is True
            assert shallow.exhaustive is False
            assert "hierarchy_depth_truncated_at_1" in shallow.non_exhaustive_reasons

            # 5. External actor denied internal org-tree inspection; isolated BranchScope refused
            with pytest.raises(AccessDeniedError):
                certify_org_reporting_tree_scope(
                    conn,
                    company_id=wid,
                    principal_id="actor:ext_claire",
                    snapshot_seq=2,
                    as_of=T1500,
                    root_actor_id="actor:helena",
                    predicate=pred,
                    predicate_description="external probe",
                )
            with pytest.raises(UnsupportedBranchError):
                certify_org_reporting_tree_scope(
                    conn,
                    company_id=wid,
                    principal_id="actor:helena",
                    snapshot_seq=2,
                    as_of=T1500,
                    root_actor_id="actor:helena",
                    predicate=pred,
                    predicate_description="iso",
                    branch=BranchScope(wid, 2, branch_id="b-1"),
                )
            assert conn.info.transaction_status == psycopg.pq.TransactionStatus.IDLE
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_with_recursive_group_hierarchy_and_project_graph_block_private_and_parent_oracle(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Nested group hierarchy history + visible-only SQL WITH RECURSIVE project graph."""
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, toks = meridian_company_factory(conn)

    try:
        priya_tok = toks["actor:priya"]
        maya_tok = toks["actor:maya"]
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction(), conn.cursor() as cur:
                tok_dept = register_group_acl(
                    cur, company_id=wid, group_id="dept:eng", group_kind="team", display_name="Eng"
                )
                tok_sub = register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="team:backend",
                    group_kind="team",
                    display_name="Backend",
                )
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="space:titan_secret",
                    group_kind="space",
                    display_name="Titan Secret",
                )
            assert tok_dept is not None and tok_sub is not None

            # seq=1 (12:00): team:backend nested under dept:eng; Maya in team:backend;
            #   doc:sub_doc inside team:backend;
            #   project graph: doc:P1 (public) -> doc:P2_priv (Priya) -> doc:P3 (public);
            #   doc:shared_in_titan shared with Maya inside unauthorized space:titan_secret!
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="gp-1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={
                        "doc:sub_doc": 0,
                        "doc:P1": 0,
                        "doc:P2_priv": 0,
                        "doc:P3": 0,
                        "doc:shared_in_titan": 0,
                    },
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "dept:eng", "team:backend", "group", is_active=True, available_at=T1200
                        ),
                        GroupMembershipWrite(
                            "team:backend",
                            "actor:maya",
                            "actor",
                            is_active=True,
                            available_at=T1200,
                        ),
                        GroupMembershipWrite(
                            "dept:eng", "actor:helena", "actor", is_active=True, available_at=T1200
                        ),
                        GroupMembershipWrite(
                            "space:titan_secret",
                            "actor:priya",
                            "actor",
                            is_active=True,
                            available_at=T1200,
                        ),
                    ),
                    entity_writes=(
                        EntityWrite(
                            "doc:sub_doc",
                            "document",
                            "Backend Incident",
                            "PostgreSQL vacuum tuning note.",
                            (tok_sub,),
                            T1200,
                            parent_entity_id="team:backend",
                        ),
                        EntityWrite(
                            "doc:P1", "document", "P1", "Root P1.", (INTERNAL_TOKEN_ID,), T1200
                        ),
                        EntityWrite(
                            "doc:P2_priv", "document", "P2", "Secret P2.", (priya_tok,), T1200
                        ),
                        EntityWrite(
                            "doc:P3",
                            "document",
                            "P3",
                            "HIDDEN_BEYOND_PRIV",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                        EntityWrite(
                            "doc:shared_in_titan",
                            "document",
                            "Shared Child",
                            "TITAN_MARKER",
                            (priya_tok, maya_tok),
                            T1200,
                            parent_entity_id="space:titan_secret",
                        ),
                    ),
                    edge_writes=(
                        EdgeWrite("doc:P1", "depends_on", "doc:P2_priv", T1200),
                        EdgeWrite("doc:P2_priv", "depends_on", "doc:P3", T1200),
                    ),
                    events=(EventSpec("seeded", ("doc:sub_doc", "doc:P1")),),
                ),
            )
            # seq=2 (14:00): detach team:backend from dept:eng!
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="gp-2",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=1,
                    occurred_at=T1400,
                    tool_name="seed",
                    expected_versions={},
                    group_membership_writes=(
                        GroupMembershipWrite(
                            "dept:eng",
                            "team:backend",
                            "group",
                            is_active=False,
                            available_at=T1400,
                        ),
                    ),
                    events=(EventSpec("detached", ("dept:eng",)),),
                ),
            )
            EmbedWorker(DeterministicHashEmbeddingProvider()).run_once(conn, company_id=wid)

            # 1. Group hierarchy at (seq=2, 13:00 BEFORE detachment): sees dept:eng + team:backend
            g_before = certify_group_hierarchy_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1300,
                root_group_ids=("dept:eng",),
                predicate=substring_predicate("vacuum tuning"),
                predicate_description="find vacuum tuning in dept:eng",
                require_exhaustive=True,
            )
            assert g_before.scanned_scope_ids == ("dept:eng", "team:backend")
            assert g_before.matched_entity_ids == ("doc:sub_doc",)

            # After detachment (seq=2, 15:00): Maya is no longer in dept:eng -> AccessDeniedError!
            with pytest.raises(AccessDeniedError):
                certify_group_hierarchy_scope(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    snapshot_seq=2,
                    as_of=T1500,
                    root_group_ids=("dept:eng",),
                    predicate=substring_predicate("vacuum tuning"),
                    predicate_description="unauthorized root group",
                )

            # 2. SQL WITH RECURSIVE project_graph: P1 -> Private P2 -> Public P3 stops at P2!
            pg_maya = certify_project_graph_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1500,
                root_ids=("doc:P1",),
                predicate=substring_predicate("HIDDEN_BEYOND_PRIV"),
                predicate_description="check P3 unreachable through private P2",
                require_exhaustive=True,
            )
            assert pg_maya.scanned_scope_ids == ("doc:P1",)
            assert pg_maya.proves_absence is True

            # Priya CAN see P2_priv -> reaches P3 and matches HIDDEN_BEYOND_PRIV!
            pg_priya = certify_project_graph_scope(
                conn,
                company_id=wid,
                principal_id="actor:priya",
                snapshot_seq=2,
                as_of=T1500,
                root_ids=("doc:P1",),
                predicate=substring_predicate("HIDDEN_BEYOND_PRIV"),
                predicate_description="priya reaches P3",
                require_exhaustive=True,
            )
            assert pg_priya.scanned_scope_ids == ("doc:P1", "doc:P2_priv", "doc:P3")
            assert pg_priya.matched_entity_ids == ("doc:P3",)

            # 3. Parent-container oracle closed: Maya probing secret space:titan_secret gets 0 rows!
            oracle_rcpt = certify_project_graph_scope(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=T1500,
                root_ids=("space:titan_secret",),
                predicate=substring_predicate("TITAN_MARKER"),
                predicate_description="probe unauthorized parent container",
            )
            assert oracle_rcpt.scanned_scope_ids == ()
            assert oracle_rcpt.matched_entity_ids == ()
    finally:
        company_purger(wid)


@pytest.mark.pg_integration
def test_topk_empty_search_lagging_watermark_and_historical_edge_index_explain(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #4: Top-K empty never exhaustive; lag reported honestly; 0008 index EXPLAIN."""
    with psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id="lag-cmp-1",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="seed",
                    observed_seq=0,
                    occurred_at=T1200,
                    tool_name="seed",
                    expected_versions={"doc:only": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:only",
                            "document",
                            "Status Update",
                            "Project on track.",
                            (INTERNAL_TOKEN_ID,),
                            T1200,
                        ),
                    ),
                    events=(EventSpec("created", ("doc:only",)),),
                ),
            )

            # 1. EmbedWorker NOT run yet -> embed_seq=0 < snapshot_seq=1 -> honest lag!
            lag_rcpt = certify_org_reporting_tree_scope(
                conn,
                company_id=wid,
                principal_id="actor:helena",
                snapshot_seq=1,
                as_of=T1300,
                root_actor_id="actor:helena",
                predicate=substring_predicate("penalty"),
                predicate_description="check penalty while lagging",
            )
            assert lag_rcpt.bm25_seq == 1
            assert lag_rcpt.embed_seq == 0
            assert lag_rcpt.watermarks_caught_up is False
            assert lag_rcpt.exhaustive is False
            assert any("embed_watermark_lagging" in r for r in lag_rcpt.non_exhaustive_reasons)

            # 2. Run EmbedWorker -> now exhaustive=True & proves_absence=True!
            emb = DeterministicHashEmbeddingProvider()
            EmbedWorker(emb).run_once(conn, company_id=wid)
            caught_up = certify_org_reporting_tree_scope(
                conn,
                company_id=wid,
                principal_id="actor:helena",
                snapshot_seq=1,
                as_of=T1300,
                root_actor_id="actor:helena",
                predicate=substring_predicate("penalty"),
                predicate_description="check penalty after catchup",
                require_exhaustive=True,
            )
            assert caught_up.watermarks_caught_up is True
            assert caught_up.proves_absence is True

            # 3. Live PgHybridRetriever returning 0 hits MUST NEVER produce exhaustive=True!
            sres = PgHybridRetriever(embedding_provider=emb, allow_cache_write=False).search(
                conn,
                RetrievalQuery(wid, "actor:helena", 1, T1300, "nonexistent_term_xyz99"),
            )
            assert sres.hits == ()
            kw_rcpt = receipt_from_keyword_search(
                sres, predicate_description="keyword search for nonexistent term"
            )
            assert kw_rcpt.exhaustive is False
            with pytest.raises(IncompleteScopeProofError):
                receipt_from_keyword_search(
                    sres, predicate_description="cannot certify", require_exhaustive=True
                )

        # 4. EXPLAIN (ANALYZE, BUFFERS) on 2,000 historical superseded edges -> idx_edges_dst_bitemp
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
            dconn.cursor() as dcur,
        ):
            dcur.execute(
                """
                INSERT INTO entity_edges (
                    company_id, src_entity_id, edge_kind, dst_entity_id,
                    commit_seq, available_at, superseded_seq, superseded_available_at, is_active
                )
                SELECT %s, 'actor:emp_' || gs, 'reports_to', 'actor:mgr_' || (gs %% 200),
                       1, %s, 2, %s, TRUE
                  FROM generate_series(1, 2000) AS gs
                """,
                (wid, T1200, T1400),
            )
            dcur.execute("ANALYZE entity_edges")
            dcur.execute(
                """
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT src_entity_id
                  FROM entity_edges
                 WHERE company_id = %s
                   AND dst_entity_id = 'actor:mgr_7'
                   AND edge_kind = 'reports_to'
                   AND is_active = TRUE
                   AND commit_seq <= 1
                   AND available_at <= %s
                   AND (
                       superseded_seq IS NULL
                       OR superseded_seq > 1
                       OR superseded_available_at > %s
                   )
                """,
                (wid, T1300, T1300),
            )
            plan = "\n".join(r[0] for r in dcur.fetchall())
            assert "idx_edges_dst_bitemporal" in plan or "dst_entity_id_edge_kind_commit" in plan
            assert "Seq Scan" not in plan
    finally:
        company_purger(wid)
