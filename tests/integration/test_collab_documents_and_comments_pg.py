"""Live PG 17 integration tests for TC-16 Documents, Comments, ACL Cascade & Audit Ledger."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path

import psycopg
import pytest
from tests.integration._collab_carrier_fixture import (
    T1400,
    T1420,
    T1430,
    T1500,
    T1510,
    T1530,
    bootstrap_carrier_company,
)

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.retrieval import RetrievalQuery
from pgcompany.contracts.tools import (
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_UNAUTHORIZED_ACTION,
    ToolCallRequest,
)
from pgcompany.domains import build_default_registry
from pgcompany.domains.knowledge_collab import (
    DocumentCommentMetadata,
    DocumentMetadata,
    derive_document_action_ledger,
)
from pgcompany.kernel.acl import record_shown_visibility_receipt
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.retrieval.pg_hybrid import PgHybridRetriever
from pgcompany.simulation.observe import observe, read_entity_as
from pgcompany.store import readonly, tool_queries
from pgcompany.store.cas import LocalCASStore


@pytest.mark.pg_integration
def test_tc16_document_ledger_acl_rename_non_granting_comments_and_cas_bytes(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Acceptance #3: real CAS bytes, ACL/rename/view/comment != edit, @mention zero grant."""
    reg = build_default_registry()
    cas = LocalCASStore(tmp_path / "cas")
    blob_sha: str | None = None
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction():
                bmeta = cas.put_bytes(
                    conn, b"%PDF-1.7 real binary bytes", mime_type="application/pdf"
                )
            blob_sha = bmeta.binary_sha256

            # Fabricated binary_sha256 rejected!
            r_fake = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:doc_fake_bin",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:board_deck",
                        "title": "Board Deck",
                        "body": "Confidential financial slides.",
                        "space_id": "space:finance",
                        "visibility": "container",
                        "binary_sha256": "0" * 64,
                    },
                ),
                registry=reg,
            )
            assert r_fake.status == "rejected"
            assert r_fake.error_code == ERR_ATTACHMENT_UNAVAILABLE

            # v1: Create finance-restricted document with real CAS binary_sha256 + custom metadata
            r_v1 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:doc_v1",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:board_deck",
                        "title": "Board Deck Draft",
                        "body": "Confidential financial slides.",
                        "path": "/BoardDeck.pdf",
                        "space_id": "space:finance",
                        "visibility": "container",
                        "binary_sha256": blob_sha,
                        "metadata": {"custom_tag": "board_q4"},
                    },
                ),
                registry=reg,
            )
            assert r_v1.status == "committed" and r_v1.commit_seq is not None
            seq = r_v1.commit_seq

            # v2: Pure ACL update -> MUST NOT increment content_edit_count!
            r_v2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:doc_acl",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1420,
                    tool_name="update_document_acl",
                    arguments={
                        "entity_id": "doc:board_deck",
                        "visibility": "custom",
                        "shared_with": ["actor:priya"],
                    },
                ),
                registry=reg,
            )
            assert r_v2.status == "committed" and r_v2.commit_seq is not None
            seq = r_v2.commit_seq

            # v3: Pure rename -> entity_id preserved, content_edit_count STILL 1!
            r_v3 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:doc_ren",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="rename_document",
                    arguments={
                        "entity_id": "doc:board_deck",
                        "new_title": "Board Deck Final",
                        "new_path": "/BoardDeckFinal.pdf",
                    },
                ),
                registry=reg,
            )
            assert r_v3.status == "committed" and r_v3.commit_seq is not None
            seq = r_v3.commit_seq

            record_shown_visibility_receipt(
                conn,
                company_id=cid,
                principal_id="actor:priya",
                entity_id="doc:board_deck",
                version=3,
                at_sim_time=T1430,
                commit_seq=seq,
            )

            # Comment @mentioning unauthorized actor:maya NEVER grants read access!
            r_cmt = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:doc_cmt",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1500,
                    tool_name="comment_on_document",
                    arguments={
                        "target_entity_id": "doc:board_deck",
                        "comment_id": "comment:board_1",
                        "body": "FYI @actor:maya please check slide 4 once shared.",
                        "mentions": ["actor:maya"],
                        "anchor": {"section": "Slide 4"},
                    },
                ),
                registry=reg,
            )
            assert r_cmt.status == "committed" and r_cmt.commit_seq is not None
            seq = r_cmt.commit_seq

            # PG Round-Trip Pydantic checks on live document + comment!
            doc_rec = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:priya",
                entity_id="doc:board_deck",
                snapshot_seq=seq,
                as_of=T1500,
            )
            dmeta = DocumentMetadata.model_validate(doc_rec.metadata)
            assert dmeta.custom_metadata == {"custom_tag": "board_q4"}
            assert dmeta.content_edit_count == 1
            cmt_rec = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:priya",
                entity_id="comment:board_1",
                snapshot_seq=seq,
                as_of=T1500,
            )
            DocumentCommentMetadata.model_validate(cmt_rec.metadata)

            # Maya STILL cannot observe doc:board_deck OR comment:board_1!
            maya_env = observe(
                conn, company_id=cid, principal_id="actor:maya", snapshot_seq=seq, as_of=T1500
            )
            assert all(
                r.entity_id not in ("doc:board_deck", "comment:board_1") for r in maya_env.records
            )

            r_del = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:doc_cmt_del",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1510,
                    tool_name="delete_document_comment",
                    arguments={"comment_id": "comment:board_1"},
                ),
                registry=reg,
            )
            assert r_del.status == "committed" and r_del.commit_seq is not None
            seq = r_del.commit_seq

            with conn.transaction(), conn.cursor() as cur:
                v_rows, s_rows, e_rows = tool_queries.fetch_entity_audit_history(
                    cur, company_id=cid, entity_id="doc:board_deck", snapshot_seq=seq, as_of=T1510
                )
            ledger = derive_document_action_ledger(
                entity_id="doc:board_deck",
                version_rows=v_rows,
                shown_rows=s_rows,
                event_rows=e_rows,
            )
            assert ledger.current_version == 3
            assert ledger.content_edit_count == 1
            assert [a.action_kind for a in ledger.actions] == [
                "create",
                "acl_change",
                "rename",
                "view",
                "comment",
                "comment_delete",
            ]

            # Real content edit (v4) advances content_edit_count 1 -> 2!
            r_v4 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:doc_v4",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1530,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:board_deck",
                        "title": "Board Deck Final",
                        "body": "Revised financial slides with Q4 actuals.",
                    },
                ),
                registry=reg,
            )
            assert r_v4.status == "committed" and r_v4.commit_seq is not None
            seq = r_v4.commit_seq

            with conn.transaction(), conn.cursor() as cur:
                v2, s2, e2 = tool_queries.fetch_entity_audit_history(
                    cur, company_id=cid, entity_id="doc:board_deck", snapshot_seq=seq, as_of=T1530
                )
            assert (
                derive_document_action_ledger(
                    entity_id="doc:board_deck", version_rows=v2, shown_rows=s2, event_rows=e2
                ).content_edit_count
                == 2
            )
    finally:
        company_purger(cid)
        if blob_sha is not None:
            with (
                psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
                dconn.cursor() as cur,
            ):
                cur.execute("DELETE FROM blob_objects WHERE binary_sha256 = %s", (blob_sha,))


@pytest.mark.pg_integration
def test_tc16_document_acl_revocation_cascades_comments_and_hybrid_search(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-1 regression: revoking doc ACL cascades to doc_comment, hybrid search & memories."""
    reg = build_default_registry()
    retriever = PgHybridRetriever()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 1. Priya publishes @internal doc + writes comment quoting unique secret token
            r_doc = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:casc_doc",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:pricing_policy",
                        "title": "Pricing Policy",
                        "body": "Baseline margin floor is XYLOPHONE42PCT.",
                        "visibility": "internal",
                    },
                ),
                registry=reg,
            )
            assert r_doc.status == "committed" and r_doc.commit_seq is not None
            seq = r_doc.commit_seq

            r_cmt = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:casc_cmt",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1420,
                    tool_name="comment_on_document",
                    arguments={
                        "target_entity_id": "doc:pricing_policy",
                        "comment_id": "comment:secret_quote",
                        "body": "Keep XYLOPHONE42PCT confidential after final sign-off.",
                        "anchor": {"section": "Pricing", "quote": "Margin floor XYLOPHONE42PCT"},
                    },
                ),
                registry=reg,
            )
            assert r_cmt.status == "committed" and r_cmt.commit_seq is not None
            seq = r_cmt.commit_seq

            # Maya records a subjective memory referencing the comment BEFORE revocation
            record_actor_memory(
                conn,
                company_id=cid,
                actor_id="actor:maya",
                memory_kind="belief",
                content_text="Comment noted XYLOPHONE42PCT margin floor.",
                observed_seq=seq,
                observed_at=T1420,
                source_entity_refs=("comment:secret_quote",),
            )

            # Before revoke: Maya sees both doc and comment in observe() & hybrid BM25 search!
            hits_before = retriever.search(
                conn,
                RetrievalQuery(
                    company_id=cid,
                    principal_id="actor:maya",
                    snapshot_seq=seq,
                    as_of=T1420,
                    query_text="XYLOPHONE42PCT",
                    enable_vector=False,
                ),
            )
            assert {"doc:pricing_policy", "comment:secret_quote"} <= {
                h.entity_id for h in hits_before.hits
            }

            # 2. Priya revokes doc:pricing_policy -> private!
            r_rev = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:casc_rev",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="update_document_acl",
                    arguments={"entity_id": "doc:pricing_policy", "visibility": "private"},
                ),
                registry=reg,
            )
            assert r_rev.status == "committed" and r_rev.commit_seq is not None
            assert r_rev.result["cascaded_comment_count"] == 1
            seq = r_rev.commit_seq

            # 3. After revoke: Maya has ZERO access via observe(), read_entity_as(), AND search()!
            maya_env = observe(
                conn, company_id=cid, principal_id="actor:maya", snapshot_seq=seq, as_of=T1430
            )
            assert all(
                r.entity_id not in ("doc:pricing_policy", "comment:secret_quote")
                for r in maya_env.records
            )
            assert maya_env.memories == ()  # strict_revoke invalidated comment-derived memory!

            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:maya",
                    entity_id="comment:secret_quote",
                    snapshot_seq=seq,
                    as_of=T1430,
                )

            hits_after = retriever.search(
                conn,
                RetrievalQuery(
                    company_id=cid,
                    principal_id="actor:maya",
                    snapshot_seq=seq,
                    as_of=T1430,
                    query_text="XYLOPHONE42PCT",
                    enable_vector=False,
                ),
            )
            assert hits_after.hits == ()

            # Author Priya STILL finds both doc and comment cleanly!
            priya_hits = retriever.search(
                conn,
                RetrievalQuery(
                    company_id=cid,
                    principal_id="actor:priya",
                    snapshot_seq=seq,
                    as_of=T1430,
                    query_text="XYLOPHONE42PCT",
                    enable_vector=False,
                ),
            )
            assert {"doc:pricing_policy", "comment:secret_quote"} <= {
                h.entity_id for h in priya_hits.hits
            }
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_tc16_non_author_publish_visibility_hijack_blocked_and_audit_history_acl(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-5 & P2-1 regressions: non-author ACL hijack blocked + private draft filtered."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 1. P1-5: Daniel tries to lock Priya out of doc:budget via publish_document
            r_hijack = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:hijack",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:budget",
                        "title": "Q4 Budget v1",
                        "body": "Initial budget draft v1.",
                        "visibility": "private",
                    },
                ),
                registry=reg,
            )
            assert r_hijack.status == "rejected"
            assert r_hijack.error_code == ERR_UNAUTHORIZED_ACTION

            # Priya still reads her own document!
            assert (
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:priya",
                    entity_id="doc:budget",
                    snapshot_seq=seq,
                    as_of=T1400,
                ).entity_id
                == "doc:budget"
            )

            # 2. P2-1: Private draft v1 -> sanitized public @internal v2
            r_draft = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:priv_v1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:acq_memo",
                        "title": "SECRET_ACQUISITION_TARGET_V1",
                        "body": "Private draft naming Target Alpha.",
                        "visibility": "private",
                    },
                ),
                registry=reg,
            )
            assert r_draft.status == "committed" and r_draft.commit_seq is not None
            seq = r_draft.commit_seq

            r_pub = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:pub_v2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1420,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:acq_memo",
                        "title": "Public Q4 Update",
                        "body": "Sanitized Q4 strategy summary.",
                        "visibility": "internal",
                    },
                ),
                registry=reg,
            )
            assert r_pub.status == "committed" and r_pub.commit_seq is not None
            seq = r_pub.commit_seq

            # Role-scoped audit history for Maya MUST filter out private v1 title!
            with conn.transaction(), conn.cursor() as cur:
                maya_toks = readonly.fetch_live_principal_tokens(
                    cur, company_id=cid, principal_id="actor:maya"
                )
                v_maya, _, _ = tool_queries.fetch_entity_audit_history(
                    cur,
                    company_id=cid,
                    entity_id="doc:acq_memo",
                    snapshot_seq=seq,
                    as_of=T1420,
                    principal_tokens=maya_toks,
                )
                v_sys, _, _ = tool_queries.fetch_entity_audit_history(
                    cur,
                    company_id=cid,
                    entity_id="doc:acq_memo",
                    snapshot_seq=seq,
                    as_of=T1420,
                )
            assert [r[4] for r in v_maya] == ["Public Q4 Update"]
            assert [r[4] for r in v_sys] == ["SECRET_ACQUISITION_TARGET_V1", "Public Q4 Update"]
    finally:
        company_purger(cid)
