"""Live PG 17 integration tests for TC-16 Message, Attachment Pinning & Thread Isolation."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from tests.integration._collab_carrier_fixture import (
    T1400,
    T1420,
    T1430,
    T1500,
    bootstrap_carrier_company,
)

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.tools import (
    ERR_IMMUTABLE_ENTITY,
    ERR_UNAUTHORIZED_ACTION,
    ToolCallRequest,
)
from pgcompany.domains import build_default_registry
from pgcompany.domains.knowledge_collab import MessageMetadata, group_thread_messages
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe, read_entity_as


@pytest.mark.pg_integration
def test_tc16_immutable_message_forwarding_and_obligation_preservation(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1a: sent message immutability, provenance-preserving forward & zero drift."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            r_send = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:send1",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:orig",
                        "recipients": ["actor:priya"],
                        "subject": "Q4 Budget Commitment",
                        "body": "I commit to finalizing budget numbers by Friday.",
                        "attachments": [{"entity_id": "doc:budget", "version": 1}],
                        "delegated_obligation": {
                            "obligation_id": "ob:gu_commit",
                            "owner_id": "actor:daniel",
                            "required_artifact": "Final Q4 budget",
                        },
                    },
                ),
                registry=reg,
            )
            assert r_send.status == "committed" and r_send.commit_seq is not None
            seq = r_send.commit_seq

            # In-place edit of sent message rejected!
            r_edit_msg = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:edit_sent_msg",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1420,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:orig",
                        "recipients": ["actor:priya"],
                        "body": "Tampered history!",
                    },
                ),
                registry=reg,
            )
            assert r_edit_msg.status == "rejected"
            assert r_edit_msg.error_code == ERR_IMMUTABLE_ENTITY

            # Priya forwards msg:orig to Helena -> original commitment stays owned by Daniel!
            r_fwd = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:fwd1",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:fwd_to_helena",
                        "recipients": ["actor:helena"],
                        "subject": "Fwd: Q4 Budget Commitment",
                        "body": "FYI, forwarding Daniel's commitment.",
                        "forward_of_entity_id": "msg:orig",
                    },
                ),
                registry=reg,
            )
            assert r_fwd.status == "committed" and r_fwd.commit_seq is not None
            seq = r_fwd.commit_seq

            # PG Round-Trip Pydantic validation on both stored messages!
            orig_rec = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:priya",
                entity_id="msg:orig",
                snapshot_seq=seq,
                as_of=T1430,
            )
            orig_meta = MessageMetadata.model_validate(orig_rec.metadata)
            assert orig_meta.delegated_obligation_ids == ("ob:gu_commit",)

            fwd_rec = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:helena",
                entity_id="msg:fwd_to_helena",
                snapshot_seq=seq,
                as_of=T1430,
            )
            fwd_meta = MessageMetadata.model_validate(fwd_rec.metadata)
            assert fwd_meta.forward_ref is not None
            assert fwd_meta.forward_ref.original_author_id == "actor:daniel"

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT owner_id, state FROM obligations "
                    "WHERE company_id = %s AND obligation_id = 'ob:gu_commit'",
                    (cid,),
                )
                assert cur.fetchone() == ("actor:daniel", "open")
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_tc16_pinned_attachment_read_record_consistency_and_revocation_no_fallback(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-3 regression: read_record() attachments match pinned v1 AND drop to () on revoke."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 1. Attach doc:budget@v1 ("Q4 Budget v1") to msg:with_v1_att
            r_send = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:pin_send",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:with_v1_att",
                        "recipients": ["actor:daniel"],
                        "subject": "Budget v1 attached",
                        "body": "Attached v1 budget.",
                        "attachments": [{"entity_id": "doc:budget", "version": 1}],
                    },
                ),
                registry=reg,
            )
            assert r_send.status == "committed" and r_send.commit_seq is not None
            seq = r_send.commit_seq

            # 2. Update doc:budget to v2 ("Q4 Budget v2 UPDATED")
            r_v2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:pin_v2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1420,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:budget",
                        "title": "Q4 Budget v2 UPDATED",
                        "body": "New v2 numbers.",
                    },
                ),
                registry=reg,
            )
            assert r_v2.status == "committed" and r_v2.commit_seq is not None
            seq = r_v2.commit_seq

            # 3. read_record(msg) MUST return v1 in BOTH attachments[] & attachment_refs!
            r_read = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:pin_read_1",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1420,
                    tool_name="read_record",
                    arguments={"entity_id": "msg:with_v1_att"},
                ),
                registry=reg,
            )
            assert r_read.status == "committed"
            att_list = r_read.result["attachments"]
            meta_refs = r_read.result["metadata"]["attachment_refs"]
            assert len(att_list) == 1 and len(meta_refs) == 1
            assert att_list[0]["entity_id"] == "doc:budget"
            assert att_list[0]["version"] == 1
            assert att_list[0]["title"] == "Q4 Budget v1"
            assert meta_refs[0]["version"] == 1
            assert meta_refs[0]["title"] == "Q4 Budget v1"

            # 4. Revoke doc:budget to private (Priya only) -> Daniel MUST NOT fall back to v1!
            r_rev = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:pin_rev",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="update_document_acl",
                    arguments={"entity_id": "doc:budget", "visibility": "private"},
                ),
                registry=reg,
            )
            assert r_rev.status == "committed" and r_rev.commit_seq is not None
            seq = r_rev.commit_seq

            dan_msg = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="msg:with_v1_att",
                snapshot_seq=seq,
                as_of=T1430,
            )
            assert dan_msg.attachments == ()  # Revoked doc pruned cleanly; ZERO v1 fallback!

            # Author Priya (still authorized) continues seeing pinned v1!
            priya_msg = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:priya",
                entity_id="msg:with_v1_att",
                snapshot_seq=seq,
                as_of=T1430,
            )
            assert len(priya_msg.attachments) == 1
            assert priya_msg.attachments[0].version == 1
            assert priya_msg.attachments[0].title == "Q4 Budget v1"
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_tc16_private_thread_aggregation_and_recipients_bypass_blocked(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-4 regression: block cross-container thread leaks via channel_id AND recipients[]."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Seed private channel root + private chat DM
            r_proot = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:priv_root",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:priv_root",
                        "message_kind": "chat",
                        "channel_id": "chan:priv_fin",
                        "body": "Private finance thread: capex ceiling is $2M.",
                    },
                ),
                registry=reg,
            )
            assert r_proot.status == "committed" and r_proot.commit_seq is not None
            seq = r_proot.commit_seq

            r_dm = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:dm_root",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:dm_root",
                        "message_kind": "chat",
                        "recipients": ["actor:helena"],
                        "body": "Private DM between Priya and Helena.",
                    },
                ),
                registry=reg,
            )
            assert r_dm.status == "committed" and r_dm.commit_seq is not None
            seq = r_dm.commit_seq

            # All 5 cross-container leak attempts (via channel_id AND recipients[]) MUST fail!
            leak_cases: list[tuple[str, dict[str, Any]]] = [
                (
                    "leak_ch",
                    {"channel_id": "chan:public_all", "reply_to_entity_id": "msg:priv_root"},
                ),
                (
                    "leak_rcpt_pub",
                    {"recipients": ["chan:public_all"], "reply_to_entity_id": "msg:priv_root"},
                ),
                (
                    "leak_rcpt_nonmem",
                    {"recipients": ["actor:maya"], "reply_to_entity_id": "msg:priv_root"},
                ),
                (
                    "leak_rcpt_ext",
                    {"recipients": ["actor:ext_claire"], "reply_to_entity_id": "msg:priv_root"},
                ),
                (
                    "leak_dm_pub",
                    {"recipients": ["chan:public_all"], "reply_to_entity_id": "msg:dm_root"},
                ),
            ]
            for tag, extra_args in leak_cases:
                r_bad = execute_tool(
                    conn,
                    ToolCallRequest(
                        company_id=cid,
                        command_id=f"tc16:{tag}",
                        worker_epoch=1,
                        actor_id="actor:priya",
                        observed_seq=seq,
                        as_of=T1420,
                        tool_name="send_message",
                        arguments={"message_kind": "chat", "body": "Leak attempt", **extra_args},
                    ),
                    registry=reg,
                )
                assert r_bad.status == "rejected", f"{tag} unexpectedly committed!"
                assert r_bad.error_code == ERR_UNAUTHORIZED_ACTION

            # Valid in-container reply succeeds and aggregates cleanly for Helena (hidden from Maya)
            r_prep = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:priv_rep",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1500,
                    tool_name="send_message",
                    arguments={
                        "message_id": "msg:priv_rep1",
                        "message_kind": "chat",
                        "reply_to_entity_id": "msg:priv_root",
                        "body": "Agreed, proceed with v2.",
                    },
                ),
                registry=reg,
            )
            assert r_prep.status == "committed" and r_prep.commit_seq is not None
            seq = r_prep.commit_seq

            helena_env = observe(
                conn, company_id=cid, principal_id="actor:helena", snapshot_seq=seq, as_of=T1500
            )
            priv_threads = [
                t
                for t in group_thread_messages(helena_env.records)
                if t.channel_id == "chan:priv_fin"
            ]
            assert len(priv_threads) == 1
            assert [m.entity_id for m in priv_threads[0].messages] == [
                "msg:priv_root",
                "msg:priv_rep1",
            ]

            for outsider in ("actor:maya", "actor:ext_claire"):
                out_env = observe(
                    conn, company_id=cid, principal_id=outsider, snapshot_seq=seq, as_of=T1500
                )
                assert all(
                    r.entity_id not in ("msg:priv_root", "msg:priv_rep1", "msg:dm_root")
                    for r in out_env.records
                )
    finally:
        company_purger(cid)
