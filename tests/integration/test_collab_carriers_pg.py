"""Live PostgreSQL 17 integration tests for TC-16 collaboration carriers & non-digital venues.

Covers all 4 TC-16 Acceptance Criteria & Counterexamples end-to-end against real PG 17 + PgBouncer:
1. Sent messages are immutable; forwarding preserves original sender provenance & NEVER shifts
   original commitments' ``owner_id`` onto the forwarder; attachments pin exact ``(entity_id,
   version)``; private-channel threads never bridge into public channels;
2. Meeting 3-stage separation: a meeting scheduled at 14:20 for [15:00, 15:30) with transcript
   published for 15:45 NEVER leaks transcript content at 14:30 or 15:35 slices; cancelling a
   future meeting atomically frees its ``resource_reservations`` via ``cancelled_commit_seq``;
3. Document carrier & derived operation ledger: pure ACL change, rename, view (``shown``), and
   comments NEVER increment ``content_edit_count``; commenting ``@unauthorized_colleague`` NEVER
   grants that user ``observe()`` access; fabricated ``binary_sha256`` rejected while real CAS
   bytes succeed;
4. Non-digital venue actions enforce eligibility & ``tstzrange`` exclusion and emit private
   participant-only ``venue_receipt`` (never impersonating written public messages); hard
   deterministic failures roll back 100%, while failing optional semantic checkers commit with
   ``semantic_check.status == 'unverified'`` (never faked as ``'passed'``).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    GroupBootstrapSpec,
    SeedEntitySpec,
)
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.tools import (
    ERR_ATTACHMENT_UNAVAILABLE,
    ERR_IMMUTABLE_ENTITY,
    ERR_INVALID_ARGUMENTS,
    ERR_RESERVATION_CONFLICT,
    ERR_UNAUTHORIZED_ACTION,
    ToolCallRequest,
)
from pgcompany.domains import build_default_registry
from pgcompany.domains.knowledge_collab import (
    KnowledgeCollabPack,
    SemanticCheckRecord,
    SemanticWriteDraft,
    derive_document_action_ledger,
    group_thread_messages,
)
from pgcompany.kernel.acl import record_shown_visibility_receipt
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.bootstrap import bootstrap_company
from pgcompany.simulation.observe import observe, read_entity_as
from pgcompany.store import tool_queries
from pgcompany.store.cas import LocalCASStore

T1400 = datetime(2026, 9, 22, 14, 0, tzinfo=UTC)
T1420 = datetime(2026, 9, 22, 14, 20, tzinfo=UTC)
T1430 = datetime(2026, 9, 22, 14, 30, tzinfo=UTC)
T1500 = datetime(2026, 9, 22, 15, 0, tzinfo=UTC)
T1510 = datetime(2026, 9, 22, 15, 10, tzinfo=UTC)
T1530 = datetime(2026, 9, 22, 15, 30, tzinfo=UTC)
T1535 = datetime(2026, 9, 22, 15, 35, tzinfo=UTC)
T1545 = datetime(2026, 9, 22, 15, 45, tzinfo=UTC)
T1600 = datetime(2026, 9, 22, 16, 0, tzinfo=UTC)
T1630 = datetime(2026, 9, 22, 16, 30, tzinfo=UTC)


def _bootstrap_carrier_company(
    conn: psycopg.Connection[object],
    reg: DomainPackRegistry,
) -> tuple[uuid.UUID, int]:
    spec = CompanyBootstrapSpec(
        org_name="Carrier Integrity Corp",
        domain_pack="knowledge_collab",
        root_seed="tc16-carriers",
        start_time=T1400 - timedelta(hours=2),
        horizon_end=T1400 + timedelta(days=3),
        expected_internal_headcount=4,
        expected_external_count=1,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="Director",
                capabilities=("budget_approver", "group_admin", "acl_admin", "field_access"),
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Lead",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:priya",
                actor_kind="internal",
                display_name="Priya",
                role_title="Finance",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:maya",
                actor_kind="internal",
                display_name="Maya",
                role_title="Remote Analyst",
                reports_to="actor:daniel",
                extra_profile={"remote_only": True},
            ),
            ActorBootstrapSpec(
                actor_id="actor:ext_claire",
                actor_kind="external",
                display_name="Claire",
                role_title="Client",
            ),
        ),
        groups=(
            GroupBootstrapSpec(
                group_id="space:finance",
                group_kind="space",
                display_name="Finance Space",
                member_actor_ids=("actor:helena", "actor:priya"),
            ),
            GroupBootstrapSpec(
                group_id="chan:priv_fin",
                group_kind="channel",
                display_name="Private Finance Channel",
                member_actor_ids=("actor:helena", "actor:priya"),
            ),
            GroupBootstrapSpec(
                group_id="chan:public_all",
                group_kind="channel",
                display_name="All Hands Channel",
                member_actor_ids=("actor:helena", "actor:daniel", "actor:priya", "actor:maya"),
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Carrier Integrity Charter."),
        seed_entities=(
            SeedEntitySpec(
                entity_id="doc:budget",
                entity_type="document",
                title="Q4 Budget v1",
                body_text="Initial budget draft v1.",
                author_actor_id="actor:priya",
                visibility="internal",
            ),
        ),
    )
    bres = bootstrap_company(conn, spec, registry=reg)
    return bres.company_id, bres.tick0_commit_seq


@pytest.mark.pg_integration
def test_tc16_acceptance_1_immutable_message_forwarding_versioned_attachments_and_threads(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = _bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 1. Daniel sends msg:orig attaching doc:budget@v1 + creating obligation ob:gu_commit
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

            # Counterexample 1a: In-place edit of sent message is strictly REJECTED!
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

            # Revise doc:budget to v2 -> msg:orig MUST remain pinned to doc:budget@v1!
            r_doc2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:doc_v2",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1420,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:budget",
                        "title": "Q4 Budget v2",
                        "body": "Updated budget v2.",
                    },
                ),
                registry=reg,
            )
            assert r_doc2.status == "committed" and r_doc2.commit_seq is not None
            seq = r_doc2.commit_seq

            # Counterexample 1b: Priya forwards msg:orig to Helena -> original author & obligation
            # owner_id ('actor:daniel') NEVER drift to forwarder 'actor:priya'!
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

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT owner_id, state FROM obligations "
                    "WHERE company_id = %s AND obligation_id = 'ob:gu_commit'",
                    (cid,),
                )
                assert cur.fetchone() == ("actor:daniel", "open")  # NEVER drifted to actor:priya!

                cur.execute(
                    "SELECT dst_entity_id, metadata_json->>'original_author_id' "
                    "FROM entity_edges WHERE company_id = %s "
                    "AND src_entity_id = 'msg:fwd_to_helena' AND edge_kind = 'forwards'",
                    (cid,),
                )
                assert cur.fetchone() == ("msg:orig", "actor:daniel")

                cur.execute(
                    "SELECT (metadata_json->>'pinned_version')::int FROM entity_edges "
                    "WHERE company_id = %s AND src_entity_id = 'msg:orig' "
                    "AND edge_kind = 'attaches' AND dst_entity_id = 'doc:budget'",
                    (cid,),
                )
                assert cur.fetchone() == (1,)  # Pinned to v1 even though doc:budget is now v2!

            # 2. Private channel thread aggregation & cross-container leak block!
            r_proot = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:priv_root",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1430,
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

            # Attempting to reply to private channel thread inside public channel -> REJECTED!
            r_leak = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:priv_leak",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="send_message",
                    arguments={
                        "message_kind": "chat",
                        "channel_id": "chan:public_all",
                        "reply_to_entity_id": "msg:priv_root",
                        "body": "Let's go with v2.",
                    },
                ),
                registry=reg,
            )
            assert r_leak.status == "rejected"
            assert r_leak.error_code == ERR_UNAUTHORIZED_ACTION

            # Legitimate in-container reply inherits chan:priv_fin & groups under msg:priv_root!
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

            # Non-member Maya NEVER sees chan:priv_fin thread in observe()!
            maya_env = observe(
                conn, company_id=cid, principal_id="actor:maya", snapshot_seq=seq, as_of=T1500
            )
            assert all(
                r.entity_id not in ("msg:priv_root", "msg:priv_rep1") for r in maya_env.records
            )
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_tc16_acceptance_2_meeting_three_stage_bitemporal_isolation_and_cancel_slot(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = _bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Stage 1 & 2: 14:20 schedule meeting for [15:00, 15:30)
            r_sched = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:mtg_sched",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1420,
                    tool_name="schedule_meeting",
                    arguments={
                        "meeting_id": "mtg:review_1500",
                        "title": "Q4 Delivery Review",
                        "attendees": ["actor:helena", "actor:daniel"],
                        "start_at": T1500.isoformat(),
                        "end_at": T1530.isoformat(),
                        "agenda": "Confirm Q4 delivery milestones.",
                    },
                ),
                registry=reg,
            )
            assert r_sched.status == "scheduled" and r_sched.commit_seq is not None
            seq = r_sched.commit_seq

            # Stage 2 occupancy conflict: overlapping [15:15, 15:45) rejected by PG GiST exclusion!
            r_clash = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:mtg_clash",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="schedule_meeting",
                    arguments={
                        "title": "Conflicting Sync",
                        "attendees": ["actor:daniel", "actor:maya"],
                        "start_at": (T1500 + timedelta(minutes=15)).isoformat(),
                        "end_at": T1545.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert r_clash.status == "rejected"
            assert r_clash.error_code == ERR_RESERVATION_CONFLICT

            # Reject premature transcript publish at 15:10 (< 15:30 end_at)
            r_premature = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:tr_early",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1510,
                    tool_name="publish_meeting_transcript",
                    arguments={
                        "meeting_id": "mtg:review_1500",
                        "transcript_body": "Premature transcript",
                    },
                ),
                registry=reg,
            )
            assert r_premature.status == "rejected"
            assert r_premature.error_code == ERR_INVALID_ARGUMENTS

            # Stage 3: At 15:30, publish independent transcript with available_at = 15:45!
            r_tr = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:tr_pub",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1530,
                    tool_name="publish_meeting_transcript",
                    arguments={
                        "meeting_id": "mtg:review_1500",
                        "transcript_available_at": T1545.isoformat(),
                        "generation_mode": "stepwise",
                        "turns": [
                            {
                                "speaker_id": "actor:helena",
                                "text": "Confirmed milestone shift to Nov 18.",
                                "offset_seconds": 30,
                            },
                            {
                                "speaker_id": "actor:daniel",
                                "text": "Understood, updating delivery tracker.",
                                "offset_seconds": 120,
                            },
                        ],
                    },
                ),
                registry=reg,
            )
            assert r_tr.status == "committed" and r_tr.commit_seq is not None
            seq = r_tr.commit_seq

            # Acceptance #2 Bitemporal Proof: at 14:30 AND 15:35, transcript MUST NOT be exposed!
            for early_t in (T1430, T1535):
                env_early = observe(
                    conn,
                    company_id=cid,
                    principal_id="actor:daniel",
                    snapshot_seq=seq,
                    as_of=early_t,
                )
                assert all(r.entity_id != "transcript:mtg:review_1500" for r in env_early.records)
                with pytest.raises(AccessDeniedError):
                    read_entity_as(
                        conn,
                        company_id=cid,
                        principal_id="actor:daniel",
                        entity_id="transcript:mtg:review_1500",
                        snapshot_seq=seq,
                        as_of=early_t,
                    )

            # At 15:45, attendee Daniel sees transcript; non-attendee Priya STILL denied!
            tr_rec = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="transcript:mtg:review_1500",
                snapshot_seq=seq,
                as_of=T1545,
            )
            assert tr_rec.entity_type == "transcript"
            assert "Nov 18" in tr_rec.body_text
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:priya",
                    entity_id="transcript:mtg:review_1500",
                    snapshot_seq=seq,
                    as_of=T1545,
                )

            # Cancel future meeting -> frees [16:00, 16:30) slot atomically & blocks transcript!
            r_book2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:mtg_1600",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1545,
                    tool_name="schedule_meeting",
                    arguments={
                        "meeting_id": "mtg:cancel_me",
                        "title": "Tentative 16:00",
                        "attendees": ["actor:helena", "actor:daniel"],
                        "start_at": T1600.isoformat(),
                        "end_at": T1630.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert r_book2.status == "scheduled" and r_book2.commit_seq is not None
            seq = r_book2.commit_seq

            r_cancel = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:cancel_1600",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1545,
                    tool_name="cancel_meeting",
                    arguments={"meeting_id": "mtg:cancel_me", "reason": "No longer needed"},
                ),
                registry=reg,
            )
            assert r_cancel.status == "committed" and r_cancel.commit_seq is not None
            seq = r_cancel.commit_seq

            # Re-booking the exact [16:00, 16:30) slot now SUCCEEDS!
            r_rebook = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:rebook_1600",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1545,
                    tool_name="schedule_meeting",
                    arguments={
                        "meeting_id": "mtg:replacement_1600",
                        "title": "Replacement 16:00",
                        "attendees": ["actor:helena", "actor:daniel"],
                        "start_at": T1600.isoformat(),
                        "end_at": T1630.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert r_rebook.status == "scheduled"
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_tc16_acceptance_3_document_ledger_acl_rename_non_granting_comments_and_cas_bytes(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    reg = build_default_registry()
    cas = LocalCASStore(tmp_path / "cas")
    blob_sha: str | None = None
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = _bootstrap_carrier_company(conn, reg)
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

            # v1: Create finance-restricted document with real CAS binary_sha256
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

            # Record real 'shown' visibility receipt (view action)
            record_shown_visibility_receipt(
                conn,
                company_id=cid,
                principal_id="actor:priya",
                entity_id="doc:board_deck",
                version=3,
                at_sim_time=T1430,
                commit_seq=seq,
            )

            # Acceptance #3: Comment @mentioning unauthorized actor:maya NEVER grants read access!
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

            # Maya STILL cannot observe doc:board_deck OR comment:board_1!
            maya_env = observe(
                conn, company_id=cid, principal_id="actor:maya", snapshot_seq=seq, as_of=T1500
            )
            assert all(
                r.entity_id not in ("doc:board_deck", "comment:board_1") for r in maya_env.records
            )
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:maya",
                    entity_id="doc:board_deck",
                    snapshot_seq=seq,
                    as_of=T1500,
                )

            # Author deletes comment positionally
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

            # Derive authoritative ledger -> content_edit_count MUST still be 1!
            with conn.transaction(), conn.cursor() as cur:
                v_rows, s_rows, e_rows = tool_queries.fetch_entity_audit_history(
                    cur, company_id=cid, entity_id="doc:board_deck", snapshot_seq=seq, as_of=T1510
                )
            ledger_before = derive_document_action_ledger(
                entity_id="doc:board_deck",
                version_rows=v_rows,
                shown_rows=s_rows,
                event_rows=e_rows,
            )
            assert ledger_before.current_version == 3
            assert ledger_before.content_edit_count == 1  # ACL + rename + view + comment != edit!
            assert [a.action_kind for a in ledger_before.actions] == [
                "create",
                "acl_change",
                "rename",
                "view",
                "comment",
                "comment_delete",
            ]

            # Real body edit (v4) -> content_edit_count advances 1 -> 2!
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
                v_rows2, s_rows2, e_rows2 = tool_queries.fetch_entity_audit_history(
                    cur, company_id=cid, entity_id="doc:board_deck", snapshot_seq=seq, as_of=T1530
                )
            ledger_after = derive_document_action_ledger(
                entity_id="doc:board_deck",
                version_rows=v_rows2,
                shown_rows=s_rows2,
                event_rows=e_rows2,
            )
            assert ledger_after.current_version == 4
            assert ledger_after.content_edit_count == 2
    finally:
        company_purger(cid)
        if blob_sha is not None:
            with (
                psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
                dconn.cursor() as cur,
            ):
                cur.execute("DELETE FROM blob_objects WHERE binary_sha256 = %s", (blob_sha,))


@pytest.mark.pg_integration
def test_tc16_acceptance_4_non_digital_venues_hard_rollback_and_semantic_unverified(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    class _FailingSemanticChecker:
        @property
        def checker_id(self) -> str:
            return "failing_llm_checker"

        def check(self, draft: SemanticWriteDraft) -> SemanticCheckRecord:
            _ = draft
            raise TimeoutError("checker upstream timeout")

    reg = DomainPackRegistry()
    reg.register(KnowledgeCollabPack(semantic_checker=_FailingSemanticChecker()))

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = _bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 1. Non-digital phone call with external Claire reserves [14:00, 14:30)
            r_call = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:phone_call",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="record_venue_action",
                    arguments={
                        "venue_receipt_id": "venue:call_claire",
                        "venue_kind": "phone_call",
                        "location": "phone",
                        "participants": ["actor:ext_claire"],
                        "start_at": T1400.isoformat(),
                        "end_at": T1430.isoformat(),
                        "outcome_summary": "Claire verbally confirmed Nov 18 review slot.",
                    },
                ),
                registry=reg,
            )
            assert r_call.status == "scheduled" and r_call.commit_seq is not None
            seq = r_call.commit_seq

            # Overlapping meeting on Daniel during [14:15, 14:45) fails with full rollback!
            r_overlap = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:venue_overlap",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1400,
                    tool_name="schedule_meeting",
                    arguments={
                        "title": "Overlap",
                        "attendees": ["actor:daniel", "actor:helena"],
                        "start_at": (T1400 + timedelta(minutes=15)).isoformat(),
                        "end_at": (T1430 + timedelta(minutes=15)).isoformat(),
                    },
                ),
                registry=reg,
            )
            assert r_overlap.status == "rejected"
            assert r_overlap.error_code == ERR_RESERVATION_CONFLICT

            # Hard rollback check: commit_seq did NOT advance!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                assert cur.fetchone() == (seq,)
                # Venue receipt NEVER masquerades as a written 'message' entity!
                cur.execute(
                    "SELECT count(*) FROM entity_versions "
                    "WHERE company_id = %s AND entity_type = 'message'",
                    (cid,),
                )
                assert cur.fetchone() == (0,)

            # Hidden before end_at (14:20); visible to participants at 14:30; denied to Helena
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:daniel",
                    entity_id="venue:call_claire",
                    snapshot_seq=seq,
                    as_of=T1420,
                )
            v_rec = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:ext_claire",
                entity_id="venue:call_claire",
                snapshot_seq=seq,
                as_of=T1430,
            )
            assert v_rec.entity_type == "venue_receipt"
            assert v_rec.metadata["is_written_publication"] is False
            # Failing semantic checker recorded status='unverified' (NEVER 'passed')!
            assert v_rec.metadata["semantic_check"] == {
                "status": "unverified",
                "checker_id": "failing_llm_checker",
                "findings": [],
                "error_kind": "TimeoutError",
            }
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:helena",
                    entity_id="venue:call_claire",
                    snapshot_seq=seq,
                    as_of=T1430,
                )

            # 2. Remote-only Maya blocked on site_visit; certified Helena passes field_inspection!
            r_remote_bad = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:maya_site_bad",
                    worker_epoch=1,
                    actor_id="actor:maya",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="record_venue_action",
                    arguments={
                        "venue_kind": "site_visit",
                        "location": "Client Warehouse",
                        "start_at": T1500.isoformat(),
                        "end_at": T1530.isoformat(),
                        "outcome_summary": "Walkthrough",
                    },
                ),
                registry=reg,
            )
            assert r_remote_bad.status == "rejected"
            assert r_remote_bad.error_code == ERR_UNAUTHORIZED_ACTION

            r_field = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:helena_field",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="record_venue_action",
                    arguments={
                        "venue_kind": "field_inspection",
                        "location": "Plant Floor 2",
                        "location_resource_id": "site:plant_floor_2",
                        "start_at": T1500.isoformat(),
                        "end_at": T1530.isoformat(),
                        "outcome_summary": "Safety gauges verified in spec.",
                    },
                ),
                registry=reg,
            )
            assert r_field.status == "scheduled"
    finally:
        company_purger(cid)
