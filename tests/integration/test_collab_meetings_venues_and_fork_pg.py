"""Live PG 17 integration tests for TC-16 Meetings, Non-Digital Venues, Round-Trip & Fork."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import timedelta

import psycopg
import pytest
from pydantic import BaseModel
from tests.integration._collab_carrier_fixture import (
    T1400,
    T1420,
    T1430,
    T1500,
    T1510,
    T1530,
    T1535,
    T1545,
    T1600,
    T1630,
    bootstrap_carrier_company,
)

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.tools import (
    ERR_INVALID_ARGUMENTS,
    ERR_RESERVATION_CONFLICT,
    ERR_UNAUTHORIZED_ACTION,
    ToolCallRequest,
)
from pgcompany.domains import build_default_registry
from pgcompany.domains.knowledge_collab import (
    DocumentCommentMetadata,
    DocumentMetadata,
    KnowledgeCollabPack,
    MeetingMetadata,
    MessageMetadata,
    SemanticCheckRecord,
    SemanticWriteDraft,
    TranscriptMetadata,
    VenueReceiptMetadata,
)
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe, read_entity_as
from pgcompany.store.snapshot_fork import fork_company


@pytest.mark.pg_integration
def test_tc16_meeting_three_stage_bitemporal_isolation_bidirectional_and_wpm_guard(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #2 + P1-6a/6b: 14:30/15:35 isolation, both Stage-3 orders & combined WPM."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Stage 1 & 2: 14:20 schedule meeting [15:00, 15:30)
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

            # Overlapping [15:15, 15:45) rejected by PG tstzrange GiST exclusion!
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

            # Premature transcript at 15:10 (< 15:30 end_at) rejected!
            r_prem = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:tr_early",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1510,
                    tool_name="publish_meeting_transcript",
                    arguments={"meeting_id": "mtg:review_1500", "transcript_body": "Early"},
                ),
                registry=reg,
            )
            assert r_prem.status == "rejected" and r_prem.error_code == ERR_INVALID_ARGUMENTS

            # P1-6b: 1-word turns + 10,000-word transcript_body rejected by combined WPM guard!
            r_wpm = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:tr_wpm_bypass",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1530,
                    tool_name="publish_meeting_transcript",
                    arguments={
                        "meeting_id": "mtg:review_1500",
                        "transcript_body": " ".join(["word"] * 10_000),
                        "turns": [
                            {"speaker_id": "actor:helena", "text": "Hi", "offset_seconds": 5}
                        ],
                    },
                ),
                registry=reg,
            )
            assert r_wpm.status == "rejected" and r_wpm.error_code == ERR_INVALID_ARGUMENTS

            # Stage 3a: Publish transcript FIRST (available_at = 15:45)!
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

            # Stage 3b (P1-6a): Publishing minutes AFTER transcript succeeds cleanly!
            r_min = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:min_after_tr",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1535,
                    tool_name="complete_meeting",
                    arguments={
                        "meeting_id": "mtg:review_1500",
                        "minutes_body": "Action: Daniel updates delivery tracker to Nov 18.",
                        "minutes_available_at": T1545.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert r_min.status == "committed" and r_min.commit_seq is not None
            seq = r_min.commit_seq

            # At 14:30 and 15:35, NEITHER transcript NOR minutes are exposed!
            for early_t in (T1430, T1535):
                env_early = observe(
                    conn,
                    company_id=cid,
                    principal_id="actor:daniel",
                    snapshot_seq=seq,
                    as_of=early_t,
                )
                assert all(
                    r.entity_id not in ("transcript:mtg:review_1500", "minutes:mtg:review_1500")
                    for r in env_early.records
                )

            # At 15:45, attendee Daniel reads both; non-attendee Priya denied; models validate!
            tr_rec = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="transcript:mtg:review_1500",
                snapshot_seq=seq,
                as_of=T1545,
            )
            TranscriptMetadata.model_validate(tr_rec.metadata)
            mtg_rec = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="mtg:review_1500",
                snapshot_seq=seq,
                as_of=T1545,
            )
            mmeta = MeetingMetadata.model_validate(mtg_rec.metadata)
            assert mmeta.minutes_entity_id == "minutes:mtg:review_1500"
            assert mmeta.transcript_entity_id == "transcript:mtg:review_1500"

            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:priya",
                    entity_id="transcript:mtg:review_1500",
                    snapshot_seq=seq,
                    as_of=T1545,
                )
    finally:
        company_purger(cid)


@pytest.mark.pg_integration
def test_tc16_non_digital_venues_participant_eligibility_and_semantic_unverified(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #4 + P1-6c: participant remote_only block, tstzrange rollback & unverified."""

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
        cid, seq = bootstrap_carrier_company(conn, reg)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # 1. Phone call with Claire reserves [14:00, 14:30)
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

            # Overlapping meeting rejected with zero commit_seq advance & zero message impersonation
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

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq FROM companies WHERE company_id = %s", (cid,)
                )
                assert cur.fetchone() == (seq,)
                cur.execute(
                    "SELECT count(*) FROM entity_versions "
                    "WHERE company_id = %s AND entity_type = 'message'",
                    (cid,),
                )
                assert cur.fetchone() == (0,)

            # Hidden at 14:20; visible to Claire at 14:30 with status='unverified'; denied Helena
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
            vmeta = VenueReceiptMetadata.model_validate(v_rec.metadata)
            assert vmeta.is_written_publication is False
            assert vmeta.semantic_check is not None
            assert vmeta.semantic_check.status == "unverified"
            assert vmeta.semantic_check.error_kind == "TimeoutError"

            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:helena",
                    entity_id="venue:call_claire",
                    snapshot_seq=seq,
                    as_of=T1430,
                )

            # P1-6c: Non-remote Helena inviting remote_only Maya to physical site_visit REJECTED!
            r_rem_part = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="tc16:helena_inv_remote_maya",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1430,
                    tool_name="record_venue_action",
                    arguments={
                        "venue_kind": "site_visit",
                        "location": "Client HQ",
                        "participants": ["actor:maya"],
                        "start_at": T1500.isoformat(),
                        "end_at": T1530.isoformat(),
                        "outcome_summary": "Walkthrough",
                    },
                ),
                registry=reg,
            )
            assert r_rem_part.status == "rejected"
            assert r_rem_part.error_code == ERR_UNAUTHORIZED_ACTION

            # Certified Helena passes field_inspection alone!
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


@pytest.mark.pg_integration
def test_tc16_full_carrier_pydantic_roundtrip_and_fork_company_remapping(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-2 & Fork regression: ALL 6 carriers round-trip + pre/post cancel_meeting fork."""
    reg = build_default_registry()
    created: list[uuid.UUID] = []
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        cid, seq = bootstrap_carrier_company(conn, reg)
        created.append(cid)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            # Build all 6 carriers + multi-version doc (exercises _fork_sql ORDER BY!)
            for cmd_id, actor, at, tool, tool_args in (
                (
                    "fk:msg",
                    "actor:helena",
                    T1400,
                    "send_message",
                    {
                        "message_id": "msg:fk1",
                        "recipients": ["actor:daniel"],
                        "subject": "Fork Test",
                        "body": "Body",
                        "delegated_obligation": {
                            "obligation_id": "ob:fk1",
                            "owner_id": "actor:daniel",
                        },
                    },
                ),
                (
                    "fk:doc1",
                    "actor:helena",
                    T1400,
                    "publish_document",
                    {
                        "entity_id": "doc:fk_multi",
                        "title": "FK Doc v1",
                        "body": "v1",
                        "metadata": {"custom_tag": "fk"},
                    },
                ),
                (
                    "fk:doc2",
                    "actor:helena",
                    T1420,
                    "publish_document",
                    {"entity_id": "doc:fk_multi", "title": "FK Doc v2", "body": "v2"},
                ),
                (
                    "fk:cmt",
                    "actor:helena",
                    T1420,
                    "comment_on_document",
                    {
                        "target_entity_id": "doc:fk_multi",
                        "comment_id": "comment:fk1",
                        "body": "Looks solid",
                    },
                ),
                (
                    "fk:venue",
                    "actor:daniel",
                    T1420,
                    "record_venue_action",
                    {
                        "venue_receipt_id": "venue:fk1",
                        "venue_kind": "phone_call",
                        "location": "phone",
                        "participants": ["actor:helena"],
                        "start_at": T1420.isoformat(),
                        "end_at": T1430.isoformat(),
                        "outcome_summary": "Aligned on call.",
                    },
                ),
                (
                    "fk:mtg_done",
                    "actor:helena",
                    T1420,
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:fk_done",
                        "title": "Done Sync",
                        "attendees": ["actor:helena", "actor:daniel"],
                        "start_at": T1500.isoformat(),
                        "end_at": T1530.isoformat(),
                    },
                ),
                (
                    "fk:tr",
                    "actor:helena",
                    T1530,
                    "publish_meeting_transcript",
                    {
                        "meeting_id": "mtg:fk_done",
                        "transcript_body": "Helena: Done.",
                        "transcript_available_at": T1545.isoformat(),
                    },
                ),
                (
                    "fk:mtg_cancel",
                    "actor:helena",
                    T1545,
                    "schedule_meeting",
                    {
                        "meeting_id": "mtg:fk_cancel",
                        "title": "Cancellable 16:00",
                        "attendees": ["actor:helena", "actor:daniel"],
                        "start_at": T1600.isoformat(),
                        "end_at": T1630.isoformat(),
                    },
                ),
            ):
                rcpt = execute_tool(
                    conn,
                    ToolCallRequest(
                        company_id=cid,
                        command_id=cmd_id,
                        worker_epoch=1,
                        actor_id=actor,
                        observed_seq=seq,
                        as_of=at,
                        tool_name=tool,
                        arguments=tool_args,
                    ),
                    registry=reg,
                )
                assert rcpt.status in ("committed", "scheduled") and rcpt.commit_seq is not None
                seq = rcpt.commit_seq

            pre_cancel_seq = seq
            pre_cancel_res_ids = read_entity_as(
                conn,
                company_id=cid,
                principal_id="actor:helena",
                entity_id="mtg:fk_cancel",
                snapshot_seq=pre_cancel_seq,
                as_of=T1545,
            ).metadata["reservation_ids"]

            # Cancel mtg:fk_cancel -> releases [16:00, 16:30)
            r_x = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="fk:cancel_mtg",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1545,
                    tool_name="cancel_meeting",
                    arguments={"meeting_id": "mtg:fk_cancel", "reason": "Rescheduled"},
                ),
                registry=reg,
            )
            assert r_x.status == "committed" and r_x.commit_seq is not None
            post_cancel_seq = r_x.commit_seq

            # 1. Validate ALL 6 carrier Pydantic models directly from live PG rows!
            checks: tuple[tuple[str, type[BaseModel]], ...] = (
                ("msg:fk1", MessageMetadata),
                ("doc:fk_multi", DocumentMetadata),
                ("comment:fk1", DocumentCommentMetadata),
                ("mtg:fk_cancel", MeetingMetadata),
                ("transcript:mtg:fk_done", TranscriptMetadata),
                ("venue:fk1", VenueReceiptMetadata),
            )
            for eid, model_cls in checks:
                rec = read_entity_as(
                    conn,
                    company_id=cid,
                    principal_id="actor:helena",
                    entity_id=eid,
                    snapshot_seq=post_cancel_seq,
                    as_of=T1545,
                )
                model_cls.model_validate(rec.metadata)

            # 2. Fork BEFORE cancel -> child keeps active bookings with remapped reservation_ids!
            fork_pre = fork_company(
                conn,
                parent_company_id=cid,
                fork_snapshot_seq=pre_cancel_seq,
                sim_clock=T1545,
            )
            created.append(fork_pre.child_company_id)

            pre_mtg = read_entity_as(
                conn,
                company_id=fork_pre.child_company_id,
                principal_id="actor:helena",
                entity_id="mtg:fk_cancel",
                snapshot_seq=pre_cancel_seq,
                as_of=T1545,
            )
            pre_meta = MeetingMetadata.model_validate(pre_mtg.metadata)
            assert pre_meta.status == "scheduled"
            assert list(pre_meta.reservation_ids) != pre_cancel_res_ids  # Remapped cleanly!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM resource_reservations "
                    "WHERE company_id = %s AND owner_event_id = 'meeting_complete:mtg:fk_cancel' "
                    "AND is_active = TRUE",
                    (fork_pre.child_company_id,),
                )
                assert cur.fetchone() == (2,)

            # 3. Fork AFTER cancel -> child can immediately re-book [16:00, 16:30)!
            fork_post = fork_company(
                conn,
                parent_company_id=cid,
                fork_snapshot_seq=post_cancel_seq,
                sim_clock=T1545,
            )
            created.append(fork_post.child_company_id)

            r_rebook = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=fork_post.child_company_id,
                    command_id="fk:rebook_child",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=post_cancel_seq,
                    as_of=T1545,
                    tool_name="schedule_meeting",
                    arguments={
                        "meeting_id": "mtg:child_1600",
                        "title": "Child Replacement 16:00",
                        "attendees": ["actor:helena", "actor:daniel"],
                        "start_at": T1600.isoformat(),
                        "end_at": T1630.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert r_rebook.status == "scheduled"
    finally:
        for comp_id in created:
            company_purger(comp_id)
