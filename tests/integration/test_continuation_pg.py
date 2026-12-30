"""Live PG 17 integration tests for TC-15 Terminal Continuation ``continue_company()`` (Plan 12).

Covers TC-15 Acceptance #5:
1. Parent finished company stays byte-for-byte unchanged (0 rows added, remains 'finished');
2. Zero-copy CAS sharing: 0 bytes added on disk and ``blob_objects.ref_count`` incremented
   atomically across parallel continuations;
3. Clock regression guard: ``start_time < parent_as_of`` rejected with ``ClockRegressionError``
   and 0 orphan child rows;
4. Invalid ``ContinuationDelta`` (dangling target or reporting cycle) rolls back atomically with
   0 orphan child companies;
5. Unresolved parent ``open`` obligations honestly carry over (overdue debt never wiped!), while
   completed ``done`` outcomes do NOT replay;
6. Two parallel Q2 continuations (Q2-A expansion/transfer vs Q2-B departure/revocation) branch
   from the exact same frozen Q1 snapshot without cross-contamination, preserving Q1's historical
   bitemporal reporting tree!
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
    ActorDepartureSpec,
    ActorTransferSpec,
    ArrivalFlowSpec,
    BootstrapValidationError,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    ContinuationDelta,
    ContinuationSpec,
    GroupBootstrapSpec,
    OutcomeBootstrapSpec,
    RoutineBootstrapSpec,
    RoutineCadenceSpec,
    SeedEntitySpec,
)
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    KernelCommand,
    ObligationWrite,
    ReservationSpec,
)
from pgcompany.contracts.observation import AccessDeniedError
from pgcompany.contracts.simulation import ClockRegressionError
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.memories import record_actor_memory
from pgcompany.simulation.bootstrap import bootstrap_company, continue_company
from pgcompany.simulation.observe import observe, read_entity_as
from pgcompany.store.cas import LocalCASStore
from pgcompany.store.snapshot_fork import create_logical_snapshot

Q1_START = datetime(2026, 10, 1, 8, 0, tzinfo=UTC)
Q1_END = datetime(2026, 10, 31, 17, 0, tzinfo=UTC)
Q2_START = datetime(2026, 11, 2, 8, 0, tzinfo=UTC)
Q2_END = datetime(2026, 11, 30, 17, 0, tzinfo=UTC)


def _dir_total_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


@pytest.mark.pg_integration
def test_acceptance_5_terminal_continuation_zero_copy_honest_debt_and_parallel_branches(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    dom_reg = build_default_registry()
    cas = LocalCASStore(tmp_path / "cas")
    created_companies: list[uuid.UUID] = []
    blob_sha: str | None = None

    try:
        # 1. Bootstrap Q1 parent company with 2 outcomes (1 will finish, 1 remains open overdue!)
        q1_spec = CompanyBootstrapSpec(
            org_name="Helios Advisory Q1",
            domain_pack="knowledge_collab",
            root_seed="helios-q1",
            start_time=Q1_START,
            horizon_end=Q1_END,
            expected_internal_headcount=4,
            expected_external_count=1,
            actors=(
                ActorBootstrapSpec(
                    actor_id="actor:helena",
                    actor_kind="internal",
                    display_name="Helena",
                    role_title="Director",
                    capabilities=("budget_approver", "group_admin", "acl_admin"),
                ),
                ActorBootstrapSpec(
                    actor_id="actor:daniel",
                    actor_kind="internal",
                    display_name="Daniel",
                    role_title="Manager",
                    reports_to="actor:helena",
                ),
                ActorBootstrapSpec(
                    actor_id="actor:maya",
                    actor_kind="internal",
                    display_name="Maya",
                    role_title="Analyst",
                    reports_to="actor:daniel",
                ),
                ActorBootstrapSpec(
                    actor_id="actor:priya",
                    actor_kind="internal",
                    display_name="Priya",
                    role_title="Finance",
                    reports_to="actor:helena",
                ),
                ActorBootstrapSpec(
                    actor_id="actor:ext_client",
                    actor_kind="external",
                    display_name="Client",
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
            ),
            charter=CharterBootstrapSpec(body_text="Q1 Charter v1."),
            outcomes=(
                OutcomeBootstrapSpec(
                    obligation_id="ob:q1_completed",
                    owner_id="actor:maya",
                    requester_id="actor:daniel",
                    due_at=Q1_START + timedelta(days=10),
                    required_artifact="doc:q1_report",
                ),
                OutcomeBootstrapSpec(
                    obligation_id="ob:q1_overdue_debt",
                    owner_id="actor:priya",
                    requester_id="actor:helena",
                    due_at=Q1_START + timedelta(days=20),
                    required_artifact="doc:q1_audit",
                ),
            ),
            routines=(
                RoutineBootstrapSpec(
                    obligation_id="ob:weekly_review",
                    owner_id="actor:daniel",
                    requester_id="actor:helena",
                    required_artifact="Weekly review log",
                    cadence=RoutineCadenceSpec(frequency="weekly", local_time="10:00", weekday=0),
                ),
            ),
        )

        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            q1_res = bootstrap_company(conn, q1_spec, registry=dom_reg)
            q1_id = q1_res.company_id
            created_companies.append(q1_id)

            # Attach a 128 KiB CAS blob and close ob:q1_completed (leaving ob:q1_overdue_debt open!)
            with conn.transaction():
                blob_meta = cas.put_bytes(conn, b"X" * (128 * 1024), mime_type="application/pdf")
            blob_sha = blob_meta.binary_sha256

            close_cmd = KernelCommand(
                company_id=q1_id,
                command_id="q1:close_report",
                worker_epoch=1,
                actor_id="actor:maya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=q1_res.tick0_commit_seq,
                occurred_at=Q1_END,
                tool_name="publish_document",
                expected_versions={"doc:q1_report": 0},
                entity_writes=(
                    EntityWrite(
                        entity_id="doc:q1_report",
                        entity_type="document",
                        title="Q1 Final Report",
                        body_text="Completed Q1 report with PDF attachment.",
                        acl_tokens=(INTERNAL_TOKEN_ID,),
                        available_at=Q1_END,
                        binary_sha256=blob_sha,
                    ),
                ),
                obligation_writes=(
                    ObligationWrite(
                        obligation_id="ob:q1_completed",
                        owner_id="actor:maya",
                        requester_id="actor:daniel",
                        source_entity_id="doc:org_charter",
                        obligation_kind="outcome",
                        state="done",
                        due_at=Q1_START + timedelta(days=10),
                        required_artifact="doc:q1_report",
                        close_with_witness=True,
                    ),
                ),
                events=(EventSpec(event_type="q1_report_done", entity_refs=("doc:q1_report",)),),
            )
            close_rcpt = commit_command(conn, close_cmd)
            q1_final_seq = close_rcpt.commit_seq
            assert q1_final_seq is not None

            # Mark Q1 parent company 'finished' at Q1_END (terminal immutable!)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'finished', sim_clock = %s "
                    "WHERE company_id = %s",
                    (Q1_END, q1_id),
                )

            cas_bytes_before = _dir_total_bytes(tmp_path / "cas")

            # 2. Negative guard: start_time earlier than Q1_END MUST raise ClockRegressionError!
            bad_clock_child_id = uuid.uuid4()
            with pytest.raises(ClockRegressionError):
                continue_company(
                    conn,
                    parent_company_id=q1_id,
                    from_snapshot_seq=q1_final_seq,
                    child_company_id=bad_clock_child_id,
                    continuation_spec=ContinuationSpec(
                        start_time=Q1_END - timedelta(hours=1),
                        horizon_end=Q2_END,
                    ),
                )
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM companies WHERE company_id = %s", (bad_clock_child_id,)
                )
                assert cur.fetchone() == (0,)

            # 3. Negative guard: ContinuationDelta forming a reporting cycle rolls back 100%!
            bad_child_id = uuid.uuid4()
            with pytest.raises(BootstrapValidationError) as cyc_exc:
                continue_company(
                    conn,
                    parent_company_id=q1_id,
                    from_snapshot_seq=q1_final_seq,
                    child_company_id=bad_child_id,
                    continuation_spec=ContinuationSpec(
                        start_time=Q2_START,
                        horizon_end=Q2_END,
                        delta=ContinuationDelta(
                            transfers=(
                                ActorTransferSpec(
                                    actor_id="actor:helena", new_reports_to="actor:maya"
                                ),
                            )
                        ),
                    ),
                )
            assert any(e.error_code == "REPORTING_CYCLE" for e in cyc_exc.value.errors)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM companies WHERE company_id = %s", (bad_child_id,))
                assert cur.fetchone() == (0,), "Failed continuation leaked orphan child company!"

            # 4a. Parallel Continuation Q2-A: normal expansion + charter v2 + bitemporal transfer
            q2a = continue_company(
                conn,
                parent_company_id=q1_id,
                from_snapshot_seq=q1_final_seq,
                continuation_spec=ContinuationSpec(
                    new_org_name="Helios Advisory Q2-A (Expansion)",
                    start_time=Q2_START,
                    horizon_end=Q2_END,
                    delta=ContinuationDelta(
                        new_charter=CharterBootstrapSpec(body_text="Q2 Charter v2 expanded."),
                        new_actors=(
                            ActorBootstrapSpec(
                                actor_id="actor:nina",
                                actor_kind="internal",
                                display_name="Nina",
                                role_title="Senior Analyst",
                                reports_to="actor:helena",
                            ),
                        ),
                        transfers=(
                            ActorTransferSpec(
                                actor_id="actor:maya",
                                new_reports_to="actor:helena",
                                new_role_title="Lead Analyst",
                            ),
                        ),
                        new_outcomes=(
                            OutcomeBootstrapSpec(
                                obligation_id="ob:q2_launch",
                                owner_id="actor:nina",
                                requester_id="actor:helena",
                                due_at=Q2_START + timedelta(days=14),
                                required_artifact="doc:q2_launch_plan",
                            ),
                        ),
                    ),
                ),
            )
            created_companies.append(q2a.child_company_id)

            # 4b. Parallel Continuation Q2-B: key-person departure counterfactual (Priya departs!)
            q2b = continue_company(
                conn,
                parent_company_id=q1_id,
                from_snapshot_seq=q1_final_seq,
                continuation_spec=ContinuationSpec(
                    new_org_name="Helios Advisory Q2-B (Departure Counterfactual)",
                    start_time=Q2_START,
                    horizon_end=Q2_END,
                    delta=ContinuationDelta(
                        departures=(
                            ActorDepartureSpec(
                                actor_id="actor:priya",
                                reassign_open_obligations_to="actor:daniel",
                                reason="resigned_end_of_q1",
                            ),
                        )
                    ),
                ),
            )
            created_companies.append(q2b.child_company_id)

            # 5. Assert ALL Plan 12 & TC-15 Acceptance #5 invariants!
            # (a) ZERO CAS disk bytes added; blob_objects.ref_count == 3 (Q1 + Q2-A + Q2-B)!
            assert _dir_total_bytes(tmp_path / "cas") == cas_bytes_before
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT ref_count FROM blob_objects WHERE binary_sha256 = %s", (blob_sha,)
                )
                assert cur.fetchone() == (3,)

                # (b) Parent Q1 stayed completely untouched & still 'finished' at q1_final_seq
                cur.execute(
                    "SELECT lifecycle_state, current_commit_seq, sim_clock "
                    "FROM companies WHERE company_id = %s",
                    (q1_id,),
                )
                assert cur.fetchone() == ("finished", q1_final_seq, Q1_END)

                # (c) Q2-A honestly carried over ob:q1_overdue_debt (still open, owned by priya),
                #     did NOT resurrect ob:q1_completed (still done), and added ob:q2_launch!
                assert "ob:q1_overdue_debt" in q2a.carried_open_obligation_ids
                assert "ob:q1_completed" not in q2a.carried_open_obligation_ids
                assert q2a.continuation_generation == 1
                assert q2a.added_obligation_ids == ("ob:q2_launch",)

                # Bitemporal transfer in Q2-A preserved Q1's historical reports_to edge!
                cur.execute(
                    "SELECT dst_entity_id, superseded_seq FROM entity_edges "
                    "WHERE company_id = %s AND src_entity_id = 'actor:maya' "
                    "AND edge_kind = 'reports_to' ORDER BY commit_seq ASC",
                    (q2a.child_company_id,),
                )
                maya_edges = cur.fetchall()
                assert len(maya_edges) == 2
                assert maya_edges[0][0] == "actor:daniel" and maya_edges[0][1] is not None
                assert maya_edges[1][0] == "actor:helena" and maya_edges[1][1] is None

                # (d) Q2-B is completely independent of Q2-A: Priya deactivated & debt reassigned!
                cur.execute(
                    "SELECT is_active FROM actors "
                    "WHERE company_id = %s AND actor_id = 'actor:priya'",
                    (q2b.child_company_id,),
                )
                assert cur.fetchone() == (False,)
                cur.execute(
                    "SELECT owner_id, state FROM obligations "
                    "WHERE company_id = %s AND obligation_id = 'ob:q1_overdue_debt'",
                    (q2b.child_company_id,),
                )
                assert cur.fetchone() == ("actor:daniel", "open")
                # Q2-A never saw Q2-B's departure (Priya still active & owns debt in Q2-A!)
                cur.execute(
                    "SELECT is_active FROM actors "
                    "WHERE company_id = %s AND actor_id = 'actor:priya'",
                    (q2a.child_company_id,),
                )
                assert cur.fetchone() == (True,)
    finally:
        for cid in created_companies:
            company_purger(cid)
        if blob_sha is not None:
            with (
                psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
                dconn.cursor() as cur,
            ):
                cur.execute("DELETE FROM blob_objects WHERE binary_sha256 = %s", (blob_sha,))


@pytest.mark.pg_integration
def test_harden_tc15_departure_revocation_delta_validation_subgroups_reservations_and_mid_snapshot(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """P1-2, P1-4 & P2-2 regressions:
    1. Offboarding revokes INTERNAL_TOKEN_ID + all tokens, blocks observe()/read_entity_as() on
       charter & internal docs, invalidates strict_revoke memories, preserves pre-departure Q1
       historical visibility, deactivates departed reports_to edge, and rejects unassigned
       active subordinates with UNREASSIGNED_SUBORDINATE;
    2. ContinuationDelta validates new_routines, new_outcomes, new_arrival_flows,
       new_seed_entities, new_groups, and transfers.add_group_ids (zero orphan companies);
    3. new_groups.member_group_ids persists nested subgroup memberships & propagates ACL tokens;
    4. Completed Q1 resource_reservations stay is_active=TRUE without blocking Q2 bookings;
    5. inherit_parent_arrival_flows=True carries over standing flows;
    6. Historical from_snapshot_seq resolves snapshot sim_clock (no false ClockRegressionError)."""
    dom_reg = build_default_registry()
    created_companies: list[uuid.UUID] = []
    q1_mid_time = Q1_START + timedelta(days=10)

    q1_spec = CompanyBootstrapSpec(
        org_name="Atlas Risk Q1",
        domain_pack="knowledge_collab",
        root_seed="atlas-q1",
        start_time=Q1_START,
        horizon_end=Q1_END,
        expected_internal_headcount=4,
        expected_external_count=1,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="VP",
                capabilities=("budget_approver", "group_admin", "acl_admin"),
            ),
            ActorBootstrapSpec(
                actor_id="actor:priya",
                actor_kind="internal",
                display_name="Priya",
                role_title="Finance Lead",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:junior",
                actor_kind="internal",
                display_name="Junior Analyst",
                role_title="Analyst",
                reports_to="actor:priya",
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Ops Lead",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:ext_client",
                actor_kind="external",
                display_name="Client",
                role_title="Client",
            ),
        ),
        groups=(
            GroupBootstrapSpec(
                group_id="space:fin",
                group_kind="space",
                display_name="Finance Space",
                member_actor_ids=("actor:helena", "actor:priya"),
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Atlas Q1 Charter."),
        seed_entities=(
            SeedEntitySpec(
                entity_id="doc:internal_secret",
                entity_type="document",
                title="Internal Margin Policy",
                body_text="CONFIDENTIAL: minimum margin is 38%.",
                author_actor_id="actor:helena",
                visibility="internal",
            ),
        ),
        arrival_flows=(
            ArrivalFlowSpec(
                flow_id="flow:q1_standing",
                title="Standing Client Feed",
                channel="external_written",
                sender_actor_id="actor:ext_client",
                recipient_actor_ids=("actor:daniel",),
                distribution="fixed_interval",
                mean_interval_minutes=14_400.0,  # every 10 days
                first_offset_minutes=60.0,
                scenario_brief="Periodic standing inquiry.",
            ),
        ),
    )

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            q1_res = bootstrap_company(conn, q1_spec, registry=dom_reg)
            q1_id = q1_res.company_id
            created_companies.append(q1_id)

            # Record Priya's subjective memory referencing doc:internal_secret
            record_actor_memory(
                conn,
                company_id=q1_id,
                actor_id="actor:priya",
                memory_kind="belief",
                content_text="Minimum margin policy is 38%.",
                observed_seq=q1_res.tick0_commit_seq,
                observed_at=Q1_START + timedelta(hours=1),
                source_entity_refs=("doc:internal_secret",),
            )

            # Book a Q1 meeting reservation at [Q1_START+2h, Q1_START+3h) and freeze mid snapshot
            q1_res_id = uuid.uuid4()
            mtg_rcpt = commit_command(
                conn,
                KernelCommand(
                    company_id=q1_id,
                    command_id="q1:book_mtg",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=q1_res.tick0_commit_seq,
                    occurred_at=q1_mid_time,
                    tool_name="schedule_meeting",
                    reservations=(
                        ReservationSpec(
                            reservation_id=q1_res_id,
                            resource_id="actor:helena",
                            start_at=Q1_START + timedelta(hours=2),
                            end_at=Q1_START + timedelta(hours=3),
                            activity_kind="meeting",
                            owner_event_id="mtg:q1_kickoff",
                        ),
                    ),
                    events=(EventSpec(event_type="meeting_booked"),),
                ),
            )
            mid_seq = mtg_rcpt.commit_seq
            assert mid_seq is not None
            create_logical_snapshot(
                conn,
                company_id=q1_id,
                snapshot_kind="manual",
                snapshot_seq=mid_seq,
                sim_clock=q1_mid_time,
            )

            # Advance Q1 further to Q1_END (final_seq > mid_seq)
            end_rcpt = commit_command(
                conn,
                KernelCommand(
                    company_id=q1_id,
                    command_id="q1:closeout",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=mid_seq,
                    occurred_at=Q1_END,
                    tool_name="publish_document",
                    expected_versions={"doc:q1_close": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:q1_close",
                            entity_type="document",
                            title="Q1 Close",
                            body_text="Closed cleanly.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=Q1_END,
                        ),
                    ),
                    events=(EventSpec(event_type="q1_closed"),),
                ),
            )
            final_seq = end_rcpt.commit_seq
            assert final_seq is not None
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE companies SET lifecycle_state = 'finished', sim_clock = %s "
                    "WHERE company_id = %s",
                    (Q1_END, q1_id),
                )

            # 1. P1-2: Departing Priya WITHOUT reassigning active subordinate junior MUST fail!
            bad_sub_id = uuid.uuid4()
            with pytest.raises(BootstrapValidationError) as sub_exc:
                continue_company(
                    conn,
                    parent_company_id=q1_id,
                    from_snapshot_seq=final_seq,
                    child_company_id=bad_sub_id,
                    continuation_spec=ContinuationSpec(
                        start_time=Q2_START,
                        horizon_end=Q2_END,
                        delta=ContinuationDelta(
                            departures=(ActorDepartureSpec(actor_id="actor:priya"),)
                        ),
                    ),
                )
            assert any(e.error_code == "UNREASSIGNED_SUBORDINATE" for e in sub_exc.value.errors)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM companies WHERE company_id = %s", (bad_sub_id,))
                assert cur.fetchone() == (0,)

            # 2. P1-4: Ghost refs in routines / outcomes / flows / seeds / groups / transfers fail!
            bad_delta_id = uuid.uuid4()
            with pytest.raises(BootstrapValidationError) as d_exc:
                continue_company(
                    conn,
                    parent_company_id=q1_id,
                    from_snapshot_seq=final_seq,
                    child_company_id=bad_delta_id,
                    continuation_spec=ContinuationSpec(
                        start_time=Q2_START,
                        horizon_end=Q2_END,
                        delta=ContinuationDelta(
                            new_routines=(
                                RoutineBootstrapSpec(
                                    obligation_id="ob:ghost_rt",
                                    owner_id="actor:ghost_999",
                                    requester_id="actor:ghost_req",
                                    source_entity_id="doc:ghost_src",
                                    required_artifact="Ghost report",
                                ),
                            ),
                            new_outcomes=(
                                OutcomeBootstrapSpec(
                                    obligation_id="ob:ghost_oc",
                                    owner_id="actor:daniel",
                                    requester_id="actor:ghost_req",
                                    source_entity_id="doc:ghost_src",
                                    due_at=Q2_START + timedelta(days=5),
                                    required_artifact="Ghost deliverable",
                                ),
                            ),
                            new_arrival_flows=(
                                ArrivalFlowSpec(
                                    flow_id="flow:ghost",
                                    title="Ghost Flow",
                                    channel="external_written",
                                    sender_actor_id="actor:ghost_sender",
                                    recipient_actor_ids=("actor:ghost_rcpt",),
                                    mean_interval_minutes=1440.0,
                                    scenario_brief="Ghost",
                                ),
                            ),
                            new_seed_entities=(
                                SeedEntitySpec(
                                    entity_id="doc:ghost_seed",
                                    entity_type="document",
                                    title="Ghost",
                                    body_text="Body",
                                    author_actor_id="actor:ghost_author",
                                    shared_with_group_ids=("space:ghost_grp",),
                                ),
                            ),
                            new_groups=(
                                GroupBootstrapSpec(
                                    group_id="team:bad_nest",
                                    group_kind="team",
                                    display_name="Bad",
                                    member_group_ids=("space:ghost_sub",),
                                ),
                            ),
                            transfers=(
                                ActorTransferSpec(
                                    actor_id="actor:daniel",
                                    add_group_ids=("space:ghost_add",),
                                ),
                            ),
                        ),
                    ),
                )
            bad_paths = {e.field_path for e in d_exc.value.errors}
            assert "delta.new_routines[0].owner_id" in bad_paths
            assert "delta.new_outcomes[0].requester_id" in bad_paths
            assert "delta.new_outcomes[0].source_entity_id" in bad_paths
            assert "arrival_flows[0].sender_actor_id" in bad_paths
            assert "delta.new_seed_entities[0].author_actor_id" in bad_paths
            assert "delta.new_groups[0].member_group_ids[0]" in bad_paths
            assert "delta.transfers[0].add_group_ids[0]" in bad_paths
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM companies WHERE company_id = %s", (bad_delta_id,))
                assert cur.fetchone() == (0,)

            # 3. Valid Q2 continuation: Priya departs + junior reassigned + nested subgroup +
            #    inherit_parent_arrival_flows=True!
            q2 = continue_company(
                conn,
                parent_company_id=q1_id,
                from_snapshot_seq=final_seq,
                continuation_spec=ContinuationSpec(
                    new_org_name="Atlas Risk Q2",
                    start_time=Q2_START,
                    horizon_end=Q2_END,
                    inherit_parent_arrival_flows=True,
                    delta=ContinuationDelta(
                        departures=(
                            ActorDepartureSpec(
                                actor_id="actor:priya",
                                reassign_open_obligations_to="actor:daniel",
                            ),
                        ),
                        transfers=(
                            ActorTransferSpec(
                                actor_id="actor:junior", new_reports_to="actor:helena"
                            ),
                        ),
                        new_groups=(
                            GroupBootstrapSpec(
                                group_id="team:parent",
                                group_kind="team",
                                display_name="Parent Leadership Team",
                                member_group_ids=("space:fin",),
                            ),
                        ),
                    ),
                ),
            )
            q2_id = q2.child_company_id
            created_companies.append(q2_id)

            # P2-2: Inherited standing arrival flow was automatically scheduled in Q2!
            assert q2.scheduled_arrival_events >= 2

            # P1-2: Departed Priya has ZERO live access (no charter, no internal_secret, no mems)!
            priya_live = observe(
                conn,
                company_id=q2_id,
                principal_id="actor:priya",
                snapshot_seq=q2.tick0_commit_seq,
                as_of=Q2_START,
            )
            assert priya_live.records == ()
            assert priya_live.memories == ()
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=q2_id,
                    principal_id="actor:priya",
                    entity_id="doc:internal_secret",
                    snapshot_seq=q2.tick0_commit_seq,
                    as_of=Q2_START,
                )
            with pytest.raises(AccessDeniedError):
                read_entity_as(
                    conn,
                    company_id=q2_id,
                    principal_id="actor:priya",
                    entity_id="doc:org_charter",
                    snapshot_seq=q2.tick0_commit_seq,
                    as_of=Q2_START,
                )

            # Bitemporal historical fidelity: Priya's pre-departure Q1 slice STILL reconstructs!
            priya_hist_q1 = observe(
                conn,
                company_id=q2_id,
                principal_id="actor:priya",
                snapshot_seq=mid_seq,
                as_of=q1_mid_time,
            )
            hist_eids = {r.entity_id for r in priya_hist_q1.records}
            assert "doc:internal_secret" in hist_eids
            assert "doc:org_charter" in hist_eids
            assert len(priya_hist_q1.memories) == 1

            # P1-2: Active reporting edges have ZERO rows touching departed actor:priya!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT token_ids FROM principal_token_sets "
                    "WHERE company_id = %s AND principal_id = 'actor:priya'",
                    (q2_id,),
                )
                assert cur.fetchone() == ([],)

                cur.execute(
                    "SELECT src_entity_id, dst_entity_id FROM entity_edges "
                    "WHERE company_id = %s AND edge_kind = 'reports_to' "
                    "AND superseded_seq IS NULL AND is_active = TRUE "
                    "ORDER BY src_entity_id ASC",
                    (q2_id,),
                )
                active_reports = cur.fetchall()
                assert ("actor:junior", "actor:helena") in active_reports
                assert all(
                    src != "actor:priya" and dst != "actor:priya" for src, dst in active_reports
                )

                # P1-4: Nested subgroup persisted AND Helena inherited team:parent token!
                cur.execute(
                    "SELECT member_id, member_kind, is_active FROM group_memberships "
                    "WHERE company_id = %s AND group_id = 'team:parent' "
                    "AND superseded_seq IS NULL",
                    (q2_id,),
                )
                assert cur.fetchall() == [("space:fin", "group", True)]

                cur.execute(
                    "SELECT acl_token_id FROM org_groups "
                    "WHERE company_id = %s AND group_id = 'team:parent'",
                    (q2_id,),
                )
                parent_tok_row = cur.fetchone()
                assert parent_tok_row is not None and parent_tok_row[0] is not None
                cur.execute(
                    "SELECT token_ids FROM principal_token_sets "
                    "WHERE company_id = %s AND principal_id = 'actor:helena'",
                    (q2_id,),
                )
                helena_toks = cur.fetchone()
                assert helena_toks is not None and int(parent_tok_row[0]) in helena_toks[0]

                # P1-4: Historical Q1 reservation stays is_active=TRUE untouched!
                cur.execute(
                    "SELECT is_active, cancelled_commit_seq FROM resource_reservations "
                    "WHERE company_id = %s AND owner_event_id = 'mtg:q1_kickoff'",
                    (q2_id,),
                )
                assert cur.fetchone() == (True, None)

            # Booking a brand-new Q2 meeting on actor:helena succeeds (and advances Q2 seq)
            q2_mtg_rcpt = commit_command(
                conn,
                KernelCommand(
                    company_id=q2_id,
                    command_id="q2:book_mtg",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=q2.tick0_commit_seq,
                    occurred_at=Q2_START + timedelta(hours=1),
                    tool_name="schedule_meeting",
                    reservations=(
                        ReservationSpec(
                            reservation_id=uuid.uuid4(),
                            resource_id="actor:helena",
                            start_at=Q2_START + timedelta(hours=2),
                            end_at=Q2_START + timedelta(hours=3),
                            activity_kind="meeting",
                            owner_event_id="mtg:q2_kickoff",
                        ),
                    ),
                    events=(EventSpec(event_type="meeting_booked"),),
                ),
            )
            assert q2_mtg_rcpt.commit_seq is not None

            # Post-departure historical Q2 slice (tick0_seq < latest_seq) STILL blocks Priya!
            priya_post_dep_hist = observe(
                conn,
                company_id=q2_id,
                principal_id="actor:priya",
                snapshot_seq=q2.tick0_commit_seq,
                as_of=Q2_START,
            )
            assert priya_post_dep_hist.records == ()

            # 4. P2-2: Continuing from historical mid-quarter from_snapshot_seq resolves mid_time!
            q2_mid = continue_company(
                conn,
                parent_company_id=q1_id,
                from_snapshot_seq=mid_seq,
                continuation_spec=ContinuationSpec(
                    new_org_name="Atlas Mid-Q1 Branch",
                    start_time=q1_mid_time + timedelta(days=2),  # < Q1_END, >= q1_mid_time!
                    horizon_end=Q2_END,
                ),
            )
            created_companies.append(q2_mid.child_company_id)
            assert q2_mid.from_snapshot_seq == mid_seq

            # Earlier than mid_seq's sim_clock STILL raises ClockRegressionError!
            bad_mid_id = uuid.uuid4()
            with pytest.raises(ClockRegressionError):
                continue_company(
                    conn,
                    parent_company_id=q1_id,
                    from_snapshot_seq=mid_seq,
                    child_company_id=bad_mid_id,
                    continuation_spec=ContinuationSpec(
                        start_time=q1_mid_time - timedelta(days=1),
                        horizon_end=Q2_END,
                    ),
                )
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM companies WHERE company_id = %s", (bad_mid_id,))
                assert cur.fetchone() == (0,)
    finally:
        for cid in created_companies:
            company_purger(cid)
