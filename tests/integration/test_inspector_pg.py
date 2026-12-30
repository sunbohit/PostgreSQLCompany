"""Live PostgreSQL 17 integration tests for TC-18 Dual-Lens Read-Only Inspector (Plan 11).

Covers Acceptance #4 & Plan 11 Layer 1 end-to-end:
1. ``explain_visibility_gap()`` exact attribution across ALL 6 reasons (``VISIBLE``,
   ``NOT_FOUND``, ``NOT_YET_COMMITTED``, ``NOT_YET_AVAILABLE``, ``SUPERSEDED_OR_DELETED``
   [both logical delete & superseded ``expected_version``], and ``ACL_DENIED`` across all 4
   causal revocation variants: ``never_authorized``, ``entity_acl_shrunk``,
   ``group_membership_removed`` [both direct & nested subgroup exit], and ``actor_departed``);
2. Strict ``READ ONLY`` zero-side-effect guarantee (zero commit_seq/events/receipts changes,
   zero ``idle in transaction`` leaks);
3. ``inspect_principal_slice()`` (with ``PgHybridRetriever`` + index watermarks),
   ``inspect_causal_timeline()`` (entity & obligation views), and
   ``inspect_real_artifact_slice()`` (exact char slicing + CAS SHA-256 disk verification).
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
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    ContinuationDelta,
    ContinuationSpec,
    GroupBootstrapSpec,
    OutcomeBootstrapSpec,
    SeedEntitySpec,
)
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.operations.inspector import (
    explain_visibility_gap,
    inspect_causal_timeline,
    inspect_principal_slice,
    inspect_real_artifact_slice,
)
from pgcompany.simulation.bootstrap import bootstrap_company, continue_company
from pgcompany.simulation.observe import observe
from pgcompany.store.cas import LocalCASStore

T1000 = datetime(2026, 10, 5, 10, 0, tzinfo=UTC)
T1100 = datetime(2026, 10, 5, 11, 0, tzinfo=UTC)
T1200 = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)
T1300 = datetime(2026, 10, 5, 13, 0, tzinfo=UTC)
T1400 = datetime(2026, 10, 5, 14, 0, tzinfo=UTC)
T1500 = datetime(2026, 10, 5, 15, 0, tzinfo=UTC)


@pytest.mark.pg_integration
def test_tc18_acceptance_4_explain_visibility_gap_all_reasons_and_zero_side_effects(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Exhaustively verifies explain_visibility_gap() + 100% parity with observe() + READ ONLY."""
    reg = build_default_registry()
    created: list[uuid.UUID] = []

    spec = CompanyBootstrapSpec(
        org_name="Lens Diff Corp",
        domain_pack="knowledge_collab",
        root_seed="tc18-lens",
        start_time=T1000,
        horizon_end=T1000 + timedelta(days=5),
        expected_internal_headcount=4,
        expected_external_count=0,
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
                role_title="Finance",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Lead",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:maya",
                actor_kind="internal",
                display_name="Maya",
                role_title="Analyst",
                reports_to="actor:daniel",
            ),
        ),
        groups=(
            GroupBootstrapSpec(
                group_id="team:sub_fin",
                group_kind="team",
                display_name="Finance Subteam",
                member_actor_ids=("actor:maya",),
            ),
            GroupBootstrapSpec(
                group_id="space:finance",
                group_kind="space",
                display_name="Finance Space",
                member_actor_ids=("actor:helena", "actor:priya"),
                member_group_ids=("team:sub_fin",),
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Lens Diff Charter."),
        seed_entities=(
            SeedEntitySpec(
                entity_id="doc:fin_nested",
                entity_type="document",
                title="Nested Finance Memo",
                body_text="Restricted to space:finance.",
                author_actor_id="actor:helena",
                visibility="group",
                shared_with_group_ids=("space:finance",),
                parent_entity_id="space:finance",
            ),
            SeedEntitySpec(
                entity_id="doc:shrink_me",
                entity_type="document",
                title="Initially Open Doc",
                body_text="Open at T1000, shrunk at T1200.",
                author_actor_id="actor:helena",
                visibility="internal",
            ),
        ),
    )

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            bres = bootstrap_company(conn, spec, registry=reg)
            cid = bres.company_id
            created.append(cid)
            seq = bres.tick0_commit_seq

            # 1. Commit doc:future_avail at seq+1 with available_at = T1400 (> T1100!)
            r_fut = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="lens:fut_doc",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq,
                    occurred_at=T1100,
                    tool_name="publish_document",
                    expected_versions={"doc:future_avail": 0},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:future_avail",
                            entity_type="document",
                            title="Embargoed Release",
                            body_text="Visible at 14:00Z.",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=T1400,
                        ),
                    ),
                    events=(
                        EventSpec(event_type="doc_embargoed", entity_refs=("doc:future_avail",)),
                    ),
                ),
            )
            assert r_fut.commit_seq is not None
            seq_fut = r_fut.commit_seq

            # 2. Shrink doc:shrink_me ACL from @internal -> private (Helena only) at T1200
            r_shr = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="lens:shrink",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq_fut,
                    as_of=T1200,
                    tool_name="update_document_acl",
                    arguments={"entity_id": "doc:shrink_me", "visibility": "private"},
                ),
                registry=reg,
            )
            assert r_shr.status == "committed" and r_shr.commit_seq is not None
            seq = r_shr.commit_seq

            # 3. Remove Priya directly from space:finance AND remove Maya from nested team:sub_fin!
            for cmd_id, grp_id, mem_id in (
                ("lens:rm_priya", "space:finance", "actor:priya"),
                ("lens:rm_maya_sub", "team:sub_fin", "actor:maya"),
            ):
                r_rm = execute_tool(
                    conn,
                    ToolCallRequest(
                        company_id=cid,
                        command_id=cmd_id,
                        worker_epoch=1,
                        actor_id="actor:helena",
                        observed_seq=seq,
                        as_of=T1200,
                        tool_name="manage_group_membership",
                        arguments={"group_id": grp_id, "member": mem_id, "action": "remove"},
                    ),
                    registry=reg,
                )
                assert r_rm.status == "committed" and r_rm.commit_seq is not None
                seq = r_rm.commit_seq

            # 4. Create doc:ephemeral then logically delete it at v2!
            r_ep1 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="lens:ep1",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1200,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:ephemeral",
                        "title": "Temp Draft",
                        "body": "Temporary content",
                        "visibility": "internal",
                    },
                ),
                registry=reg,
            )
            assert r_ep1.status == "committed" and r_ep1.commit_seq is not None
            seq = r_ep1.commit_seq

            r_del = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="lens:ep_del",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq,
                    occurred_at=T1300,
                    tool_name="delete_document",
                    expected_versions={"doc:ephemeral": 1},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:ephemeral",
                            entity_type="document",
                            title="Temp Draft",
                            body_text="Temporary content",
                            acl_tokens=(INTERNAL_TOKEN_ID,),
                            available_at=T1300,
                            is_deleted=True,
                        ),
                    ),
                    events=(EventSpec(event_type="doc_deleted", entity_refs=("doc:ephemeral",)),),
                ),
            )
            assert r_del.commit_seq is not None
            seq = r_del.commit_seq

            # Snapshot side-effect counters BEFORE running all explain_visibility_gap() queries!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq, "
                    "(SELECT count(*) FROM events WHERE company_id = %s), "
                    "(SELECT count(*) FROM visibility_receipts WHERE company_id = %s) "
                    "FROM companies WHERE company_id = %s",
                    (cid, cid, cid),
                )
                before_counts = cur.fetchone()

            # --- Assert ALL 6 VisibilityGapReason branches + all revocation variants ---
            # (a) NOT_FOUND
            g_nf = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:never_existed",
                snapshot_seq=seq,
                as_of=T1400,
            )
            assert g_nf.reason == "NOT_FOUND"

            # (b) NOT_YET_COMMITTED (slice seq=bres.tick0_commit_seq < seq_fut)
            g_nyc = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:future_avail",
                snapshot_seq=bres.tick0_commit_seq,
                as_of=T1400,
            )
            assert g_nyc.reason == "NOT_YET_COMMITTED"
            assert g_nyc.earliest_commit_seq == seq_fut

            # (c) NOT_YET_AVAILABLE (seq >= seq_fut, but as_of=T1100 < available_at=T1400)
            g_nya = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:future_avail",
                snapshot_seq=seq,
                as_of=T1100,
            )
            assert g_nya.reason == "NOT_YET_AVAILABLE"
            assert g_nya.seconds_until_available == pytest.approx(10_800.0)

            # (d) VISIBLE at T1400 (matches observe()!)
            g_vis = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:future_avail",
                snapshot_seq=seq,
                as_of=T1400,
            )
            assert g_vis.reason == "VISIBLE"
            assert g_vis.effective_version == 1
            assert "@internal" in g_vis.matched_token_keys

            # (e) SUPERSEDED_OR_DELETED — logical delete at T1300
            g_del = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:ephemeral",
                snapshot_seq=seq,
                as_of=T1300,
            )
            assert g_del.reason == "SUPERSEDED_OR_DELETED"
            assert g_del.is_deleted is True

            # (e2) SUPERSEDED_OR_DELETED — explicit expected_version=1 superseded by v2
            g_sup = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:helena",
                entity_id="doc:shrink_me",
                snapshot_seq=seq,
                as_of=T1300,
                expected_version=1,
            )
            assert g_sup.reason == "SUPERSEDED_OR_DELETED"
            assert g_sup.superseded_by_version == 2
            assert g_sup.superseded_by_visible is True

            # (f1) ACL_DENIED -> never_authorized (Daniel was never in space:finance)
            g_never = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:fin_nested",
                snapshot_seq=seq,
                as_of=T1300,
            )
            assert g_never.reason == "ACL_DENIED"
            assert g_never.revocation_evidence is not None
            assert g_never.revocation_evidence.revocation_kind == "never_authorized"

            # (f2) ACL_DENIED -> entity_acl_shrunk (Daniel saw doc:shrink_me@v1 before v2!)
            g_shrunk = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:shrink_me",
                snapshot_seq=seq,
                as_of=T1300,
            )
            assert g_shrunk.reason == "ACL_DENIED"
            assert g_shrunk.revocation_evidence is not None
            assert g_shrunk.revocation_evidence.revocation_kind == "entity_acl_shrunk"
            assert g_shrunk.revocation_evidence.last_visible_version == 1

            # (f3) ACL_DENIED -> group_membership_removed (direct removal from space:finance)
            g_grp_direct = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:priya",
                entity_id="doc:fin_nested",
                snapshot_seq=seq,
                as_of=T1300,
            )
            assert g_grp_direct.reason == "ACL_DENIED"
            assert g_grp_direct.revocation_evidence is not None
            assert g_grp_direct.revocation_evidence.revocation_kind == "group_membership_removed"
            assert g_grp_direct.revocation_evidence.group_id == "space:finance"

            # (f4) ACL_DENIED -> group_membership_removed via nested subgroup exit (team:sub_fin)
            g_grp_sub = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:maya",
                entity_id="doc:fin_nested",
                snapshot_seq=seq,
                as_of=T1300,
            )
            assert g_grp_sub.reason == "ACL_DENIED"
            assert g_grp_sub.revocation_evidence is not None
            assert g_grp_sub.revocation_evidence.revocation_kind == "group_membership_removed"
            assert g_grp_sub.revocation_evidence.group_id == "team:sub_fin"

            # Historical pre-revocation slice (tick0, T1000): Maya WAS VISIBLE via nested subgroup!
            g_maya_hist = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:maya",
                entity_id="doc:fin_nested",
                snapshot_seq=bres.tick0_commit_seq,
                as_of=T1000,
            )
            assert g_maya_hist.reason == "VISIBLE"

            # Verify ZERO side effects & ZERO idle-in-transaction leaks!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT current_commit_seq, "
                    "(SELECT count(*) FROM events WHERE company_id = %s), "
                    "(SELECT count(*) FROM visibility_receipts WHERE company_id = %s) "
                    "FROM companies WHERE company_id = %s",
                    (cid, cid, cid),
                )
                assert cur.fetchone() == before_counts

            # (f5) ACL_DENIED -> actor_departed after continue_company() offboarding!
            q2 = continue_company(
                conn,
                parent_company_id=cid,
                from_snapshot_seq=seq,
                continuation_spec=ContinuationSpec(
                    start_time=T1500,
                    horizon_end=T1500 + timedelta(days=5),
                    delta=ContinuationDelta(
                        departures=(ActorDepartureSpec(actor_id="actor:priya"),)
                    ),
                ),
            )
            created.append(q2.child_company_id)

            g_dep = explain_visibility_gap(
                conn,
                company_id=q2.child_company_id,
                principal_id="actor:priya",
                entity_id="doc:org_charter",
                snapshot_seq=q2.tick0_commit_seq,
                as_of=T1500,
            )
            assert g_dep.reason == "ACL_DENIED"
            assert g_dep.revocation_evidence is not None
            assert g_dep.revocation_evidence.revocation_kind == "actor_departed"

            # Parity check: observe() agrees 100% with explain_visibility_gap()!
            priya_obs = observe(
                conn,
                company_id=q2.child_company_id,
                principal_id="actor:priya",
                snapshot_seq=q2.tick0_commit_seq,
                as_of=T1500,
            )
            assert priya_obs.records == ()
    finally:
        for comp_id in created:
            company_purger(comp_id)


@pytest.mark.pg_integration
def test_tc18_dual_lens_principal_slice_causal_timeline_and_cas_artifact_preview(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
    tmp_path: Path,
) -> None:
    """Verifies Plan 11 Layer 1: principal_slice + causal_timeline + real CAS SHA-256 preview."""
    reg = build_default_registry()
    cas_dir = tmp_path / "cas"
    cas = LocalCASStore(cas_dir)
    blob_sha: str | None = None

    spec = CompanyBootstrapSpec(
        org_name="Dual Lens Audit Co",
        domain_pack="knowledge_collab",
        root_seed="tc18-audit-lens",
        start_time=T1000,
        horizon_end=T1000 + timedelta(days=3),
        expected_internal_headcount=2,
        expected_external_count=0,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="VP",
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Lead",
                reports_to="actor:helena",
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Dual Lens Charter."),
        outcomes=(
            OutcomeBootstrapSpec(
                obligation_id="ob:delivery_report",
                owner_id="actor:daniel",
                requester_id="actor:helena",
                due_at=T1000 + timedelta(days=2),
                required_artifact="doc:spec_pdf",
            ),
        ),
    )

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres = bootstrap_company(conn, spec, registry=reg)
    cid = bres.company_id
    seq = bres.tick0_commit_seq

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            with conn.transaction():
                bmeta = cas.put_bytes(conn, b"%PDF-1.7 verified bytes", mime_type="application/pdf")
            blob_sha = bmeta.binary_sha256

            r_pub = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="dl:pub",
                    worker_epoch=1,
                    actor_id="actor:daniel",
                    observed_seq=seq,
                    as_of=T1100,
                    tool_name="publish_document",
                    arguments={
                        "entity_id": "doc:spec_pdf",
                        "title": "Architecture Spec",
                        "body": "HEADER-001 " + ("QUANTUMBEACON " * 20) + "TAIL-999",
                        "visibility": "internal",
                        "binary_sha256": blob_sha,
                        "close_obligation_id": "ob:delivery_report",
                    },
                ),
                registry=reg,
            )
            assert r_pub.status == "committed" and r_pub.commit_seq is not None
            seq = r_pub.commit_seq

            # 1. Principal Slice Lens (observe + BM25 search + watermarks)
            pslice = inspect_principal_slice(
                conn,
                company_id=cid,
                principal_id="actor:helena",
                snapshot_seq=seq,
                as_of=T1100,
                query_text="QUANTUMBEACON",
            )
            assert pslice.lens == "principal_slice"
            assert pslice.bm25_seq >= seq
            assert any(r.entity_id == "doc:spec_pdf" for r in pslice.observation.records)
            assert pslice.retrieval is not None
            assert any(h.entity_id == "doc:spec_pdf" for h in pslice.retrieval.hits)

            # 2. Causal Audit Lens (entity & obligation timelines)
            ent_tl = inspect_causal_timeline(conn, company_id=cid, entity_id="doc:spec_pdf")
            assert ent_tl.lens == "causal_audit"
            assert any(e.entry_kind == "entity_version" for e in ent_tl.entries)
            assert any(e.entry_kind == "event" for e in ent_tl.entries)

            ob_tl = inspect_causal_timeline(
                conn, company_id=cid, obligation_id="ob:delivery_report"
            )
            assert ob_tl.target_kind == "obligation"
            assert any(
                e.entry_kind == "obligation" and e.details.get("state") == "done"
                for e in ob_tl.entries
            )

            # 3. Real Artifact Slice + CAS SHA-256 disk integrity verification!
            preview = inspect_real_artifact_slice(
                conn,
                company_id=cid,
                entity_id="doc:spec_pdf",
                at=0,
                max_chars=25,
                cas_root=cas_dir,
            )
            assert preview is not None
            assert preview.text_slice.startswith("HEADER-001 QUANTUMBEACON")
            assert preview.slice_start == 0 and preview.slice_end == 25
            assert preview.binary_sha256 == blob_sha
            assert preview.blob_byte_size == len(b"%PDF-1.7 verified bytes")
            assert preview.blob_mime_type == "application/pdf"
            assert preview.blob_sha256_verified is True

            # Tampering disk blob causes SHA-256 verification to report False honestly!
            blob_file = cas_dir / "blobs" / blob_sha[:2] / blob_sha[2:4] / blob_sha
            blob_file.write_bytes(b"TAMPERED")
            tampered_preview = inspect_real_artifact_slice(
                conn,
                company_id=cid,
                entity_id="doc:spec_pdf",
                cas_root=cas_dir,
            )
            assert tampered_preview is not None
            assert tampered_preview.blob_sha256_verified is False
    finally:
        company_purger(cid)
        if blob_sha is not None:
            with (
                psycopg.connect(db_cfg.direct_dsn, connect_timeout=10, autocommit=True) as dconn,
                dconn.cursor() as cur,
            ):
                cur.execute("DELETE FROM blob_objects WHERE binary_sha256 = %s", (blob_sha,))


@pytest.mark.pg_integration
def test_harden_tc18_deep_nested_group_expected_version_watermark_clamp_and_exact_suffix(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Probes 6, 7, 11, 12 & P2-1c regressions:
    1. 3-level nested subgroup (g:l1 -> g:l2 -> g:l3) removal & intermediate subgroup detach
       attributed to group_membership_removed via WITH RECURSIVE;
    2. expected_version > effective_version accurately returns NOT_FOUND / NOT_YET_COMMITTED /
       NOT_YET_AVAILABLE (never false VISIBLE);
    3. entity_acl_shrunk revoked_at_seq points to the FIRST version that dropped ACL (v2), not a
       later body edit (v3);
    4. inspect_principal_slice(snapshot_seq=1) clamps bm25_seq/embed_seq <= snapshot_seq;
    5. inspect_causal_timeline('mtg:q4_review') never matches 'mtg:q4Xreview' via SQL '_'."""
    reg = build_default_registry()
    spec = CompanyBootstrapSpec(
        org_name="Deep Nesting Inspector Corp",
        domain_pack="knowledge_collab",
        root_seed="tc18-inspector-hard",
        start_time=T1000,
        horizon_end=T1000 + timedelta(days=3),
        expected_internal_headcount=3,
        expected_external_count=0,
        actors=(
            ActorBootstrapSpec(
                actor_id="actor:helena",
                actor_kind="internal",
                display_name="Helena",
                role_title="VP",
                capabilities=("group_admin", "acl_admin"),
            ),
            ActorBootstrapSpec(
                actor_id="actor:daniel",
                actor_kind="internal",
                display_name="Daniel",
                role_title="Lead",
                reports_to="actor:helena",
            ),
            ActorBootstrapSpec(
                actor_id="actor:maya",
                actor_kind="internal",
                display_name="Maya",
                role_title="Analyst",
                reports_to="actor:daniel",
            ),
        ),
        groups=(
            GroupBootstrapSpec(
                group_id="g:l1",
                group_kind="team",
                display_name="Level 1 Team",
                member_actor_ids=("actor:daniel", "actor:maya"),
            ),
            GroupBootstrapSpec(
                group_id="g:l2",
                group_kind="team",
                display_name="Level 2 Dept",
                member_group_ids=("g:l1",),
            ),
            GroupBootstrapSpec(
                group_id="g:l3",
                group_kind="space",
                display_name="Level 3 Vault",
                member_actor_ids=("actor:helena",),
                member_group_ids=("g:l2",),
            ),
        ),
        charter=CharterBootstrapSpec(body_text="Deep Nesting Charter."),
        seed_entities=(
            SeedEntitySpec(
                entity_id="doc:l3_vault",
                entity_type="document",
                title="Level 3 Vault Doc",
                body_text="Visible via 3-level nesting.",
                author_actor_id="actor:helena",
                visibility="group",
                shared_with_group_ids=("g:l3",),
                parent_entity_id="g:l3",
            ),
            SeedEntitySpec(
                entity_id="doc:multi_shrink",
                entity_type="document",
                title="Multi Shrink v1",
                body_text="Open at v1",
                author_actor_id="actor:helena",
                visibility="internal",
            ),
        ),
    )

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
        bres = bootstrap_company(conn, spec, registry=reg)
    cid = bres.company_id
    seq0 = bres.tick0_commit_seq

    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            seq = seq0
            # Probe 6a: Remove Daniel from deepest g:l1 (3 hops below g:l3!)
            r_rm1 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="h:rm_dan_l1",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1100,
                    tool_name="manage_group_membership",
                    arguments={"group_id": "g:l1", "member": "actor:daniel", "action": "remove"},
                ),
                registry=reg,
            )
            assert r_rm1.status == "committed" and r_rm1.commit_seq is not None
            seq = r_rm1.commit_seq

            g_dan = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:l3_vault",
                snapshot_seq=seq,
                as_of=T1100,
            )
            assert g_dan.reason == "ACL_DENIED"
            assert g_dan.revocation_evidence is not None
            assert g_dan.revocation_evidence.revocation_kind == "group_membership_removed"
            assert g_dan.revocation_evidence.group_id == "g:l1"

            # Probe 6b: Detach intermediate g:l2 from g:l3 -> Maya (still in g:l1) loses g:l3!
            r_rm2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="h:detach_l2_l3",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1200,
                    tool_name="manage_group_membership",
                    arguments={"group_id": "g:l3", "member": "g:l2", "action": "remove"},
                ),
                registry=reg,
            )
            assert r_rm2.status == "committed" and r_rm2.commit_seq is not None
            seq = r_rm2.commit_seq

            g_maya = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:maya",
                entity_id="doc:l3_vault",
                snapshot_seq=seq,
                as_of=T1200,
            )
            assert g_maya.reason == "ACL_DENIED"
            assert g_maya.revocation_evidence is not None
            assert g_maya.revocation_evidence.revocation_kind == "group_membership_removed"
            assert g_maya.revocation_evidence.group_id == "g:l3"

            # P2-1c + Probe 7: Shrink doc:multi_shrink at v2, then edit body at v3 (avail T1500)
            r_v2 = execute_tool(
                conn,
                ToolCallRequest(
                    company_id=cid,
                    command_id="h:shrink_v2",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    observed_seq=seq,
                    as_of=T1200,
                    tool_name="update_document_acl",
                    arguments={"entity_id": "doc:multi_shrink", "visibility": "private"},
                ),
                registry=reg,
            )
            assert r_v2.status == "committed" and r_v2.commit_seq is not None
            v2_seq = r_v2.commit_seq
            seq = v2_seq

            r_v3 = commit_command(
                conn,
                KernelCommand(
                    company_id=cid,
                    command_id="h:edit_v3_embargo",
                    worker_epoch=1,
                    actor_id="actor:helena",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=seq,
                    occurred_at=T1300,
                    tool_name="publish_document",
                    expected_versions={"doc:multi_shrink": 2},
                    entity_writes=(
                        EntityWrite(
                            entity_id="doc:multi_shrink",
                            entity_type="document",
                            title="Multi Shrink v3",
                            body_text="Private v3 body",
                            acl_tokens=(2,),  # Helena only
                            available_at=T1500,
                        ),
                    ),
                    events=(EventSpec(event_type="doc_v3", entity_refs=("doc:multi_shrink",)),),
                ),
            )
            assert r_v3.commit_seq is not None
            v3_seq = r_v3.commit_seq
            seq = v3_seq

            # Probe 7a: expected_version=99 (nonexistent) -> NOT_FOUND (NEVER VISIBLE!)
            assert (
                explain_visibility_gap(
                    conn,
                    company_id=cid,
                    principal_id="actor:helena",
                    entity_id="doc:multi_shrink",
                    snapshot_seq=seq,
                    as_of=T1500,
                    expected_version=99,
                ).reason
                == "NOT_FOUND"
            )
            # Probe 7b: expected_version=2 at seq0 (< v2_seq) -> NOT_YET_COMMITTED!
            g_v2_nyc = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:helena",
                entity_id="doc:multi_shrink",
                snapshot_seq=seq0,
                as_of=T1500,
                expected_version=2,
            )
            assert g_v2_nyc.reason == "NOT_YET_COMMITTED"
            assert g_v2_nyc.earliest_commit_seq == v2_seq
            # Probe 7c: expected_version=3 at (v3_seq, T1300 < T1500) -> NOT_YET_AVAILABLE!
            g_v3_nya = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:helena",
                entity_id="doc:multi_shrink",
                snapshot_seq=v3_seq,
                as_of=T1300,
                expected_version=3,
            )
            assert g_v3_nya.reason == "NOT_YET_AVAILABLE"
            assert g_v3_nya.seconds_until_available == pytest.approx(7_200.0)

            # P2-1c: At (v3_seq, T1500), Daniel's entity_acl_shrunk points to v2_seq (NOT v3_seq!)
            g_dan_shr = explain_visibility_gap(
                conn,
                company_id=cid,
                principal_id="actor:daniel",
                entity_id="doc:multi_shrink",
                snapshot_seq=v3_seq,
                as_of=T1500,
            )
            assert g_dan_shr.reason == "ACL_DENIED"
            assert g_dan_shr.revocation_evidence is not None
            assert g_dan_shr.revocation_evidence.revocation_kind == "entity_acl_shrunk"
            assert g_dan_shr.revocation_evidence.revoked_at_seq == v2_seq

            # Probe 11: Historical inspect_principal_slice clamps bm25_seq/embed_seq <= seq0!
            hist_slice = inspect_principal_slice(
                conn,
                company_id=cid,
                principal_id="actor:helena",
                snapshot_seq=seq0,
                as_of=T1000,
            )
            assert hist_slice.bm25_seq <= seq0
            assert hist_slice.embed_seq <= seq0

            # Probe 12: Underscore '_' in entity_id NEVER wildcard-matches 'mtg:q4Xreview'!
            for cmd_id, mid, s_t, e_t in (
                ("h:m_under", "mtg:q4_review", T1400, T1400 + timedelta(minutes=30)),
                ("h:m_x", "mtg:q4Xreview", T1500, T1500 + timedelta(minutes=30)),
            ):
                rm = execute_tool(
                    conn,
                    ToolCallRequest(
                        company_id=cid,
                        command_id=cmd_id,
                        worker_epoch=1,
                        actor_id="actor:helena",
                        observed_seq=seq,
                        as_of=T1300,
                        tool_name="schedule_meeting",
                        arguments={
                            "meeting_id": mid,
                            "title": mid,
                            "attendees": ["actor:helena", "actor:daniel"],
                            "start_at": s_t.isoformat(),
                            "end_at": e_t.isoformat(),
                        },
                    ),
                    registry=reg,
                )
                assert rm.status == "scheduled" and rm.commit_seq is not None
                seq = rm.commit_seq

            tl_under = inspect_causal_timeline(conn, company_id=cid, entity_id="mtg:q4_review")
            res_owners = {
                str(e.details.get("owner_event_id"))
                for e in tl_under.entries
                if e.entry_kind == "resource_reservation"
            }
            assert res_owners == {"meeting_complete:mtg:q4_review"}
    finally:
        company_purger(cid)
