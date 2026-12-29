"""PG 17 integration tests proving dual DomainPacks on ONE untouched kernel (TC-17)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from psycopg.types.json import Jsonb

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.tools import (
    ERR_RESERVATION_CONFLICT,
    ERR_UNAUTHORIZED_ACTION,
    ToolCallRequest,
)
from pgcompany.contracts.trajectory import ActionProposal
from pgcompany.contracts.verification import TaskAnchor, TaskContract
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import (
    record_group_membership,
    register_actor_acl,
    register_group_acl,
)
from pgcompany.kernel.tool_compile import execute_tool
from pgcompany.simulation.observe import observe

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]

T0800 = datetime(2026, 10, 1, 8, 0, tzinfo=UTC)
T0900 = datetime(2026, 10, 1, 9, 0, tzinfo=UTC)
T1000 = datetime(2026, 10, 1, 10, 0, tzinfo=UTC)
T1200 = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
T1600 = datetime(2026, 10, 1, 16, 0, tzinfo=UTC)
T2000 = datetime(2026, 10, 1, 20, 0, tzinfo=UTC)
T2400 = datetime(2026, 10, 2, 0, 0, tzinfo=UTC)


def _seed_software_eng_company(conn: psycopg.Connection[Any]) -> uuid.UUID:
    wid = uuid.uuid4()
    actors: list[tuple[str, str, str, str, dict[str, Any]]] = [
        ("actor:alice", "internal", "Alice Chen", "Staff Engineer", {}),
        ("actor:bob", "internal", "Bob Alvarez", "Senior Engineer", {}),
        (
            "actor:carol",
            "internal",
            "Carol Lind",
            "Release & SecOps Lead",
            {"capabilities": ["release_manager", "oncall_scheduler", "secops_admin"]},
        ),
        (
            "actor:ext_researcher",
            "external",
            "Nadia K.",
            "External Security Researcher",
            {},
        ),
    ]
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO companies (
                company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                current_epoch, sim_clock, horizon_end, schema_version,
                policy_version, config_json
            ) VALUES (
                %s, 'Orbit Systems Eng', 'software_eng', '0.1.0', 'running',
                1, %s, %s, 'v1', 'v1', '{}'::jsonb
            )
            """,
            (wid, T0800, T0800 + timedelta(days=7)),
        )
        for aid, kind, name, role, prof in actors:
            cur.execute(
                """
                INSERT INTO actors (
                    company_id, actor_id, actor_kind, display_name, role_title, profile_json
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (wid, aid, kind, name, role, Jsonb(prof)),
            )
            register_actor_acl(
                cur,
                company_id=wid,
                actor_id=aid,
                actor_kind=kind,  # type: ignore[arg-type]
                policy_seq=0,
            )

        register_group_acl(
            cur,
            company_id=wid,
            group_id="space:secops",
            group_kind="space",
            display_name="SecOps Embargo",
        )
        cur.execute(
            """
            UPDATE org_groups
               SET rules_json = %s
             WHERE company_id = %s AND group_id = 'space:secops'
            """,
            (Jsonb({"allow_external_reports": True}), wid),
        )
        record_group_membership(
            cur,
            company_id=wid,
            group_id="space:secops",
            member_id="actor:carol",
            member_kind="actor",
            commit_seq=0,
            available_at=T0800,
            is_active=True,
        )
    return wid


@pytest.mark.pg_integration
def test_dual_domain_packs_run_on_same_kernel_observe_and_env_session(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Acceptance #1: knowledge_collab + software_eng both run via identical EnvSession & kernel."""
    reg = build_default_registry()
    eng_wid: uuid.UUID | None = None

    @contextmanager
    def _open() -> Any:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as c:
            yield c

    try:
        with _open() as conn:
            kc_wid, _ = meridian_company_factory(conn)
            eng_wid = _seed_software_eng_company(conn)

        async def _run() -> None:
            # 1. Run knowledge_collab episode via LocalEnvSession
            kc_anchor = TaskAnchor(kc_wid, "actor:maya", 0, T0800, split_tag="train")
            async with LocalEnvSession(_open, registry=reg) as sess:
                await sess.reset(kc_anchor)
                pub = await sess.step(
                    ActionProposal.tool_call(
                        "publish_document",
                        {"entity_id": "doc:kc_1", "title": "Brief", "body": "Ready"},
                    )
                )
                assert pub.receipt is not None and pub.receipt.status == "committed"
                await sess.step(ActionProposal.final_response("Published doc:kc_1"))
                kc_ver = await sess.verify(
                    TaskContract(
                        "KC-1",
                        "constrained_write",
                        kc_anchor,
                        "Publish brief",
                        allowed_write_entity_ids=("doc:kc_1",),
                        expected_outcome_spec={"expected_entity_versions": {"doc:kc_1": 1}},
                    )
                )
                assert kc_ver.overall_passed is True

            # 2. Run software_eng episode on the EXACT same LocalEnvSession (zero kernel branches!)
            assert eng_wid is not None
            eng_anchor = TaskAnchor(eng_wid, "actor:alice", 0, T0800, split_tag="train")
            async with LocalEnvSession(_open, registry=reg) as sess:
                await sess.reset(eng_anchor)
                i_out = await sess.step(
                    ActionProposal.tool_call(
                        "create_issue",
                        {
                            "issue_id": "issue:101",
                            "title": "Fix lock contention",
                            "body": "Serialize updates",
                            "severity": "high",
                            "assignee": "actor:alice",
                            "obligation_id": "ob:issue-101",
                        },
                    )
                )
                assert i_out.receipt is not None and i_out.receipt.commit_seq == 1

                pr_out = await sess.step(
                    ActionProposal.tool_call(
                        "open_pull_request",
                        {
                            "pr_id": "pr:101",
                            "title": "Fix lock contention",
                            "body": "Sort locks",
                            "source_branch": "fix/lock",
                            "head_sha": "deadbeef1",
                            "linked_issue_ids": ["issue:101"],
                        },
                    )
                )
                assert pr_out.receipt is not None and pr_out.receipt.commit_seq == 2

                # HARD INVARIANT: PR author Alice self-approval (even spoofing sender) -> REJECTED
                self_rev = await sess.step(
                    ActionProposal.tool_call(
                        "submit_code_review",
                        {
                            "pr_id": "pr:101",
                            "decision": "approved",
                            "body": "LGTM",
                            "sender": "actor:bob",
                        },
                    )
                )
                assert self_rev.is_business_rejection is True
                assert self_rev.receipt is not None
                assert self_rev.receipt.error_code == ERR_UNAUTHORIZED_ACTION

                # Unapproved PR merge -> REJECTED
                unapp_merge = await sess.step(
                    ActionProposal.tool_call("merge_pull_request", {"pr_id": "pr:101"})
                )
                assert unapp_merge.is_business_rejection is True
                assert unapp_merge.receipt is not None
                assert unapp_merge.receipt.error_code == ERR_UNAUTHORIZED_ACTION

        asyncio.run(_run())

        # Peer Bob reviews & approves, then Alice atomically merges PR + closes issue & ob!
        assert eng_wid is not None
        with _open() as conn:
            bob_rev = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "eng-bob-rev",
                    1,
                    "actor:bob",
                    2,
                    T0900,
                    "submit_code_review",
                    {"pr_id": "pr:101", "decision": "approved", "body": "Looks solid!"},
                ),
                registry=reg,
            )
            assert bob_rev.status == "committed" and bob_rev.commit_seq == 3
            assert bob_rev.result["pr_status"] == "approved"

            # Unmerged PR still blocked from release
            bad_rel = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "eng-rel-unmerged",
                    1,
                    "actor:carol",
                    3,
                    T0900,
                    "create_release",
                    {"release_id": "rel:v1", "release_tag": "v1.0.0", "pr_ids": ["pr:101"]},
                ),
                registry=reg,
            )
            assert bad_rel.status == "rejected" and bad_rel.error_code == ERR_UNAUTHORIZED_ACTION

            # Multi-entity atomic merge closes BOTH pr:101 AND issue:101 AND ob:issue-101!
            merged = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "eng-merge-101",
                    1,
                    "actor:alice",
                    3,
                    T0900,
                    "merge_pull_request",
                    {"pr_id": "pr:101", "close_obligation_id": "ob:issue-101"},
                ),
                registry=reg,
            )
            assert merged.status == "committed" and merged.commit_seq == 4
            assert merged.result["closed_issue_ids"] == ["issue:101"]
            assert merged.result["written_versions"] == {"pr:101": 3, "issue:101": 2}

            # Release deploy window [10:00, 12:00) succeeds; overlapping [11:00, 13:00) blocked!
            ok_rel = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "eng-rel-ok",
                    1,
                    "actor:carol",
                    4,
                    T0900,
                    "create_release",
                    {
                        "release_id": "rel:v1",
                        "release_tag": "v1.0.0",
                        "environment": "production",
                        "pr_ids": ["pr:101"],
                        "deploy_start_at": T1000.isoformat(),
                        "deploy_end_at": T1200.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert ok_rel.status == "committed" and ok_rel.commit_seq == 5

            overlap_rel = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "eng-rel-overlap",
                    1,
                    "actor:carol",
                    5,
                    T0900,
                    "create_release",
                    {
                        "release_id": "rel:v1.1",
                        "release_tag": "v1.0.1",
                        "environment": "production",
                        "pr_ids": ["pr:101"],
                        "deploy_start_at": (T1000 + timedelta(hours=1)).isoformat(),
                        "deploy_end_at": (T1200 + timedelta(hours=1)).isoformat(),
                    },
                ),
                registry=reg,
            )
            assert overlap_rel.status == "rejected"
            assert overlap_rel.error_code == ERR_RESERVATION_CONFLICT
    finally:
        if eng_wid is not None:
            company_purger(eng_wid)


@pytest.mark.pg_integration
def test_software_eng_oncall_gist_exclusion_cancel_and_secops_embargo_disclosure(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verify PG GiST on-call conflict/cancel release + external SecOps embargo/disclosure ACL."""
    reg = build_default_registry()
    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as setup_conn:
        eng_wid = _seed_software_eng_company(setup_conn)
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
            # 1. On-call [08:00, 16:00) for Alice -> scheduled
            s1 = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "oc-1",
                    1,
                    "actor:carol",
                    0,
                    T0800,
                    "schedule_oncall_shift",
                    {
                        "shift_id": "oncall:day1",
                        "rotation_id": "prod-primary",
                        "assignee": "actor:alice",
                        "start_at": T0900.isoformat(),
                        "end_at": T1600.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert s1.status == "scheduled" and s1.commit_seq == 1

            # Overlapping [12:00, 20:00) on same rotation (even Bob!) -> PG GiST rejects
            s_ov = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "oc-overlap",
                    1,
                    "actor:carol",
                    1,
                    T0800,
                    "schedule_oncall_shift",
                    {
                        "rotation_id": "prod-primary",
                        "assignee": "actor:bob",
                        "start_at": T1200.isoformat(),
                        "end_at": T2000.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert s_ov.status == "rejected" and s_ov.error_code == ERR_RESERVATION_CONFLICT

            # Adjacent half-open [16:00, 24:00) for Bob -> ALLOWED
            s_adj = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "oc-adj",
                    1,
                    "actor:carol",
                    1,
                    T0800,
                    "schedule_oncall_shift",
                    {
                        "shift_id": "oncall:night1",
                        "rotation_id": "prod-primary",
                        "assignee": "actor:bob",
                        "start_at": T1600.isoformat(),
                        "end_at": T2400.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert s_adj.status == "scheduled" and s_adj.commit_seq == 2

            # Cancel future shift oncall:day1 -> frees [09:00, 16:00) for Bob!
            c1 = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "oc-cancel",
                    1,
                    "actor:carol",
                    2,
                    T0800,
                    "cancel_oncall_shift",
                    {"shift_id": "oncall:day1", "reason": "Swap to Bob"},
                ),
                registry=reg,
            )
            assert c1.status == "committed" and c1.commit_seq == 3

            rebook = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "oc-rebook",
                    1,
                    "actor:carol",
                    3,
                    T0800,
                    "schedule_oncall_shift",
                    {
                        "shift_id": "oncall:day1-bob",
                        "rotation_id": "prod-primary",
                        "assignee": "actor:bob",
                        "start_at": T0900.isoformat(),
                        "end_at": T1600.isoformat(),
                    },
                ),
                registry=reg,
            )
            assert rebook.status == "scheduled" and rebook.commit_seq == 4

            # 2. External security researcher files embargoed CVE into space:secops
            cve = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "sec-file",
                    1,
                    "actor:ext_researcher",
                    4,
                    T0900,
                    "create_issue",
                    {
                        "issue_id": "issue:cve-2026-99",
                        "title": "Token Forgery CVE",
                        "body": "Secret exploit details.",
                        "severity": "critical",
                        "is_security": True,
                        "space_id": "space:secops",
                        "visibility": "container",
                    },
                ),
                registry=reg,
            )
            assert cve.status == "committed" and cve.commit_seq == 5

            # Regular engineer Alice CANNOT see embargoed CVE; SecOps Carol & reporter CAN
            assert "issue:cve-2026-99" not in {
                r.entity_id
                for r in observe(
                    conn,
                    company_id=eng_wid,
                    principal_id="actor:alice",
                    snapshot_seq=5,
                    as_of=T0900,
                ).records
            }
            assert "issue:cve-2026-99" in {
                r.entity_id
                for r in observe(
                    conn,
                    company_id=eng_wid,
                    principal_id="actor:carol",
                    snapshot_seq=5,
                    as_of=T0900,
                ).records
            }
            assert {
                r.entity_id
                for r in observe(
                    conn,
                    company_id=eng_wid,
                    principal_id="actor:ext_researcher",
                    snapshot_seq=5,
                    as_of=T0900,
                ).records
            } == {"issue:cve-2026-99"}

            # Carol discloses CVE -> Alice can now read it; re-restrict revokes without v1 fallback!
            disc = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "sec-disclose",
                    1,
                    "actor:carol",
                    5,
                    T1000,
                    "disclose_issue",
                    {"issue_id": "issue:cve-2026-99", "visibility": "internal"},
                ),
                registry=reg,
            )
            assert disc.status == "committed" and disc.commit_seq == 6
            assert "issue:cve-2026-99" in {
                r.entity_id
                for r in observe(
                    conn,
                    company_id=eng_wid,
                    principal_id="actor:alice",
                    snapshot_seq=6,
                    as_of=T1000,
                ).records
            }

            # Alice forms a subjective memory of the disclosed CVE, then Carol re-restricts it!
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO actor_memories (
                        memory_id, company_id, actor_id, memory_kind, content_text,
                        confidence, observed_seq, observed_at, source_entity_refs
                    ) VALUES (
                        %s, %s, 'actor:alice', 'episodic', 'Saw Token Forgery CVE details',
                        0.9, 6, %s, ARRAY['issue:cve-2026-99']::text[]
                    )
                    """,
                    (uuid.uuid4(), eng_wid, T1000),
                )

            re_restrict = execute_tool(
                conn,
                ToolCallRequest(
                    eng_wid,
                    "sec-re-restrict",
                    1,
                    "actor:carol",
                    6,
                    T1200,
                    "disclose_issue",
                    {
                        "issue_id": "issue:cve-2026-99",
                        "visibility": "container",
                        "space_id": "space:secops",
                    },
                ),
                registry=reg,
                memory_revocation_mode="strict_revoke",
            )
            assert re_restrict.status == "committed" and re_restrict.commit_seq == 7

            # Alice must NOT see v2 fallback AND her subjective memory must be invalidated!
            alice_after = observe(
                conn, company_id=eng_wid, principal_id="actor:alice", snapshot_seq=7, as_of=T1200
            )
            assert "issue:cve-2026-99" not in {r.entity_id for r in alice_after.records}
            assert alice_after.memories == ()

            # Carol (SecOps member) still sees v3!
            carol_after = observe(
                conn, company_id=eng_wid, principal_id="actor:carol", snapshot_seq=7, as_of=T1200
            )
            cve_rows = [r for r in carol_after.records if r.entity_id == "issue:cve-2026-99"]
            assert [(r.entity_id, r.version) for r in cve_rows] == [("issue:cve-2026-99", 3)]
    finally:
        company_purger(eng_wid)
