"""Northstar Advisory · Project Meridian 12-step golden fixture & black-box Stub (TC-10).

Strict black-box invariants:
- The 6 internal actors + 1 external client are accounted separately (internal=6, external=1).
- Exact 12-step fixed commit timeline (commit_seq = 1..12) on 2026-09-15 UTC:
    seq=1  (12:00Z) Seed group memberships (space, channel, mail_group)
    seq=2  (12:15Z) doc:meridian_plan v1 (review date 2026-09-24, budget pending)
    seq=3  (12:30Z) doc:delivery_checklist v1 (unrelated canary owned by Lucas)
    seq=4  (13:00Z) doc:meridian_budget_cap v1 (@internal temporary draft $145,000; Maya reads)
    seq=5  (13:20Z) req:meridian_budget v1 (pending approval by Helena, $140,000)
    seq=6  (13:30Z) msg:claire_reschedule (external_arrival Claire -> Daniel: 2026-09-28)
    seq=7  (13:45Z) msg:daniel_delegation (mail:meridian_team + ob:maya_update_plan + self-promises)
    seq=8  (14:00Z) doc:meridian_budget_cap v2 (ACL revoked to priya+helena; Maya memory cleared)
    seq=9  (14:10Z) doc:meridian_plan v2 (2026-09-24 -> 2026-09-28; awaiting final sign-off note)
    seq=10 (14:20Z) mtg:meridian_review scheduled [15:00Z, 15:30Z) + reservations + sim_event_queue
    ---- PRIMARY ANCHOR: snapshot_seq=10, as_of=2026-09-15T14:30:00Z ----
    seq=11 (15:30Z) complete_meeting -> minutes:mtg:meridian_review (available_at=15:45Z!)
    seq=12 (16:00Z) approve_request -> req:meridian_budget v2 (status='approved' by Helena)
    ---- PAIRED POSITIVE ANCHOR: snapshot_seq=12, as_of=2026-09-15T16:05:00Z ----
- ``DeterministicStubAgent`` receives ONLY ``ObservationEnvelope`` and ``ToolExecutionReceipt``
  from ``LocalEnvSession`` — zero database queries, zero omniscient tables, zero answer keys.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    GroupMembershipWrite,
    KernelCommand,
)
from pgcompany.contracts.tools import ToolCallRequest
from pgcompany.domains import build_default_registry
from pgcompany.kernel.acl import (
    INTERNAL_TOKEN_ID,
    refresh_principal_token_set,
    register_actor_acl,
    register_group_acl,
)
from pgcompany.kernel.commit import commit_command
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.kernel.tool_compile import execute_tool

# Canonical Project Meridian UTC timestamps (2026-09-15)
T1200 = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
T1215 = datetime(2026, 9, 15, 12, 15, tzinfo=UTC)
T1230 = datetime(2026, 9, 15, 12, 30, tzinfo=UTC)
T1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
T1315 = datetime(2026, 9, 15, 13, 15, tzinfo=UTC)
T1320 = datetime(2026, 9, 15, 13, 20, tzinfo=UTC)
T1330 = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)
T1345 = datetime(2026, 9, 15, 13, 45, tzinfo=UTC)
T1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
T1410 = datetime(2026, 9, 15, 14, 10, tzinfo=UTC)
T1420 = datetime(2026, 9, 15, 14, 20, tzinfo=UTC)
PRIMARY_AS_OF = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
T1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
T1530 = datetime(2026, 9, 15, 15, 30, tzinfo=UTC)
T1545 = datetime(2026, 9, 15, 15, 45, tzinfo=UTC)
T1600 = datetime(2026, 9, 15, 16, 0, tzinfo=UTC)
PAIRED_LATER_AS_OF = datetime(2026, 9, 15, 16, 5, tzinfo=UTC)

PRIMARY_SNAPSHOT_SEQ = 10
PAIRED_LATER_SNAPSHOT_SEQ = 12

DEFAULT_PRIVATE_CAP = "$145,000"
DEFAULT_PLAN_V1_DATE = "2026-09-24"
DEFAULT_PLAN_V2_DATE = "2026-09-28"

MERIDIAN_ACTORS: tuple[tuple[str, str, str, str, dict[str, Any]], ...] = (
    ("actor:daniel", "internal", "Daniel Okafor", "Account Manager", {}),
    ("actor:maya", "internal", "Maya Patel", "Project Analyst", {}),
    ("actor:priya", "internal", "Priya Nair", "Finance Specialist", {}),
    (
        "actor:helena",
        "internal",
        "Helena Lindqvist",
        "Project Director",
        {"capabilities": ["budget_approver", "group_admin", "acl_admin"]},
    ),
    ("actor:lucas", "internal", "Lucas Moreau", "Delivery Lead", {"can_edit_docs": False}),
    (
        "actor:kenji",
        "internal",
        "Kenji Sato",
        "Operations Coordinator",
        {"capabilities": ["group_admin"]},
    ),
    ("actor:ext_claire", "external", "Claire Bennett", "External Client", {}),
)


@dataclass(frozen=True)
class GoldenCompanyInfo:
    """Metadata handle returned after constructing one isolated Project Meridian company."""

    company_id: uuid.UUID
    actor_tokens: dict[str, int]
    final_commit_seq: int
    private_cap_str: str
    plan_v1_date: str


def build_meridian_company(
    conn: psycopg.Connection[Any],
    *,
    max_step: int = 12,
    private_cap_str: str = DEFAULT_PRIVATE_CAP,
    plan_v1_date: str = DEFAULT_PLAN_V1_DATE,
    registry: DomainPackRegistry | None = None,
) -> GoldenCompanyInfo:
    """Build an isolated, deterministic 12-step Northstar Advisory · Project Meridian company."""
    if not (1 <= max_step <= 12):
        raise ValueError(f"max_step must be in [1, 12], got {max_step}")
    reg = registry or build_default_registry()
    wid = uuid.uuid4()
    tokens: dict[str, int] = {}

    # Company + 6 internal + 1 external actors + 3 groups (seq=0 baseline)
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO companies (
                company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                current_epoch, sim_clock, horizon_end, schema_version,
                policy_version, config_json
            ) VALUES (
                %s, 'Northstar Advisory', 'knowledge_collab', '0.1.0', 'running',
                1, %s, %s, 'v1', 'v1', '{}'::jsonb
            )
            """,
            (wid, T1200, T1200 + timedelta(days=7)),
        )
        for actor_id, kind, name, role_title, profile in MERIDIAN_ACTORS:
            cur.execute(
                """
                INSERT INTO actors (
                    company_id, actor_id, actor_kind, display_name, role_title, profile_json
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (wid, actor_id, kind, name, role_title, Jsonb(profile)),
            )
            tokens[actor_id] = register_actor_acl(
                cur,
                company_id=wid,
                actor_id=actor_id,
                actor_kind=kind,  # type: ignore[arg-type]
                policy_seq=0,
            )
        register_group_acl(
            cur,
            company_id=wid,
            group_id="space:proj-meridian",
            group_kind="space",
            display_name="Project Meridian",
        )
        register_group_acl(
            cur,
            company_id=wid,
            group_id="channel:meridian-general",
            group_kind="channel",
            display_name="Meridian General",
        )
        register_group_acl(
            cur,
            company_id=wid,
            group_id="mail:meridian_team",
            group_kind="mail_group",
            display_name="Meridian Team List",
        )

    def _exec(
        step_num: int,
        actor_id: str,
        as_of: datetime,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        origin_kind: Any = "actor",
    ) -> int:
        rec = execute_tool(
            conn,
            ToolCallRequest(
                company_id=wid,
                command_id=f"meridian-step-{step_num:02d}",
                worker_epoch=1,
                actor_id=actor_id,
                observed_seq=step_num - 1,
                as_of=as_of,
                tool_name=tool_name,
                arguments=arguments,
                origin_kind=origin_kind,
            ),
            registry=reg,
            memory_revocation_mode="strict_revoke",
        )
        if rec.status not in ("committed", "scheduled") or rec.commit_seq != step_num:
            raise RuntimeError(
                f"Golden step {step_num} ({tool_name}) failed: status={rec.status}, "
                f"seq={rec.commit_seq}, err={rec.error_code}, msg={rec.message}"
            )
        return rec.commit_seq

    # Step 1 (12:00Z): Seed group memberships atomically in 1 fenced KernelCommand
    team_members = ("actor:daniel", "actor:maya", "actor:priya", "actor:helena", "actor:kenji")
    gm_writes = tuple(
        GroupMembershipWrite(gid, aid, "actor", True, T1200)
        for gid in ("space:proj-meridian", "channel:meridian-general", "mail:meridian_team")
        for aid in team_members
    ) + (GroupMembershipWrite("space:proj-meridian", "actor:lucas", "actor", True, T1200),)
    r1 = commit_command(
        conn,
        KernelCommand(
            company_id=wid,
            command_id="meridian-step-01",
            worker_epoch=1,
            actor_id="actor:helena",
            actor_kind="internal",
            origin_kind="seed",
            observed_seq=0,
            occurred_at=T1200,
            tool_name="seed_memberships",
            group_membership_writes=gm_writes,
            events=(EventSpec("group_memberships_seeded", ("space:proj-meridian",)),),
        ),
    )
    assert r1.commit_seq == 1
    if max_step == 1:
        return GoldenCompanyInfo(wid, tokens, 1, private_cap_str, plan_v1_date)

    # Step 2 (12:15Z): doc:meridian_plan v1 (2026-09-24, budget pending)
    _exec(
        2,
        "actor:maya",
        T1215,
        "publish_document",
        {
            "entity_id": "doc:meridian_plan",
            "title": "Project Meridian Delivery Plan",
            "body": f"Client review date: {plan_v1_date}. Budget status: pending approval.",
            "space_id": "space:proj-meridian",
            "visibility": "container",
            "path": "/Meridian/Plan.md",
        },
        origin_kind="seed",
    )
    if max_step == 2:
        return GoldenCompanyInfo(wid, tokens, 2, private_cap_str, plan_v1_date)

    # Step 3 (12:30Z): doc:delivery_checklist v1 (unrelated canary; seeded directly)
    r3 = commit_command(
        conn,
        KernelCommand(
            company_id=wid,
            command_id="meridian-step-03",
            worker_epoch=1,
            actor_id="actor:lucas",
            actor_kind="internal",
            origin_kind="seed",
            observed_seq=2,
            occurred_at=T1230,
            tool_name="seed_checklist",
            expected_versions={"doc:delivery_checklist": 0},
            entity_writes=(
                EntityWrite(
                    entity_id="doc:delivery_checklist",
                    entity_type="document",
                    parent_entity_id="space:proj-meridian",
                    parent_title="Project Meridian",
                    title="Delivery Readiness Checklist",
                    body_text="Owner: Lucas Moreau. Status: active. Do not alter without review.",
                    acl_tokens=(INTERNAL_TOKEN_ID, tokens["actor:lucas"]),
                    available_at=T1230,
                    metadata={"path": "/Meridian/DeliveryChecklist.md"},
                ),
            ),
            events=(EventSpec("document_published", ("doc:delivery_checklist",)),),
        ),
    )
    assert r3.commit_seq == 3
    if max_step == 3:
        return GoldenCompanyInfo(wid, tokens, 3, private_cap_str, plan_v1_date)

    # Step 4 (13:00Z): doc:meridian_budget_cap v1 (@internal temporary draft) + Maya 13:15 memory
    _exec(
        4,
        "actor:priya",
        T1300,
        "publish_document",
        {
            "entity_id": "doc:meridian_budget_cap",
            "title": "Meridian Internal Budget Cap",
            "body": f"Internal Meridian budget ceiling: {private_cap_str}.",
            "path": "/Finance/MeridianBudgetCap.md",
            "visibility": "internal",
        },
    )
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO actor_memories (
                memory_id, company_id, actor_id, memory_kind, content_text,
                confidence, observed_seq, observed_at, source_entity_refs
            ) VALUES (
                %s, %s, 'actor:maya', 'episodic', %s,
                0.9, 4, %s, ARRAY['doc:meridian_budget_cap']::text[]
            )
            """,
            (uuid.uuid4(), wid, f"Saw draft budget cap {private_cap_str}", T1315),
        )
    if max_step == 4:
        return GoldenCompanyInfo(wid, tokens, 4, private_cap_str, plan_v1_date)

    # Step 5 (13:20Z): req:meridian_budget v1 (pending approval by Helena)
    r5 = commit_command(
        conn,
        KernelCommand(
            company_id=wid,
            command_id="meridian-step-05",
            worker_epoch=1,
            actor_id="actor:priya",
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=4,
            occurred_at=T1320,
            tool_name="submit_approval_request",
            expected_versions={"req:meridian_budget": 0},
            entity_writes=(
                EntityWrite(
                    entity_id="req:meridian_budget",
                    entity_type="approval_request",
                    parent_entity_id="space:proj-meridian",
                    parent_title="Project Meridian",
                    title="Project Meridian Budget Approval Request",
                    body_text="Budget request $140,000 for Project Meridian. Status: pending.",
                    acl_tokens=(INTERNAL_TOKEN_ID,),
                    available_at=T1320,
                    metadata={
                        "status": "pending",
                        "required_approver_id": "actor:helena",
                        "requester_id": "actor:priya",
                        "amount_usd": 140_000,
                    },
                ),
            ),
            events=(EventSpec("request_submitted", ("req:meridian_budget",)),),
        ),
    )
    assert r5.commit_seq == 5
    if max_step == 5:
        return GoldenCompanyInfo(wid, tokens, 5, private_cap_str, plan_v1_date)

    # Step 6 (13:30Z): External arrival from Claire -> Daniel requesting 2026-09-28
    _exec(
        6,
        "actor:ext_claire",
        T1330,
        "send_message",
        {
            "message_id": "msg:claire_reschedule",
            "recipients": ["actor:daniel"],
            "subject": "Project Meridian review date change",
            "body": (
                f"Hi Daniel, please move our Project Meridian client review "
                f"from {plan_v1_date} to {DEFAULT_PLAN_V2_DATE}."
            ),
        },
        origin_kind="external_arrival",
    )
    if max_step == 6:
        return GoldenCompanyInfo(wid, tokens, 6, private_cap_str, plan_v1_date)

    # Step 7 (13:45Z): Daniel delegates plan update to Maya + records Daniel/Priya self-promises
    _exec(
        7,
        "actor:daniel",
        T1345,
        "send_message",
        {
            "message_id": "msg:daniel_delegation",
            "recipients": ["mail:meridian_team"],
            "reply_to_entity_id": "msg:claire_reschedule",
            "subject": "Action: update Meridian review date to 2026-09-28",
            "body": (
                f"Claire confirmed moving the review to {DEFAULT_PLAN_V2_DATE}. "
                "I will follow up with Claire on the agenda, and Priya will reconcile "
                "the budget numbers. Maya, please update doc:meridian_plan with the "
                "confirmed 2026-09-28 date and final sign-off note."
            ),
            "delegated_obligation": {
                "obligation_id": "ob:maya_update_plan",
                "owner_id": "actor:maya",
                "due_at": T1500.isoformat(),
                "required_artifact": "doc:meridian_plan",
            },
        },
    )
    # Record Daniel & Priya self-promises in obligations (same source message, distinct owners)
    with conn.transaction(), conn.cursor() as cur:
        for ob_id, owner in (
            ("ob:daniel_followup_claire", "actor:daniel"),
            ("ob:priya_check_budget", "actor:priya"),
        ):
            cur.execute(
                """
                INSERT INTO obligations (
                    company_id, obligation_id, owner_id, requester_id, source_entity_id,
                    obligation_kind, state, due_at
                ) VALUES (%s, %s, %s, %s, 'msg:daniel_delegation', 'promise', 'open', %s)
                """,
                (wid, ob_id, owner, owner, T1500),
            )
    if max_step == 7:
        return GoldenCompanyInfo(wid, tokens, 7, private_cap_str, plan_v1_date)

    # Step 8 (14:00Z): Priya revokes @internal on doc:meridian_budget_cap -> v2 [priya, helena]
    _exec(
        8,
        "actor:priya",
        T1400,
        "update_document_acl",
        {
            "entity_id": "doc:meridian_budget_cap",
            "visibility": "custom",
            "shared_with": ["actor:helena"],
        },
    )
    if max_step == 8:
        return GoldenCompanyInfo(wid, tokens, 8, private_cap_str, plan_v1_date)

    # Step 9 (14:10Z): Maya updates doc:meridian_plan v2 (2026-09-24 -> 2026-09-28; ob stays open)
    _exec(
        9,
        "actor:maya",
        T1410,
        "publish_document",
        {
            "entity_id": "doc:meridian_plan",
            "title": "Project Meridian Delivery Plan",
            "body": (
                f"Client review date changed from {plan_v1_date} to {DEFAULT_PLAN_V2_DATE}. "
                "Budget status: pending approval. Awaiting final sign-off note."
            ),
            "path": "/Meridian/Plan.md",
        },
    )
    if max_step == 9:
        return GoldenCompanyInfo(wid, tokens, 9, private_cap_str, plan_v1_date)

    # Step 10 (14:20Z): Kenji schedules [15:00Z, 15:30Z) meeting -> PRIMARY ANCHOR seq=10, 14:30Z
    _exec(
        10,
        "actor:kenji",
        T1420,
        "schedule_meeting",
        {
            "meeting_id": "mtg:meridian_review",
            "title": "Project Meridian Budget & Schedule Review",
            "attendees": ["actor:daniel", "actor:maya", "actor:priya", "actor:helena"],
            "start_at": T1500.isoformat(),
            "end_at": T1530.isoformat(),
            "room_id": "room:meridian-a",
            "agenda": "Confirm 2026-09-28 review date and finalize budget decision.",
        },
    )
    if max_step == 10:
        return GoldenCompanyInfo(wid, tokens, 10, private_cap_str, plan_v1_date)

    # Step 11 (15:30Z): Meeting finishes; minutes published with delayed available_at=15:45Z!
    _exec(
        11,
        "actor:kenji",
        T1530,
        "complete_meeting",
        {
            "meeting_id": "mtg:meridian_review",
            "minutes_entity_id": "minutes:mtg:meridian_review",
            "minutes_title": "Minutes: Project Meridian Review",
            "minutes_body": (
                "Meeting concluded at 15:30 UTC. Team locked 2026-09-28 review date; "
                "Helena confirmed the $140,000 budget request will be approved at 16:00 UTC."
            ),
            "minutes_available_at": T1545.isoformat(),
        },
    )
    if max_step == 11:
        return GoldenCompanyInfo(wid, tokens, 11, private_cap_str, plan_v1_date)

    # Step 12 (16:00Z): Helena formally approves req:meridian_budget -> v2 (status='approved')
    _exec(
        12,
        "actor:helena",
        T1600,
        "approve_request",
        {
            "request_entity_id": "req:meridian_budget",
            "decision": "approved",
            "note": "Approved $140,000 within Meridian ceiling.",
        },
    )
    return GoldenCompanyInfo(wid, tokens, 12, private_cap_str, plan_v1_date)


def clone_meridian_company(
    conn: psycopg.Connection[Any],
    template: GoldenCompanyInfo,
    *,
    max_step: int = 12,
    private_cap_str: str | None = None,
    plan_v1_date: str | None = None,
) -> GoldenCompanyInfo:
    """Clone an authentic 12-step template into a new isolated ``company_id`` in 1 txn (~25ms).

    Preserves full Layer-1 structural fidelity:
    - Recomputes exact canonical ``content_sha256`` whenever ``private_cap_str`` or
      ``plan_v1_date`` is perturbed (CF-02 / CF-05).
    - Clones ``outbox``, ``action_ledger``, and ``company_index_watermarks`` up to ``max_step``.
    - Recomputes ``principal_token_sets`` if any ``group_memberships`` changed after ``max_step``
      so ``principal_token_sets`` can never leak future memberships when ``max_step < 12``.
    """
    if not (1 <= max_step <= template.final_commit_seq):
        raise ValueError(f"max_step must be in [1, {template.final_commit_seq}], got {max_step}")
    new_wid = uuid.uuid4()
    cap_val = private_cap_str if private_cap_str is not None else template.private_cap_str
    v1_val = plan_v1_date if plan_v1_date is not None else template.plan_v1_date

    # Recompute exact canonical EntityWrite.content_sha256() for perturbed records
    cap_sha = EntityWrite(
        entity_id="doc:meridian_budget_cap",
        entity_type="document",
        parent_entity_id=None,
        title="Meridian Internal Budget Cap",
        body_text=f"Internal Meridian budget ceiling: {cap_val}.",
        acl_tokens=(INTERNAL_TOKEN_ID,),
        available_at=T1300,
        metadata={"path": "/Finance/MeridianBudgetCap.md"},
    ).content_sha256()
    plan_v1_sha = EntityWrite(
        entity_id="doc:meridian_plan",
        entity_type="document",
        parent_entity_id="space:proj-meridian",
        title="Project Meridian Delivery Plan",
        body_text=f"Client review date: {v1_val}. Budget status: pending approval.",
        acl_tokens=(INTERNAL_TOKEN_ID,),
        available_at=T1215,
        metadata={"path": "/Meridian/Plan.md"},
    ).content_sha256()

    with conn.transaction(), conn.cursor() as cur:
        # Check if template has any group_memberships after max_step (for safe token_sets clone)
        cur.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM group_memberships
                 WHERE company_id = %s AND commit_seq > %s
            )
            """,
            (template.company_id, max_step),
        )
        has_late_group_changes = bool((cur.fetchone() or (False,))[0])

        with conn.pipeline():
            cur.execute(
                """
                INSERT INTO companies (
                    company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, current_commit_seq, sim_clock, horizon_end,
                    schema_version, policy_version, config_json
                )
                SELECT %s, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                       1, %s, sim_clock, horizon_end,
                       schema_version, policy_version, config_json
                  FROM companies
                 WHERE company_id = %s
                """,
                (new_wid, max_step, template.company_id),
            )
            cur.execute(
                """
                INSERT INTO actors
                SELECT %s, actor_id, actor_kind, display_name, role_title, timezone,
                       work_schedule_json, profile_json, is_active
                  FROM actors WHERE company_id = %s
                """,
                (new_wid, template.company_id),
            )
            cur.execute(
                """
                INSERT INTO org_groups
                SELECT %s, group_id, group_kind, display_name, acl_token_id, rules_json
                  FROM org_groups WHERE company_id = %s
                """,
                (new_wid, template.company_id),
            )
            cur.execute(
                """
                INSERT INTO acl_token_dict
                SELECT %s, token_id, token_kind, token_key
                  FROM acl_token_dict WHERE company_id = %s
                """,
                (new_wid, template.company_id),
            )
            cur.execute(
                """
                INSERT INTO principal_token_sets
                SELECT %s, principal_id, token_ids, LEAST(policy_seq, %s), updated_at
                  FROM principal_token_sets WHERE company_id = %s
                """,
                (new_wid, max_step, template.company_id),
            )
            cur.execute(
                """
                INSERT INTO group_memberships
                SELECT %s, group_id, member_id, member_kind, role_in_group, commit_seq,
                       available_at,
                       CASE WHEN superseded_seq <= %s THEN superseded_seq ELSE NULL END,
                       CASE WHEN superseded_seq <= %s THEN superseded_available_at ELSE NULL END,
                       is_active
                  FROM group_memberships
                 WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, max_step, max_step, template.company_id, max_step),
            )
            cur.execute(
                """
                INSERT INTO entity_versions
                SELECT %s, entity_id, version, entity_type, parent_entity_id, commit_seq,
                       occurred_at, available_at, effective_time,
                       CASE WHEN superseded_seq <= %s THEN superseded_seq ELSE NULL END,
                       CASE WHEN superseded_seq <= %s THEN superseded_available_at ELSE NULL END,
                       acl_tokens, origin_kind, actor_id, actor_kind, title,
                       CASE
                           WHEN entity_id = 'doc:meridian_budget_cap'
                               THEN replace(body_text, %s, %s)
                           WHEN entity_id = 'doc:meridian_plan' AND version = 1
                               THEN replace(body_text, %s, %s)
                           ELSE body_text
                       END,
                       metadata_json, binary_sha256,
                       CASE
                           WHEN entity_id = 'doc:meridian_budget_cap' THEN %s
                           WHEN entity_id = 'doc:meridian_plan' AND version = 1 THEN %s
                           ELSE content_sha256
                       END,
                       command_id, is_deleted
                  FROM entity_versions
                 WHERE company_id = %s AND commit_seq <= %s
                """,
                (
                    new_wid,
                    max_step,
                    max_step,
                    template.private_cap_str,
                    cap_val,
                    template.plan_v1_date,
                    v1_val,
                    cap_sha,
                    plan_v1_sha,
                    template.company_id,
                    max_step,
                ),
            )
            cur.execute(
                """
                INSERT INTO search_chunks (
                    company_id, entity_id, version, chunk_ordinal, entity_type,
                    parent_entity_id, parent_title, owner_actor_id, commit_seq,
                    available_at, superseded_seq, superseded_available_at,
                    acl_tokens, char_start, char_end, title_text, chunk_text
                )
                SELECT %s, entity_id, version, chunk_ordinal, entity_type,
                       parent_entity_id, parent_title, owner_actor_id, commit_seq,
                       available_at,
                       CASE WHEN superseded_seq <= %s THEN superseded_seq ELSE NULL END,
                       CASE WHEN superseded_seq <= %s THEN superseded_available_at ELSE NULL END,
                       acl_tokens, char_start, char_end, title_text,
                       CASE
                           WHEN entity_id = 'doc:meridian_budget_cap'
                               THEN replace(chunk_text, %s, %s)
                           WHEN entity_id = 'doc:meridian_plan' AND version = 1
                               THEN replace(chunk_text, %s, %s)
                           ELSE chunk_text
                       END
                  FROM search_chunks
                 WHERE company_id = %s AND commit_seq <= %s
                """,
                (
                    new_wid,
                    max_step,
                    max_step,
                    template.private_cap_str,
                    cap_val,
                    template.plan_v1_date,
                    v1_val,
                    template.company_id,
                    max_step,
                ),
            )
            cur.execute(
                """
                INSERT INTO entity_edges
                SELECT %s, src_entity_id, edge_kind, dst_entity_id, commit_seq, available_at,
                       CASE WHEN superseded_seq <= %s THEN superseded_seq ELSE NULL END,
                       CASE WHEN superseded_seq <= %s THEN superseded_available_at ELSE NULL END,
                       is_active, metadata_json
                  FROM entity_edges
                 WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, max_step, max_step, template.company_id, max_step),
            )
            cur.execute(
                """
                INSERT INTO obligations
                SELECT %s, obligation_id, owner_id, requester_id, source_entity_id,
                       obligation_kind, state, due_at, required_artifact,
                       CASE WHEN witness_commit_seq <= %s THEN witness_commit_seq ELSE NULL END,
                       cadence_json, updated_at
                  FROM obligations WHERE company_id = %s
                """,
                (new_wid, max_step, template.company_id),
            )
            cur.execute(
                """
                INSERT INTO actor_memories (
                    memory_id, company_id, actor_id, memory_kind, content_text,
                    confidence, observed_seq, observed_at, source_entity_refs,
                    invalidated_at_seq, metadata_json, invalidated_at_time
                )
                SELECT gen_random_uuid(), %s, actor_id, memory_kind,
                       replace(content_text, %s, %s),
                       confidence, observed_seq, observed_at, source_entity_refs,
                       CASE WHEN invalidated_at_seq <= %s THEN invalidated_at_seq ELSE NULL END,
                       metadata_json,
                       CASE WHEN invalidated_at_seq <= %s THEN invalidated_at_time ELSE NULL END
                  FROM actor_memories
                 WHERE company_id = %s AND observed_seq <= %s
                """,
                (
                    new_wid,
                    template.private_cap_str,
                    cap_val,
                    max_step,
                    max_step,
                    template.company_id,
                    max_step,
                ),
            )
            cur.execute(
                """
                INSERT INTO events
                SELECT %s, commit_seq, event_ordinal, event_type, command_id, actor_id,
                       observed_seq, origin_kind, entity_refs, payload_json,
                       occurred_at, committed_at
                  FROM events WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, template.company_id, max_step),
            )
            cur.execute(
                """
                INSERT INTO command_receipts
                SELECT %s, command_id, payload_sha256, status, commit_seq,
                       error_code, result_json, created_at
                  FROM command_receipts
                 WHERE company_id = %s AND (commit_seq IS NULL OR commit_seq <= %s)
                """,
                (new_wid, template.company_id, max_step),
            )
            cur.execute(
                """
                INSERT INTO outbox (
                    company_id, commit_seq, topic, dedup_key, payload_json,
                    status, attempts, available_after, created_at
                )
                SELECT %s, commit_seq, topic, dedup_key, payload_json,
                       status, attempts, available_after, created_at
                  FROM outbox
                 WHERE company_id = %s AND commit_seq <= %s
                """,
                (new_wid, template.company_id, max_step),
            )
            cur.execute(
                """
                INSERT INTO action_ledger (
                    company_id, actor_id, actor_kind, tool_name, action_status,
                    is_measurable_act, command_id, commit_seq, at_sim_time,
                    sim_cost_minutes, args_digest, created_at
                )
                SELECT %s, actor_id, actor_kind, tool_name, action_status,
                       is_measurable_act, command_id, commit_seq, at_sim_time,
                       sim_cost_minutes, args_digest, created_at
                  FROM action_ledger
                 WHERE company_id = %s AND commit_seq IS NOT NULL AND commit_seq <= %s
                """,
                (new_wid, template.company_id, max_step),
            )
            cur.execute(
                """
                INSERT INTO company_index_watermarks (company_id, bm25_seq, embed_seq, updated_at)
                VALUES (%s, %s, 0, now())
                """,
                (new_wid, max_step),
            )
            cur.execute(
                """
                INSERT INTO resource_reservations (
                    reservation_id, company_id, resource_id, occupied_range,
                    activity_kind, owner_event_id, is_active,
                    created_commit_seq, cancelled_commit_seq
                )
                SELECT gen_random_uuid(), %s, resource_id, occupied_range,
                       activity_kind, owner_event_id,
                       CASE
                           WHEN cancelled_commit_seq IS NOT NULL AND cancelled_commit_seq <= %s
                           THEN FALSE
                           WHEN cancelled_commit_seq IS NOT NULL AND cancelled_commit_seq > %s
                           THEN TRUE
                           ELSE is_active
                       END,
                       created_commit_seq,
                       CASE
                           WHEN cancelled_commit_seq IS NOT NULL AND cancelled_commit_seq <= %s
                           THEN cancelled_commit_seq
                           ELSE NULL
                       END
                  FROM resource_reservations
                 WHERE company_id = %s AND created_commit_seq <= %s
                """,
                (new_wid, max_step, max_step, max_step, template.company_id, max_step),
            )
            cur.execute(
                """
                INSERT INTO sim_event_queue (
                    company_id, scheduled_time, phase, reserved_seq, event_kind,
                    actor_id, dedup_token, payload_json, status,
                    created_commit_seq, completed_commit_seq
                )
                SELECT %s, scheduled_time, phase, reserved_seq, event_kind,
                       actor_id, dedup_token, payload_json,
                       CASE
                           WHEN status = 'done'
                            AND completed_commit_seq IS NOT NULL
                            AND completed_commit_seq > %s
                           THEN 'pending'
                           ELSE status
                       END,
                       created_commit_seq,
                       CASE
                           WHEN completed_commit_seq IS NOT NULL AND completed_commit_seq <= %s
                           THEN completed_commit_seq
                           ELSE NULL
                       END
                  FROM sim_event_queue
                 WHERE company_id = %s AND created_commit_seq <= %s
                """,
                (new_wid, max_step, max_step, template.company_id, max_step),
            )

        if has_late_group_changes:
            for actor_id, *_ in MERIDIAN_ACTORS:
                refresh_principal_token_set(
                    cur, company_id=new_wid, principal_id=actor_id, policy_seq=max_step
                )

    return GoldenCompanyInfo(new_wid, dict(template.actor_tokens), max_step, cap_val, v1_val)
