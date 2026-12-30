"""Shared live PG 17 fixture helper for focused TC-16 collaboration carrier test suites."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import psycopg

from pgcompany.contracts.bootstrap import (
    ActorBootstrapSpec,
    CharterBootstrapSpec,
    CompanyBootstrapSpec,
    GroupBootstrapSpec,
    SeedEntitySpec,
)
from pgcompany.kernel.domain_pack import DomainPackRegistry
from pgcompany.simulation.bootstrap import bootstrap_company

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


def bootstrap_carrier_company(
    conn: psycopg.Connection[object],
    reg: DomainPackRegistry,
) -> tuple[uuid.UUID, int]:
    """Bootstrap a 4-internal + 1-external company with private/public channels & finance space."""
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
