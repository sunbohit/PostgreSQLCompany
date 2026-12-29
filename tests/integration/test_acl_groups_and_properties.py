"""Focused PostgreSQL 17 tests for ACL groups, OQ-01 revocation, and 4 algebraic properties."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.kernel import EdgeWrite, EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.observation import NEUTRAL_UNAVAILABLE_MESSAGE, AccessDeniedError
from pgcompany.kernel.acl import (
    INTERNAL_TOKEN_ID,
    freeze_mail_group_recipient_tokens,
    record_group_membership,
    record_visibility_receipt,
    register_group_acl,
)
from pgcompany.kernel.commit import commit_command
from pgcompany.simulation.observe import observe, read_entity_as

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]


@pytest.mark.pg_integration
def test_oq01_strict_revoke_vs_human_like_on_entity_acl_shrinkage(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """OQ-01: authoritative reads denied in both modes; memory cleared only in strict_revoke."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1330 = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        for mode in ("strict_revoke", "human_like"):
            wid, tok = meridian_company_factory(conn)

            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id=f"cap-v1-{mode}",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=0,
                    occurred_at=t1300,
                    tool_name="publish_document",
                    expected_versions={"doc:meridian_cap": 0},
                    entity_writes=(
                        EntityWrite(
                            "doc:meridian_cap",
                            "document",
                            "Budget Cap Draft",
                            "Internal cap $145,000",
                            (INTERNAL_TOKEN_ID, tok["actor:priya"]),
                            t1300,
                        ),
                    ),
                    events=(EventSpec("doc_published", ("doc:meridian_cap",)),),
                ),
            )
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO actor_memories (
                        memory_id, company_id, actor_id, memory_kind, content_text,
                        confidence, observed_seq, observed_at, source_entity_refs
                    ) VALUES (
                        %s, %s, 'actor:maya', 'episodic', 'Draft cap $145,000',
                        0.9, 1, %s, ARRAY['doc:meridian_cap']::text[]
                    )
                    """,
                    (uuid.uuid4(), wid, t1330),
                )

            commit_command(
                conn,
                KernelCommand(
                    company_id=wid,
                    command_id=f"cap-v2-{mode}",
                    worker_epoch=1,
                    actor_id="actor:priya",
                    actor_kind="internal",
                    origin_kind="actor",
                    observed_seq=1,
                    occurred_at=t1400,
                    tool_name="update_acl",
                    expected_versions={"doc:meridian_cap": 1},
                    entity_writes=(
                        EntityWrite(
                            "doc:meridian_cap",
                            "document",
                            "Budget Cap Restricted",
                            "Internal cap $145,000",
                            (tok["actor:priya"], tok["actor:helena"]),
                            t1400,
                        ),
                    ),
                    events=(EventSpec("acl_revoked", ("doc:meridian_cap",)),),
                ),
                memory_revocation_mode=mode,
            )

            env = observe(
                conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1430
            )
            assert env.records == ()
            with pytest.raises(AccessDeniedError) as exc:
                read_entity_as(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id="doc:meridian_cap",
                    snapshot_seq=2,
                    as_of=t1430,
                )
            assert str(exc.value) == NEUTRAL_UNAVAILABLE_MESSAGE
            assert "145,000" not in str(exc.value)

            if mode == "strict_revoke":
                assert env.memories == ()
                hist = observe(
                    conn, company_id=wid, principal_id="actor:maya", snapshot_seq=1, as_of=t1330
                )
                assert len(hist.memories) == 1
            else:
                assert len(env.memories) == 1


@pytest.mark.pg_integration
def test_container_removal_and_subgroup_detachment_memory_invalidation(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Container & subgroup removal invalidates lost-access memories without false positives."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        with conn.transaction(), conn.cursor() as cur:
            space_tok = register_group_acl(
                cur,
                company_id=wid,
                group_id="space:restricted_ops",
                group_kind="space",
                display_name="Restricted Ops",
            )
            sub_tok = register_group_acl(
                cur,
                company_id=wid,
                group_id="team:analysts",
                group_kind="team",
                display_name="Analysts",
            )
            assert space_tok is not None and sub_tok is not None
            # Nested membership: maya -> team:analysts -> space:restricted_ops
            record_group_membership(
                cur,
                company_id=wid,
                group_id="team:analysts",
                member_id="actor:maya",
                member_kind="actor",
                commit_seq=0,
                available_at=t1300,
            )
            record_group_membership(
                cur,
                company_id=wid,
                group_id="space:restricted_ops",
                member_id="team:analysts",
                member_kind="group",
                commit_seq=0,
                available_at=t1300,
            )

        # seq=1: doc:only_in_ops (gated ONLY by space_tok) + doc:shared_both (space_tok + maya)
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="seed-container-mem",
                worker_epoch=1,
                actor_id="actor:helena",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=t1300,
                tool_name="seed",
                expected_versions={"doc:only_in_ops": 0, "doc:shared_both": 0},
                entity_writes=(
                    EntityWrite(
                        "doc:only_in_ops", "document", "Ops Only", "secret", (space_tok,), t1300
                    ),
                    EntityWrite(
                        "doc:shared_both",
                        "document",
                        "Shared Both",
                        "still readable",
                        (space_tok, tok["actor:maya"]),
                        t1300,
                    ),
                ),
                events=(EventSpec("seeded"),),
            ),
        )

        # Maya holds two memories: one referencing doc:only_in_ops, one referencing doc:shared_both
        mem_lost_id = uuid.uuid4()
        mem_keep_id = uuid.uuid4()
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO actor_memories (
                    memory_id, company_id, actor_id, memory_kind, content_text,
                    observed_seq, observed_at, source_entity_refs
                ) VALUES
                    (%s, %s, 'actor:maya', 'episodic', 'Ops secret note', 1, %s,
                     ARRAY['doc:only_in_ops']::text[]),
                    (%s, %s, 'actor:maya', 'episodic', 'Shared note', 1, %s,
                     ARRAY['doc:shared_both']::text[])
                """,
                (mem_lost_id, wid, t1300, mem_keep_id, wid, t1300),
            )

        # seq=2: Detach nested subgroup team:analysts from space:restricted_ops (strict_revoke)
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("UPDATE companies SET current_commit_seq = 2 WHERE company_id = %s", (wid,))
            record_group_membership(
                cur,
                company_id=wid,
                group_id="space:restricted_ops",
                member_id="team:analysts",
                member_kind="group",
                commit_seq=2,
                available_at=t1400,
                is_active=False,
                memory_revocation_mode="strict_revoke",
            )

        env = observe(conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1430)
        # Only doc:shared_both remains readable; ONLY mem_lost_id was invalidated (no false kill!)
        assert [r.entity_id for r in env.records] == ["doc:shared_both"]
        assert [m.memory_id for m in env.memories] == [mem_keep_id]


@pytest.mark.pg_integration
def test_mail_group_snapshot_cyclic_nesting_and_historical_channel_expansion(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Mail group freezes send-time recipients; dynamic channel expands bitemporally on history."""
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
    t1505 = datetime(2026, 9, 15, 15, 5, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        with conn.transaction(), conn.cursor() as cur:
            assert (
                register_group_acl(
                    cur,
                    company_id=wid,
                    group_id="mail:meridian_team",
                    group_kind="mail_group",
                    display_name="Meridian List",
                )
                is None
            )
            register_group_acl(
                cur,
                company_id=wid,
                group_id="mail:sub_a",
                group_kind="mail_group",
                display_name="A",
            )
            chan_tok = register_group_acl(
                cur,
                company_id=wid,
                group_id="channel:meridian_ops",
                group_kind="channel",
                display_name="Meridian Ops Channel",
            )
            assert chan_tok is not None

            for grp, mem, kind in (
                ("mail:meridian_team", "actor:daniel", "actor"),
                ("mail:meridian_team", "mail:sub_a", "group"),
                ("mail:sub_a", "mail:meridian_team", "group"),  # intentional cycle
                ("mail:sub_a", "actor:maya", "actor"),
                ("channel:meridian_ops", "actor:daniel", "actor"),
                ("channel:meridian_ops", "actor:maya", "actor"),
            ):
                record_group_membership(
                    cur,
                    company_id=wid,
                    group_id=grp,
                    member_id=mem,
                    member_kind=kind,  # type: ignore[arg-type]
                    commit_seq=0,
                    available_at=t1400,
                )

            frozen = freeze_mail_group_recipient_tokens(
                cur,
                company_id=wid,
                group_ids=("mail:meridian_team",),
                extra_actor_ids=("actor:daniel",),
                snapshot_seq=0,
                as_of=t1400,
            )
            assert set(frozen) == {tok["actor:daniel"], tok["actor:maya"]}

        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="send-1400",
                worker_epoch=1,
                actor_id="actor:daniel",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=0,
                occurred_at=t1400,
                tool_name="send",
                expected_versions={"email:1400": 0, "msg:1400": 0},
                entity_writes=(
                    EntityWrite("email:1400", "email", "Sync", "Mail body", frozen, t1400),
                    EntityWrite(
                        "msg:1400",
                        "chat_msg",
                        "Ops",
                        "Channel body",
                        (chan_tok,),
                        t1400,
                        parent_entity_id="channel:meridian_ops",
                    ),
                ),
                events=(EventSpec("sent"),),
            ),
        )

        # seq=2 (15:00): Lucas joins both groups
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("UPDATE companies SET current_commit_seq = 2 WHERE company_id = %s", (wid,))
            for grp in ("mail:meridian_team", "channel:meridian_ops"):
                record_group_membership(
                    cur,
                    company_id=wid,
                    group_id=grp,
                    member_id="actor:lucas",
                    member_kind="actor",
                    commit_seq=2,
                    available_at=t1500,
                )

        # Live (15:05): Lucas sees dynamic channel msg, NOT old mail_group email
        lucas_live = observe(
            conn, company_id=wid, principal_id="actor:lucas", snapshot_seq=2, as_of=t1505
        )
        assert [r.entity_id for r in lucas_live.records] == ["msg:1400"]
        assert lucas_live.records[0].parent_title == "Meridian Ops Channel"

        # Historical (seq=1, 14:30): Lucas sees NEITHER (no leak from live principal_token_sets)
        lucas_hist = observe(
            conn, company_id=wid, principal_id="actor:lucas", snapshot_seq=1, as_of=t1430
        )
        assert lucas_hist.records == ()


@pytest.mark.pg_integration
def test_external_principal_isolation(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """External client actor:ext_claire never receives @internal token or sees internal docs."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="ext-seed",
                worker_epoch=1,
                actor_id="actor:daniel",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=0,
                occurred_at=t1300,
                tool_name="seed",
                expected_versions={"doc:internal_plan": 0, "email:ext_confirm": 0},
                entity_writes=(
                    EntityWrite(
                        "doc:internal_plan",
                        "document",
                        "Internal Plan",
                        "For Northstar staff only",
                        (INTERNAL_TOKEN_ID,),
                        t1300,
                    ),
                    EntityWrite(
                        "email:ext_confirm",
                        "email",
                        "Date Confirmed",
                        "Confirmed Sep 28 with Claire",
                        (tok["actor:daniel"], tok["actor:ext_claire"]),
                        t1300,
                    ),
                ),
                events=(EventSpec("seeded"),),
            ),
        )

        claire_env = observe(
            conn, company_id=wid, principal_id="actor:ext_claire", snapshot_seq=1, as_of=t1430
        )
        assert [r.entity_id for r in claire_env.records] == ["email:ext_confirm"]
        with pytest.raises(AccessDeniedError):
            read_entity_as(
                conn,
                company_id=wid,
                principal_id="actor:ext_claire",
                entity_id="doc:internal_plan",
                snapshot_seq=1,
                as_of=t1430,
            )


@pytest.mark.pg_integration
def test_four_acl_algebraic_properties_envelope_pruning_and_visibility_receipts(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """All 4 algebraic properties (invariance, monotonicity, same-name, reference closure)."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        with conn.transaction(), conn.cursor() as cur:
            priv_space_tok = register_group_acl(
                cur,
                company_id=wid,
                group_id="space:secret_finance",
                group_kind="space",
                display_name="Confidential Cap $145,000",
            )
            team_space_tok = register_group_acl(
                cur,
                company_id=wid,
                group_id="space:proj_meridian",
                group_kind="space",
                display_name="Project Meridian Workspace",
            )
            assert priv_space_tok is not None and team_space_tok is not None
            record_group_membership(
                cur,
                company_id=wid,
                group_id="space:proj_meridian",
                member_id="actor:maya",
                member_kind="actor",
                commit_seq=0,
                available_at=t1300,
            )

        # Include BOTH unauthorized group parent AND unauthorized entity parent (private thread)
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="seed-props",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=t1300,
                tool_name="seed",
                expected_versions={
                    "doc:plan_public": 0,
                    "doc:plan_private_samename": 0,
                    "doc:budget_cap": 0,
                    "email:private_root": 0,
                    "email:reply_to_private": 0,
                    "email:mixed_att": 0,
                },
                entity_writes=(
                    EntityWrite(
                        "doc:plan_public",
                        "document",
                        "Project Meridian Plan",
                        "Review: 2026-09-28",
                        (team_space_tok,),
                        t1300,
                        parent_entity_id="space:proj_meridian",
                    ),
                    EntityWrite(
                        "doc:plan_private_samename",
                        "document",
                        "Project Meridian Plan",
                        "Secret $145,000",
                        (tok["actor:priya"], tok["actor:helena"]),
                        t1300,
                        parent_entity_id="space:secret_finance",
                    ),
                    EntityWrite(
                        "doc:budget_cap",
                        "document",
                        "Budget Cap $145,000",
                        "$145,000",
                        (tok["actor:priya"], tok["actor:helena"]),
                        t1300,
                        parent_entity_id="space:secret_finance",
                    ),
                    EntityWrite(
                        "email:private_root",
                        "email",
                        "Private Root $145,000",
                        "Executive only",
                        (tok["actor:priya"], tok["actor:helena"]),
                        t1300,
                    ),
                    EntityWrite(
                        "email:reply_to_private",
                        "email",
                        "Forwarded Snippet",
                        "Sharing safe portion",
                        (tok["actor:maya"], tok["actor:priya"]),
                        t1300,
                        parent_entity_id="email:private_root",
                    ),
                    EntityWrite(
                        "email:mixed_att",
                        "email",
                        "Schedule Sync",
                        "See attachment",
                        (tok["actor:maya"], tok["actor:priya"]),
                        t1300,
                        parent_entity_id="space:secret_finance",
                    ),
                ),
                edge_writes=(
                    EdgeWrite("email:mixed_att", "attaches", "doc:plan_public", t1300),
                    EdgeWrite("email:mixed_att", "attaches", "doc:budget_cap", t1300),
                ),
                events=(EventSpec("seeded"),),
            ),
        )

        maya_before = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=1, as_of=t1430
        )
        by_id = {r.entity_id: r for r in maya_before.records}
        assert set(by_id) == {"doc:plan_public", "email:mixed_att", "email:reply_to_private"}

        # Whole-envelope pruning: BOTH unauthorized group parent & unauthorized entity parent hidden
        assert by_id["email:mixed_att"].parent_entity_id is None
        assert by_id["email:mixed_att"].parent_title == ""
        assert [a.entity_id for a in by_id["email:mixed_att"].attachments] == ["doc:plan_public"]
        assert by_id["email:reply_to_private"].parent_entity_id is None
        assert by_id["email:reply_to_private"].parent_title == ""
        assert "145,000" not in canonical_json_bytes(maya_before).decode("utf-8")

        # Property 4 (Reference Closure): every returned entity & attachment ref is readable
        for rec in maya_before.records:
            assert (
                read_entity_as(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id=rec.entity_id,
                    snapshot_seq=1,
                    as_of=t1430,
                ).version
                == rec.version
            )
            for att in rec.attachments:
                assert (
                    read_entity_as(
                        conn,
                        company_id=wid,
                        principal_id="actor:maya",
                        entity_id=att.entity_id,
                        snapshot_seq=1,
                        as_of=t1430,
                    ).version
                    == att.version
                )

        # Property 1 (Private Perturbation Byte-Identical): mutate $145,000 -> $168,000 + new secret
        before_bytes = canonical_json_bytes(maya_before)
        before_digest = maya_before.canonical_digest()
        commit_command(
            conn,
            KernelCommand(
                company_id=wid,
                command_id="perturb-priv",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=1,
                occurred_at=t1400,
                tool_name="update_cap",
                expected_versions={"doc:budget_cap": 1, "doc:extra_secret": 0},
                entity_writes=(
                    EntityWrite(
                        "doc:budget_cap",
                        "document",
                        "Budget Cap $168,000",
                        "$168,000",
                        (tok["actor:priya"], tok["actor:helena"]),
                        t1400,
                    ),
                    EntityWrite(
                        "doc:extra_secret",
                        "document",
                        "Board Memo",
                        "$999,000",
                        (tok["actor:helena"],),
                        t1400,
                    ),
                ),
                events=(EventSpec("perturbed"),),
            ),
        )
        maya_same_seq = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=1, as_of=t1430
        )
        assert canonical_json_bytes(maya_same_seq) == before_bytes
        assert maya_same_seq.canonical_digest() == before_digest

        # Property 2 (Revocation Monotonicity): remove Maya from space:proj_meridian
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("UPDATE companies SET current_commit_seq = 3 WHERE company_id = %s", (wid,))
            record_group_membership(
                cur,
                company_id=wid,
                group_id="space:proj_meridian",
                member_id="actor:maya",
                member_kind="actor",
                commit_seq=3,
                available_at=t1400,
                is_active=False,
            )
        maya_demoted = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=3, as_of=t1430
        )
        assert {r.entity_id for r in maya_demoted.records} < set(by_id)

        # Visibility receipts: delivered/shown ok, 'understood' rejected
        with conn.transaction(), conn.cursor() as cur:
            record_visibility_receipt(
                cur,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="email:mixed_att",
                version=1,
                receipt_kind="delivered",
                at_sim_time=t1300,
                commit_seq=1,
            )
            record_visibility_receipt(
                cur,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="email:mixed_att",
                version=1,
                receipt_kind="shown",
                at_sim_time=t1430,
                commit_seq=1,
            )
            with pytest.raises(ValueError, match="Unsupported visibility receipt_kind"):
                record_visibility_receipt(
                    cur,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id="email:mixed_att",
                    version=1,
                    receipt_kind="understood",  # type: ignore[arg-type]
                    at_sim_time=t1430,
                    commit_seq=1,
                )
