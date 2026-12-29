"""Live PostgreSQL 17 integration tests for TC-07 unified observe(), ACL, and OQ-01."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.hashing import canonical_json_bytes
from pgcompany.contracts.kernel import EdgeWrite, EntityWrite, EventSpec, KernelCommand
from pgcompany.contracts.observation import (
    NEUTRAL_UNAVAILABLE_MESSAGE,
    AccessDeniedError,
    AuthorizationUnavailableError,
)
from pgcompany.kernel.acl import (
    INTERNAL_TOKEN_ID,
    freeze_mail_group_recipient_tokens,
    record_group_membership,
    record_visibility_receipt,
    register_actor_acl,
    register_group_acl,
)
from pgcompany.kernel.commit import commit_command
from pgcompany.simulation.observe import observe, read_entity_as
from pgcompany.store import readonly


def _db_config() -> DatabaseConfig:
    defaults = DatabaseConfig()
    return DatabaseConfig(
        direct_dsn=os.environ.get("PGCOMPANY_TEST_DIRECT_DSN", defaults.direct_dsn),
        pooled_dsn=os.environ.get("PGCOMPANY_TEST_POOLED_DSN", defaults.pooled_dsn),
    )


def _setup_meridian_world(
    conn: psycopg.Connection[Any],
) -> tuple[uuid.UUID, dict[str, int]]:
    world_id = uuid.uuid4()
    now = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    actors = [
        ("actor:daniel", "internal", "Daniel Okafor"),
        ("actor:maya", "internal", "Maya Patel"),
        ("actor:priya", "internal", "Priya Nair"),
        ("actor:helena", "internal", "Helena Lindqvist"),
        ("actor:lucas", "internal", "Lucas Moreau"),
        ("actor:ext_claire", "external", "Claire Bennett"),
    ]
    tokens: dict[str, int] = {}
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO worlds (
                world_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                current_epoch, sim_clock, horizon_end, schema_version, policy_version, config_json
            ) VALUES (
                %s, 'Northstar Advisory', 'knowledge_collab', '0.1.0', 'running',
                1, %s, %s, 'v1', 'v1', '{}'::jsonb
            )
            """,
            (world_id, now, now + timedelta(days=7)),
        )
        for actor_id, kind, name in actors:
            cur.execute(
                """
                INSERT INTO actors (world_id, actor_id, actor_kind, display_name)
                VALUES (%s, %s, %s, %s)
                """,
                (world_id, actor_id, kind, name),
            )
            tokens[actor_id] = register_actor_acl(
                cur,
                world_id=world_id,
                actor_id=actor_id,
                actor_kind=kind,  # type: ignore[arg-type]
                policy_seq=0,
            )
    return world_id, tokens


@pytest.mark.pg_integration
def test_revocation_never_falls_back_to_v1_and_oq01_memory_modes() -> None:
    """Acceptance 2 & OQ-01: v1(13:00 public) -> v2(14:00 finance-only) never leaks v1 at 14:30."""
    cfg = _db_config()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1330 = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        for mode in ("strict_revoke", "human_like"):
            world_id, tok = _setup_meridian_world(conn)

            # seq=1: doc:meridian_cap v1 mistakenly public (@internal) at 13:00
            commit_command(
                conn,
                KernelCommand(
                    world_id=world_id,
                    command_id=f"cmd-cap-v1-{mode}",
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
                            entity_id="doc:meridian_cap",
                            entity_type="document",
                            title="Meridian Budget Cap (Draft)",
                            body_text="Internal cap is $145,000",
                            acl_tokens=(INTERNAL_TOKEN_ID, tok["actor:priya"]),
                            available_at=t1300,
                        ),
                    ),
                    events=(EventSpec("doc_published", ("doc:meridian_cap",)),),
                ),
            )

            # Maya observes v1 at 13:30 and writes a Layer-3 memory referencing doc:meridian_cap
            env_before = observe(
                conn,
                world_id=world_id,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=t1330,
            )
            assert [r.entity_id for r in env_before.records] == ["doc:meridian_cap"]

            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO actor_memories (
                        memory_id, world_id, actor_id, memory_kind, content_text,
                        confidence, observed_seq, observed_at, source_entity_refs
                    ) VALUES (
                        %s, %s, 'actor:maya', 'episodic', 'Saw cap $145,000 in draft',
                        0.9, 1, %s, ARRAY['doc:meridian_cap']::text[]
                    )
                    """,
                    (uuid.uuid4(), world_id, t1330),
                )

            # seq=2: Priya revokes public access at 14:00 (v2 finance-only: priya + helena)
            commit_command(
                conn,
                KernelCommand(
                    world_id=world_id,
                    command_id=f"cmd-cap-v2-{mode}",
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
                            entity_id="doc:meridian_cap",
                            entity_type="document",
                            title="Meridian Budget Cap (Restricted)",
                            body_text="Internal cap is $145,000",
                            acl_tokens=(tok["actor:priya"], tok["actor:helena"]),
                            available_at=t1400,
                        ),
                    ),
                    events=(EventSpec("acl_revoked", ("doc:meridian_cap",)),),
                ),
                memory_revocation_mode=mode,
            )

            # At 14:30 (seq=2), authoritative records MUST be empty for Maya in BOTH modes!
            env_after = observe(
                conn,
                world_id=world_id,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=t1430,
            )
            assert env_after.records == ()

            # Point read by Maya raises neutral AccessDeniedError without leaking title or $145,000
            with pytest.raises(AccessDeniedError) as denied_exc:
                read_entity_as(
                    conn,
                    world_id=world_id,
                    principal_id="actor:maya",
                    entity_id="doc:meridian_cap",
                    snapshot_seq=2,
                    as_of=t1430,
                )
            assert str(denied_exc.value) == NEUTRAL_UNAVAILABLE_MESSAGE
            assert "Budget" not in str(denied_exc.value)
            assert "145,000" not in str(denied_exc.value)

            # Priya can read v2 cleanly
            priya_rec = read_entity_as(
                conn,
                world_id=world_id,
                principal_id="actor:priya",
                entity_id="doc:meridian_cap",
                snapshot_seq=2,
                as_of=t1430,
            )
            assert priya_rec.version == 2

            # OQ-01 Layer-3 memory differentiation:
            if mode == "strict_revoke":
                assert env_after.memories == ()
                # Historical replay BEFORE revocation (seq=1, 13:30) still sees pre-revocation state
                env_hist = observe(
                    conn,
                    world_id=world_id,
                    principal_id="actor:maya",
                    snapshot_seq=1,
                    as_of=t1330,
                )
                assert len(env_hist.memories) == 1
            else:
                # human_like keeps prior subjective impression while authoritative reads stay denied
                assert len(env_after.memories) == 1
                assert "$145,000" in env_after.memories[0].content_text


@pytest.mark.pg_integration
def test_mail_group_snapshot_vs_dynamic_channel_and_historical_slice_expansion() -> None:
    """Acceptance 3 & OQ-01 historical bitemporal group expansion (including cycle safety)."""
    cfg = _db_config()
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
    t1505 = datetime(2026, 9, 15, 15, 5, tzinfo=UTC)

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        world_id, tok = _setup_meridian_world(conn)

        with conn.transaction(), conn.cursor() as cur:
            # Register mail_group with cyclic nested sub-groups (proves cycle-safe recursion)
            assert (
                register_group_acl(
                    cur,
                    world_id=world_id,
                    group_id="mail:meridian_team",
                    group_kind="mail_group",
                    display_name="Meridian Mailing List",
                )
                is None
            )
            register_group_acl(
                cur,
                world_id=world_id,
                group_id="mail:sub_a",
                group_kind="mail_group",
                display_name="Sub A",
            )
            chan_tok = register_group_acl(
                cur,
                world_id=world_id,
                group_id="channel:meridian_ops",
                group_kind="channel",
                display_name="Meridian Ops Channel",
            )
            assert chan_tok is not None

            # At seq=0 / 14:00: Daniel & Maya are in mail:meridian_team (via cycle) and channel
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="mail:meridian_team",
                member_id="actor:daniel",
                member_kind="actor",
                commit_seq=0,
                available_at=t1400,
            )
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="mail:meridian_team",
                member_id="mail:sub_a",
                member_kind="group",
                commit_seq=0,
                available_at=t1400,
            )
            # Intentional cycle back from sub_a -> mail:meridian_team
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="mail:sub_a",
                member_id="mail:meridian_team",
                member_kind="group",
                commit_seq=0,
                available_at=t1400,
            )
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="mail:sub_a",
                member_id="actor:maya",
                member_kind="actor",
                commit_seq=0,
                available_at=t1400,
            )
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="channel:meridian_ops",
                member_id="actor:daniel",
                member_kind="actor",
                commit_seq=0,
                available_at=t1400,
            )
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="channel:meridian_ops",
                member_id="actor:maya",
                member_kind="actor",
                commit_seq=0,
                available_at=t1400,
            )

            frozen_mail_tokens = freeze_mail_group_recipient_tokens(
                cur,
                world_id=world_id,
                group_ids=("mail:meridian_team",),
                extra_actor_ids=("actor:daniel",),
                snapshot_seq=0,
                as_of=t1400,
            )
            assert set(frozen_mail_tokens) == {tok["actor:daniel"], tok["actor:maya"]}

        # seq=1 (14:00): Send mail_group email (frozen tokens) + dynamic channel message
        commit_command(
            conn,
            KernelCommand(
                world_id=world_id,
                command_id="cmd-1400-msgs",
                worker_epoch=1,
                actor_id="actor:daniel",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=0,
                occurred_at=t1400,
                tool_name="send_messages",
                expected_versions={"email:1400": 0, "msg:1400": 0},
                entity_writes=(
                    EntityWrite(
                        entity_id="email:1400",
                        entity_type="email",
                        title="14:00 Team Sync",
                        body_text="Sent to mail:meridian_team at 14:00",
                        acl_tokens=frozen_mail_tokens,
                        available_at=t1400,
                    ),
                    EntityWrite(
                        entity_id="msg:1400",
                        entity_type="chat_msg",
                        parent_entity_id="channel:meridian_ops",
                        title="Ops Update",
                        body_text="Posted in dynamic channel at 14:00",
                        acl_tokens=(chan_tok,),
                        available_at=t1400,
                    ),
                ),
                events=(EventSpec("messages_sent", ("email:1400", "msg:1400")),),
            ),
        )

        # seq=2 (15:00): Newcomer Lucas joins BOTH mail:meridian_team and channel:meridian_ops
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "UPDATE worlds SET current_commit_seq = 2 WHERE world_id = %s",
                (world_id,),
            )
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="mail:meridian_team",
                member_id="actor:lucas",
                member_kind="actor",
                commit_seq=2,
                available_at=t1500,
            )
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="channel:meridian_ops",
                member_id="actor:lucas",
                member_kind="actor",
                commit_seq=2,
                available_at=t1500,
            )

        # At live frontier (seq=2, 15:05):
        # - Lucas MUST NOT see old email:1400 (send-time mail_group snapshot)
        # - Lucas MUST see msg:1400 in dynamic channel with parent_title resolved (0 rewrites)
        lucas_live = observe(
            conn,
            world_id=world_id,
            principal_id="actor:lucas",
            snapshot_seq=2,
            as_of=t1505,
        )
        assert [r.entity_id for r in lucas_live.records] == ["msg:1400"]
        assert lucas_live.records[0].parent_entity_id == "channel:meridian_ops"
        assert lucas_live.records[0].parent_title == "Meridian Ops Channel"

        # At historical slice (seq=1, 14:30 — BEFORE Lucas joined at 15:00):
        # Lucas MUST NOT see msg:1400 either (historical bitemporal group expansion, no live leak)
        lucas_hist = observe(
            conn,
            world_id=world_id,
            principal_id="actor:lucas",
            snapshot_seq=1,
            as_of=t1430,
        )
        assert lucas_hist.records == ()


@pytest.mark.pg_integration
def test_four_acl_algebraic_properties_envelope_pruning_and_fail_closed() -> None:
    """Acceptance 1, 4, 5: whole-envelope pruning, 4 algebraic ACL properties, Fail-Closed."""
    cfg = _db_config()
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        world_id, tok = _setup_meridian_world(conn)

        with conn.transaction(), conn.cursor() as cur:
            priv_space_tok = register_group_acl(
                cur,
                world_id=world_id,
                group_id="space:secret_finance",
                group_kind="space",
                display_name="Confidential Layoff & Cap $145,000",
            )
            team_space_tok = register_group_acl(
                cur,
                world_id=world_id,
                group_id="space:proj_meridian",
                group_kind="space",
                display_name="Project Meridian Workspace",
            )
            assert priv_space_tok is not None and team_space_tok is not None
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="space:proj_meridian",
                member_id="actor:maya",
                member_kind="actor",
                commit_seq=0,
                available_at=t1300,
            )

        # Seed:
        # 1. Public plan under space:proj_meridian
        # 2. Private doc with the EXACT SAME title ("Project Meridian Plan") -> tests name isolation
        # 3. Private finance cap ($145,000)
        # 4. Shared email placed under unauthorized parent space:secret_finance with 2 attachments
        #    (1 authorized public plan + 1 unauthorized private cap) -> tests whole-envelope pruning
        commit_command(
            conn,
            KernelCommand(
                world_id=world_id,
                command_id="cmd-seed-algebra",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="seed",
                observed_seq=0,
                occurred_at=t1300,
                tool_name="seed_world",
                expected_versions={
                    "doc:plan_public": 0,
                    "doc:plan_private_samename": 0,
                    "doc:budget_cap": 0,
                    "email:shared_with_mixed_att": 0,
                },
                entity_writes=(
                    EntityWrite(
                        entity_id="doc:plan_public",
                        entity_type="document",
                        parent_entity_id="space:proj_meridian",
                        title="Project Meridian Plan",
                        body_text="Public review schedule: 2026-09-28",
                        acl_tokens=(team_space_tok,),
                        available_at=t1300,
                    ),
                    EntityWrite(
                        entity_id="doc:plan_private_samename",
                        entity_type="document",
                        parent_entity_id="space:secret_finance",
                        title="Project Meridian Plan",
                        body_text="Secret executive version $145,000",
                        acl_tokens=(tok["actor:priya"], tok["actor:helena"]),
                        available_at=t1300,
                    ),
                    EntityWrite(
                        entity_id="doc:budget_cap",
                        entity_type="document",
                        parent_entity_id="space:secret_finance",
                        title="Internal Budget Cap $145,000",
                        body_text="Hard cap = $145,000",
                        acl_tokens=(tok["actor:priya"], tok["actor:helena"]),
                        available_at=t1300,
                    ),
                    EntityWrite(
                        entity_id="email:shared_with_mixed_att",
                        entity_type="email",
                        parent_entity_id="space:secret_finance",
                        title="Schedule Sync",
                        body_text="Please check the attached plan.",
                        acl_tokens=(tok["actor:maya"], tok["actor:priya"]),
                        available_at=t1300,
                    ),
                ),
                edge_writes=(
                    EdgeWrite("email:shared_with_mixed_att", "attaches", "doc:plan_public", t1300),
                    EdgeWrite("email:shared_with_mixed_att", "attaches", "doc:budget_cap", t1300),
                ),
                events=(EventSpec("seeded"),),
            ),
        )

        # Observe Maya before private perturbation
        maya_before = observe(
            conn,
            world_id=world_id,
            principal_id="actor:maya",
            snapshot_seq=1,
            as_of=t1430,
        )
        assert [r.entity_id for r in maya_before.records] == [
            "doc:plan_public",
            "email:shared_with_mixed_att",
        ]
        # Verify whole-envelope pruning on email: unauthorized parent & private attachment stripped!
        email_rec = maya_before.records[1]
        assert email_rec.parent_entity_id is None
        assert email_rec.parent_title == ""
        assert [a.entity_id for a in email_rec.attachments] == ["doc:plan_public"]
        assert "145,000" not in canonical_json_bytes(maya_before).decode("utf-8")
        assert "Confidential Layoff" not in canonical_json_bytes(maya_before).decode("utf-8")
        # Same-name private doc did not cross-leak
        assert maya_before.records[0].parent_title == "Project Meridian Workspace"

        # Property 1: Private perturbation ($145,000 -> $168,000 + brand new private doc)
        # Maya's ObservationEnvelope bytes & digest MUST be byte-for-byte identical!
        before_bytes = canonical_json_bytes(maya_before)
        before_digest = maya_before.canonical_digest()
        commit_command(
            conn,
            KernelCommand(
                world_id=world_id,
                command_id="cmd-perturb-private",
                worker_epoch=1,
                actor_id="actor:priya",
                actor_kind="internal",
                origin_kind="actor",
                observed_seq=1,
                occurred_at=t1400,
                tool_name="update_private_cap",
                expected_versions={"doc:budget_cap": 1, "doc:extra_secret": 0},
                entity_writes=(
                    EntityWrite(
                        entity_id="doc:budget_cap",
                        entity_type="document",
                        parent_entity_id="space:secret_finance",
                        title="Internal Budget Cap $168,000",
                        body_text="Hard cap = $168,000",
                        acl_tokens=(tok["actor:priya"], tok["actor:helena"]),
                        available_at=t1400,
                    ),
                    EntityWrite(
                        entity_id="doc:extra_secret",
                        entity_type="document",
                        title="Board Memo",
                        body_text="Top secret $999,000",
                        acl_tokens=(tok["actor:helena"],),
                        available_at=t1400,
                    ),
                ),
                events=(EventSpec("private_updated"),),
            ),
        )
        maya_after_perturb = observe(
            conn,
            world_id=world_id,
            principal_id="actor:maya",
            snapshot_seq=2,
            as_of=t1430,
        )
        # Compare records & memories bytes (excluding snapshot_seq metadata field)
        assert canonical_json_bytes(maya_after_perturb.records) == canonical_json_bytes(
            maya_before.records
        )
        # Also at same snapshot_seq=1, full envelope including digest is byte-for-byte identical
        maya_same_seq = observe(
            conn,
            world_id=world_id,
            principal_id="actor:maya",
            snapshot_seq=1,
            as_of=t1430,
        )
        assert canonical_json_bytes(maya_same_seq) == before_bytes
        assert maya_same_seq.canonical_digest() == before_digest

        # Property 2 (Revocation Monotonicity): remove Maya from space:proj_meridian
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("UPDATE worlds SET current_commit_seq = 3 WHERE world_id = %s", (world_id,))
            record_group_membership(
                cur,
                world_id=world_id,
                group_id="space:proj_meridian",
                member_id="actor:maya",
                member_kind="actor",
                commit_seq=3,
                available_at=t1400,
                is_active=False,
                memory_revocation_mode="strict_revoke",
            )
        maya_demoted = observe(
            conn,
            world_id=world_id,
            principal_id="actor:maya",
            snapshot_seq=3,
            as_of=t1430,
        )
        before_ids = {r.entity_id for r in maya_before.records}
        demoted_ids = {r.entity_id for r in maya_demoted.records}
        assert demoted_ids < before_ids
        assert demoted_ids == {"email:shared_with_mixed_att"}
        assert maya_demoted.records[0].attachments == ()

        # Visibility receipts: delivered & shown allowed; 'understood' rejected
        with conn.transaction(), conn.cursor() as cur:
            record_visibility_receipt(
                cur,
                world_id=world_id,
                principal_id="actor:maya",
                entity_id="email:shared_with_mixed_att",
                version=1,
                receipt_kind="delivered",
                at_sim_time=t1300,
                commit_seq=1,
            )
            record_visibility_receipt(
                cur,
                world_id=world_id,
                principal_id="actor:maya",
                entity_id="email:shared_with_mixed_att",
                version=1,
                receipt_kind="shown",
                at_sim_time=t1430,
                commit_seq=1,
            )
            with pytest.raises(ValueError, match="Unsupported visibility receipt_kind"):
                record_visibility_receipt(
                    cur,
                    world_id=world_id,
                    principal_id="actor:maya",
                    entity_id="email:shared_with_mixed_att",
                    version=1,
                    receipt_kind="understood",  # type: ignore[arg-type]
                    at_sim_time=t1430,
                    commit_seq=1,
                )

        # Acceptance 5: Fail-Closed when authorization service raises an exception
        def _broken_auth(*_args: Any, **_kwargs: Any) -> tuple[int, ...]:
            raise RuntimeError("Auth directory unreachable: Internal Budget Cap $145,000")

        with pytest.raises(AuthorizationUnavailableError) as auth_exc:
            observe(
                conn,
                world_id=world_id,
                principal_id="actor:maya",
                snapshot_seq=3,
                as_of=t1430,
                _token_resolver=_broken_auth,
            )
        assert str(auth_exc.value) == NEUTRAL_UNAVAILABLE_MESSAGE
        assert "145,000" not in str(auth_exc.value)


@pytest.mark.pg_integration
def test_explain_uses_live_and_bitemporal_indexes_on_5000_rows() -> None:
    """TC-07 Stopping Condition: EXPLAIN uses idx_ev_live_* / idx_ev_bitemporal (no Seq Scan)."""
    cfg = _db_config()
    world_id = uuid.uuid4()
    t0 = datetime(2026, 9, 15, 10, 0, tzinfo=UTC)

    # Confirm zero DISTINCT ON in readonly observation queries
    assert "DISTINCT ON" not in readonly.LIVE_OBSERVE_SQL.upper()
    assert "DISTINCT ON" not in readonly.BITEMPORAL_OBSERVE_SQL.upper()

    with (
        psycopg.connect(cfg.direct_dsn, connect_timeout=10, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        cur.execute(
            """
                INSERT INTO worlds (
                    world_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, current_commit_seq, sim_clock, horizon_end,
                    schema_version, policy_version, config_json
                ) VALUES (
                    %s, 'Bench Org', 'knowledge_collab', '0.1.0', 'running',
                    1, 5000, %s, %s, 'v1', 'v1', '{}'::jsonb
                )
                """,
            (world_id, t0 + timedelta(hours=5), t0 + timedelta(days=7)),
        )
        # Bulk insert 5,000 rows: 4,990 private (token 99), 10 visible to principal (token 7)
        cur.execute(
            """
                INSERT INTO entity_versions (
                    world_id, entity_id, version, entity_type, commit_seq,
                    occurred_at, available_at, acl_tokens, origin_kind,
                    actor_id, actor_kind, title, body_text, content_sha256, command_id
                )
                SELECT
                    %s,
                    'doc:bulk-' || gs,
                    1,
                    'document',
                    gs,
                    %s + (gs || ' seconds')::interval,
                    %s + (gs || ' seconds')::interval,
                    CASE WHEN gs <= 10 THEN ARRAY[7]::int4[] ELSE ARRAY[99]::int4[] END,
                    'seed',
                    'actor:priya',
                    'internal',
                    'Bulk Doc ' || gs,
                    'Body ' || gs,
                    md5('bulk-' || gs) || md5('bulk-' || gs),
                    'cmd-bulk-' || gs
                  FROM generate_series(1, 5000) AS gs
                """,
            (world_id, t0, t0),
        )
        # VACUUM ANALYZE sets visibility map bits so PG can evaluate Index-Only Scans
        cur.execute("VACUUM ANALYZE entity_versions")

        # Resolve PostgreSQL child partition index names back to their parent index names
        cur.execute(
            """
                SELECT child.relname, parent.relname
                  FROM pg_inherits inh
                  JOIN pg_class child ON child.oid = inh.inhrelid
                  JOIN pg_class parent ON parent.oid = inh.inhparent
                 WHERE parent.relname IN (
                     'idx_ev_live_acl_gin',
                     'idx_ev_live_type_avail',
                     'idx_ev_bitemporal',
                     'entity_versions_world_id_commit_seq_entity_id_key'
                 )
                """
        )
        child_to_parent = {str(r[0]): str(r[1]) for r in cur.fetchall()}

        # 1. Live fast path EXPLAIN must use a child of idx_ev_live_* (zero Seq Scan)
        cur.execute(
            "EXPLAIN (FORMAT TEXT) " + readonly.LIVE_OBSERVE_SQL,
            (world_id, t0 + timedelta(hours=4), [7], 50),
        )
        live_plan = "\n".join(r[0] for r in cur.fetchall())
        live_parents = {parent for child, parent in child_to_parent.items() if child in live_plan}
        assert any(p.startswith("idx_ev_live_") for p in live_parents), (
            f"Expected child of idx_ev_live_* in plan:\n{live_plan}"
        )
        assert "Seq Scan" not in live_plan, f"Unexpected Seq Scan in live plan:\n{live_plan}"

        # 2. Historical bitemporal path EXPLAIN must use bitemporal / (world_id, commit_seq)
        #    index (zero Seq Scan), and covering entity_id projection uses idx_ev_bitemporal.
        cur.execute(
            "EXPLAIN (FORMAT TEXT) " + readonly.BITEMPORAL_OBSERVE_SQL,
            (world_id, 250, t0 + timedelta(hours=4), 250, t0 + timedelta(hours=4), [7], 50),
        )
        hist_plan = "\n".join(r[0] for r in cur.fetchall())
        hist_parents = {parent for child, parent in child_to_parent.items() if child in hist_plan}
        assert hist_parents & {
            "idx_ev_bitemporal",
            "entity_versions_world_id_commit_seq_entity_id_key",
        }, f"Expected bitemporal/commit_seq index in plan:\n{hist_plan}"
        assert "Seq Scan" not in hist_plan, f"Unexpected Seq Scan in hist plan:\n{hist_plan}"

        cur.execute(
            """
                EXPLAIN (FORMAT TEXT)
                SELECT ev.entity_id
                  FROM entity_versions ev
                 WHERE ev.world_id = %s
                   AND ev.commit_seq <= %s
                   AND ev.available_at <= %s
                   AND (
                       ev.superseded_seq IS NULL
                       OR ev.superseded_seq > %s
                       OR ev.superseded_available_at > %s
                   )
                   AND ev.acl_tokens && %s::int4[]
                """,
            (world_id, 250, t0 + timedelta(hours=4), 250, t0 + timedelta(hours=4), [7]),
        )
        covering_plan = "\n".join(r[0] for r in cur.fetchall())
        covering_parents = {
            parent for child, parent in child_to_parent.items() if child in covering_plan
        }
        assert "idx_ev_bitemporal" in covering_parents, (
            f"Expected idx_ev_bitemporal Index-Only Scan:\n{covering_plan}"
        )
        assert "Index Only Scan" in covering_plan, (
            f"Expected Index Only Scan on idx_ev_bitemporal:\n{covering_plan}"
        )
        assert "Seq Scan" not in covering_plan
