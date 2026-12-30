"""Focused PostgreSQL 17 tests for bitemporal observe() slicing, filtering & read-only proof."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest

from pgcompany.contracts.branch import BranchScope
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.contracts.kernel import (
    EntityWrite,
    EventSpec,
    KernelCommand,
    UnsupportedBranchError,
)
from pgcompany.contracts.observation import (
    NEUTRAL_UNAVAILABLE_MESSAGE,
    AccessDeniedError,
    AuthorizationUnavailableError,
)
from pgcompany.kernel.acl import INTERNAL_TOKEN_ID
from pgcompany.kernel.commit import commit_command
from pgcompany.simulation.observe import observe, read_entity_as

CompanyFactory = Callable[[psycopg.Connection[Any]], tuple[uuid.UUID, dict[str, int]]]


def _publish(
    conn: psycopg.Connection[Any],
    *,
    company_id: uuid.UUID,
    cmd_id: str,
    actor_id: str,
    observed_seq: int,
    occurred_at: datetime,
    expected_versions: dict[str, int],
    writes: tuple[EntityWrite, ...],
    memory_revocation_mode: str = "strict_revoke",
) -> None:
    commit_command(
        conn,
        KernelCommand(
            company_id=company_id,
            command_id=cmd_id,
            worker_epoch=1,
            actor_id=actor_id,
            actor_kind="internal",
            origin_kind="actor",
            observed_seq=observed_seq,
            occurred_at=occurred_at,
            tool_name="publish_document",
            expected_versions=expected_versions,
            entity_writes=writes,
            events=(EventSpec("entity_written", tuple(expected_versions.keys())),),
        ),
        memory_revocation_mode=memory_revocation_mode,  # type: ignore[arg-type]
    )


@pytest.mark.pg_integration
def test_historical_bitemporal_revocation_never_falls_back_to_v1(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Force BITEMPORAL_OBSERVE_SQL (seq=2 < current_commit_seq=3) after revocation."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        # seq=1: v1 public (@internal)
        _publish(
            conn,
            company_id=wid,
            cmd_id="c1",
            actor_id="actor:priya",
            observed_seq=0,
            occurred_at=t1300,
            expected_versions={"doc:cap": 0},
            writes=(
                EntityWrite(
                    "doc:cap", "document", "Cap v1", "$145,000", (INTERNAL_TOKEN_ID,), t1300
                ),
            ),
        )
        # seq=2: v2 restricted to priya + helena
        _publish(
            conn,
            company_id=wid,
            cmd_id="c2",
            actor_id="actor:priya",
            observed_seq=1,
            occurred_at=t1400,
            expected_versions={"doc:cap": 1},
            writes=(
                EntityWrite(
                    "doc:cap",
                    "document",
                    "Cap v2",
                    "$145,000",
                    (tok["actor:priya"], tok["actor:helena"]),
                    t1400,
                ),
            ),
        )
        # seq=3: unrelated commit so querying seq=2 MUST execute BITEMPORAL_OBSERVE_SQL!
        _publish(
            conn,
            company_id=wid,
            cmd_id="c3",
            actor_id="actor:daniel",
            observed_seq=2,
            occurred_at=t1500,
            expected_versions={"doc:other": 0},
            writes=(
                EntityWrite("doc:other", "document", "Other", "later", (INTERNAL_TOKEN_ID,), t1500),
            ),
        )

        # Historical slice (seq=2, 14:30): Maya MUST NOT see v1 fallback or v2!
        maya_hist = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1430
        )
        assert maya_hist.records == ()
        with pytest.raises(AccessDeniedError) as exc:
            read_entity_as(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="doc:cap",
                snapshot_seq=2,
                as_of=t1430,
            )
        assert str(exc.value) == NEUTRAL_UNAVAILABLE_MESSAGE

        # Priya at same historical slice sees exactly v2 (not v1)
        priya_hist = observe(
            conn, company_id=wid, principal_id="actor:priya", snapshot_seq=2, as_of=t1430
        )
        assert [(r.entity_id, r.version) for r in priya_hist.records] == [("doc:cap", 2)]


@pytest.mark.pg_integration
def test_historical_bitemporal_deduplicates_multi_version_entities(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Force BITEMPORAL_OBSERVE_SQL with public v1 & v2: must return ONLY v2, never both."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        _publish(
            conn,
            company_id=wid,
            cmd_id="p1",
            actor_id="actor:maya",
            observed_seq=0,
            occurred_at=t1300,
            expected_versions={"doc:plan": 0},
            writes=(
                EntityWrite(
                    "doc:plan", "document", "Plan", "2026-09-24", (INTERNAL_TOKEN_ID,), t1300
                ),
            ),
        )
        _publish(
            conn,
            company_id=wid,
            cmd_id="p2",
            actor_id="actor:maya",
            observed_seq=1,
            occurred_at=t1400,
            expected_versions={"doc:plan": 1},
            writes=(
                EntityWrite(
                    "doc:plan", "document", "Plan", "2026-09-28", (INTERNAL_TOKEN_ID,), t1400
                ),
            ),
        )
        _publish(
            conn,
            company_id=wid,
            cmd_id="p3",
            actor_id="actor:daniel",
            observed_seq=2,
            occurred_at=t1500,
            expected_versions={"doc:note": 0},
            writes=(
                EntityWrite("doc:note", "document", "Note", "later", (INTERNAL_TOKEN_ID,), t1500),
            ),
        )

        # Historical seq=2 must yield ONLY doc:plan v2 (never v1 + v2 duplicates)
        env = observe(conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1430)
        assert [(r.entity_id, r.version, r.body_text) for r in env.records] == [
            ("doc:plan", 2, "2026-09-28")
        ]


@pytest.mark.pg_integration
def test_bitemporal_time_split_selects_v1_before_v2_available_at_and_aligns_memory(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """seq=1 v1@13:00 -> seq=2 v2@15:00 (revoked): 14:30 sees v1+mem; 15:30 sees neither."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1330 = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    t1500 = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)
    t1530 = datetime(2026, 9, 15, 15, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, tok = meridian_company_factory(conn)

        _publish(
            conn,
            company_id=wid,
            cmd_id="ts-v1",
            actor_id="actor:priya",
            observed_seq=0,
            occurred_at=t1300,
            expected_versions={"doc:policy": 0},
            writes=(
                EntityWrite(
                    "doc:policy", "document", "Policy v1", "Open draft", (INTERNAL_TOKEN_ID,), t1300
                ),
            ),
        )
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO actor_memories (
                    memory_id, company_id, actor_id, memory_kind, content_text,
                    confidence, observed_seq, observed_at, source_entity_refs
                ) VALUES (
                    %s, %s, 'actor:maya', 'episodic', 'Read open policy draft',
                    0.8, 1, %s, ARRAY['doc:policy']::text[]
                )
                """,
                (uuid.uuid4(), wid, t1330),
            )

        # seq=2 commits a scheduled restriction taking effect at available_at=15:00
        _publish(
            conn,
            company_id=wid,
            cmd_id="ts-v2",
            actor_id="actor:priya",
            observed_seq=1,
            occurred_at=t1430,
            expected_versions={"doc:policy": 1},
            writes=(
                EntityWrite(
                    "doc:policy",
                    "document",
                    "Policy v2",
                    "Restricted",
                    (tok["actor:priya"],),
                    t1500,
                ),
            ),
        )

        # At (seq=2, as_of=14:30): v2 is NOT yet available -> must return v1 AND Maya's memory!
        env_1430 = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1430
        )
        assert [(r.entity_id, r.version) for r in env_1430.records] == [("doc:policy", 1)]
        assert len(env_1430.memories) == 1

        # At (seq=2, as_of=15:30): v2 is now active & revoked -> Maya sees neither record nor memory
        env_1530 = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1530
        )
        assert env_1530.records == ()
        assert env_1530.memories == ()

        # Priya at (seq=2, 15:30) sees v2 (live frontier)
        priya_1530 = read_entity_as(
            conn,
            company_id=wid,
            principal_id="actor:priya",
            entity_id="doc:policy",
            snapshot_seq=2,
            as_of=t1530,
        )
        assert priya_1530.version == 2

        # Commit unrelated seq=3 so (seq=2, 15:30) also exercises BITEMPORAL_OBSERVE_SQL
        t1600 = datetime(2026, 9, 15, 16, 0, tzinfo=UTC)
        _publish(
            conn,
            company_id=wid,
            cmd_id="ts-v3",
            actor_id="actor:daniel",
            observed_seq=2,
            occurred_at=t1600,
            expected_versions={"doc:later": 0},
            writes=(
                EntityWrite("doc:later", "document", "Later", "after", (INTERNAL_TOKEN_ID,), t1600),
            ),
        )
        env_hist_1430 = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1430
        )
        assert [(r.entity_id, r.version) for r in env_hist_1430.records] == [("doc:policy", 1)]
        assert len(env_hist_1430.memories) == 1

        env_hist_1530 = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1530
        )
        assert env_hist_1530.records == ()
        assert env_hist_1530.memories == ()

        priya_hist_1530 = observe(
            conn, company_id=wid, principal_id="actor:priya", snapshot_seq=2, as_of=t1530
        )
        assert [(r.entity_id, r.version) for r in priya_hist_1530.records] == [("doc:policy", 2)]


@pytest.mark.pg_integration
def test_future_available_at_and_logical_delete_boundaries(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Future transcript (15:45) hidden at 14:30; deleted entity hidden live, visible at seq=1."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    t1545 = datetime(2026, 9, 15, 15, 45, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        # seq=1: meeting transcript with future available_at=15:45 + ephemeral doc at 13:00
        _publish(
            conn,
            company_id=wid,
            cmd_id="fut-1",
            actor_id="actor:kenji",
            observed_seq=0,
            occurred_at=t1300,
            expected_versions={"transcript:1500": 0, "doc:ephemeral": 0},
            writes=(
                EntityWrite(
                    "transcript:1500",
                    "transcript",
                    "15:00 Review Transcript",
                    "Decision made at 15:30",
                    (INTERNAL_TOKEN_ID,),
                    t1545,
                ),
                EntityWrite(
                    "doc:ephemeral",
                    "document",
                    "Ephemeral",
                    "Soon deleted",
                    (INTERNAL_TOKEN_ID,),
                    t1300,
                ),
            ),
        )
        # seq=2: logically delete doc:ephemeral at 14:00
        _publish(
            conn,
            company_id=wid,
            cmd_id="del-2",
            actor_id="actor:maya",
            observed_seq=1,
            occurred_at=t1400,
            expected_versions={"doc:ephemeral": 1},
            writes=(
                EntityWrite(
                    "doc:ephemeral",
                    "document",
                    "Ephemeral",
                    "",
                    (INTERNAL_TOKEN_ID,),
                    t1400,
                    is_deleted=True,
                ),
            ),
        )

        # At (seq=2, 14:30): future transcript AND deleted doc are BOTH invisible
        env_1430 = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1430
        )
        assert env_1430.records == ()
        for hidden_id in ("transcript:1500", "doc:ephemeral"):
            with pytest.raises(AccessDeniedError) as exc:
                read_entity_as(
                    conn,
                    company_id=wid,
                    principal_id="actor:maya",
                    entity_id=hidden_id,
                    snapshot_seq=2,
                    as_of=t1430,
                )
            assert str(exc.value) == NEUTRAL_UNAVAILABLE_MESSAGE

        # At (seq=2, 15:45): transcript becomes visible while deleted doc stays invisible
        env_1545 = observe(
            conn, company_id=wid, principal_id="actor:maya", snapshot_seq=2, as_of=t1545
        )
        assert [r.entity_id for r in env_1545.records] == ["transcript:1500"]

        # Historical slice (seq=1, 13:30): pre-deletion doc:ephemeral v1 is still visible!
        env_hist = observe(
            conn,
            company_id=wid,
            principal_id="actor:maya",
            snapshot_seq=1,
            as_of=t1300 + timedelta(minutes=30),
        )
        assert [(r.entity_id, r.version) for r in env_hist.records] == [("doc:ephemeral", 1)]


@pytest.mark.pg_integration
def test_entity_types_truncation_memories_flag_and_pg_read_only_guarantee(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    """Cover entity_types (live+hist), truncated boundary, include_memories=False, and READ ONLY."""
    t1300 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t1400 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        _publish(
            conn,
            company_id=wid,
            cmd_id="mix-1",
            actor_id="actor:maya",
            observed_seq=0,
            occurred_at=t1300,
            expected_versions={"doc:1": 0, "email:1": 0, "email:2": 0},
            writes=(
                EntityWrite("doc:1", "document", "D1", "doc", (INTERNAL_TOKEN_ID,), t1300),
                EntityWrite("email:1", "email", "E1", "mail1", (INTERNAL_TOKEN_ID,), t1300),
                EntityWrite("email:2", "email", "E2", "mail2", (INTERNAL_TOKEN_ID,), t1300),
            ),
        )
        _publish(
            conn,
            company_id=wid,
            cmd_id="mix-2",
            actor_id="actor:daniel",
            observed_seq=1,
            occurred_at=t1400,
            expected_versions={"doc:2": 0},
            writes=(EntityWrite("doc:2", "document", "D2", "doc2", (INTERNAL_TOKEN_ID,), t1400),),
        )
        with conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO actor_memories (
                    memory_id, company_id, actor_id, memory_kind, content_text,
                    observed_seq, observed_at, source_entity_refs
                ) VALUES (%s, %s, 'actor:maya', 'belief', 'Memo', 1, %s, '{}')
                """,
                (uuid.uuid4(), wid, t1300),
            )

        # Engine-enforced pure read-only proof: PG rejects any write inside READ ONLY txn!
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute("SET LOCAL TRANSACTION READ ONLY")

            # Live path entity_types filter + exact limit (truncated=False) vs limit-1 (True)
            live_emails_exact = observe(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=t1430,
                entity_types=("email",),
                limit=2,
                include_memories=False,
            )
            assert [r.entity_id for r in live_emails_exact.records] == ["email:1", "email:2"]
            assert live_emails_exact.truncated is False
            assert live_emails_exact.memories == ()

            live_emails_trunc = observe(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=2,
                as_of=t1430,
                entity_types=("email",),
                limit=1,
            )
            assert len(live_emails_trunc.records) == 1
            assert live_emails_trunc.truncated is True
            assert len(live_emails_trunc.memories) == 1

            # Historical path entity_types filter (seq=1 < 2)
            hist_docs = observe(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=1,
                as_of=t1430,
                entity_types=("document",),
            )
            assert [r.entity_id for r in hist_docs.records] == ["doc:1"]

            # Point read also works inside READ ONLY transaction
            rec = read_entity_as(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="email:1",
                snapshot_seq=2,
                as_of=t1430,
            )
            assert rec.title == "E1"


@pytest.mark.pg_integration
def test_observe_and_read_entity_as_error_and_fail_closed_branches(
    db_cfg: DatabaseConfig,
    meridian_company_factory: CompanyFactory,
) -> None:
    t1430 = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    missing_company = uuid.uuid4()

    def _broken_auth(*_args: Any, **_kwargs: Any) -> tuple[int, ...]:
        raise RuntimeError("Auth backend down: secret=$145,000")

    with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        wid, _ = meridian_company_factory(conn)

        # Missing company raises neutral AccessDeniedError on both observe() and read_entity_as()
        with pytest.raises(AccessDeniedError) as e_obs:
            observe(
                conn,
                company_id=missing_company,
                principal_id="actor:maya",
                snapshot_seq=0,
                as_of=t1430,
            )
        assert str(e_obs.value) == NEUTRAL_UNAVAILABLE_MESSAGE

        with pytest.raises(AccessDeniedError) as e_read:
            read_entity_as(
                conn,
                company_id=missing_company,
                principal_id="actor:maya",
                entity_id="doc:x",
                snapshot_seq=0,
                as_of=t1430,
            )
        assert str(e_read.value) == NEUTRAL_UNAVAILABLE_MESSAGE

        # Mismatched isolated BranchScope raises UnsupportedBranchError fail-closed on both
        scope = BranchScope(uuid.uuid4(), 0, branch_id="rollout-9")
        with pytest.raises(UnsupportedBranchError):
            observe(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=0,
                as_of=t1430,
                branch=scope,
            )
        with pytest.raises(UnsupportedBranchError):
            read_entity_as(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="doc:x",
                snapshot_seq=0,
                as_of=t1430,
                branch=scope,
            )

        # Fail-Closed on auth exception for BOTH observe() and read_entity_as()
        with pytest.raises(AuthorizationUnavailableError) as a1:
            observe(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                snapshot_seq=0,
                as_of=t1430,
                _token_resolver=_broken_auth,
            )
        assert str(a1.value) == NEUTRAL_UNAVAILABLE_MESSAGE
        assert "145,000" not in str(a1.value)

        with pytest.raises(AuthorizationUnavailableError) as a2:
            read_entity_as(
                conn,
                company_id=wid,
                principal_id="actor:maya",
                entity_id="doc:x",
                snapshot_seq=0,
                as_of=t1430,
                _token_resolver=_broken_auth,
            )
        assert str(a2.value) == NEUTRAL_UNAVAILABLE_MESSAGE
        assert "145,000" not in str(a2.value)
