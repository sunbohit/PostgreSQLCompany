"""Live PostgreSQL 17 integration tests for TC-05 schema, triggers, and CAS dedup."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
from psycopg import errors as pg_errors

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.store.cas import LocalCASStore, compute_sha256
from pgcompany.store.pool import create_sync_pool, ensure_daily_partitions

EXPECTED_CORE_TABLES: frozenset[str] = frozenset(
    {
        "companies",
        "actors",
        "org_groups",
        "group_memberships",
        "acl_token_dict",
        "principal_token_sets",
        "entity_versions",
        "events",
        "command_receipts",
        "visibility_receipts",
        "outbox",
        "resource_reservations",
        "sim_event_queue",
        "obligations",
        "entity_edges",
        "actor_memories",
        "control_interventions",
        "action_ledger",
        "capacity_reservations",
        "search_chunks",
        "company_index_watermarks",
        "query_embedding_cache",
        "jobs",
        "task_cases",
        "blob_objects",
        "parsed_artifact_cache",
        "company_snapshots",
        "llm_usage_buckets",
    }
)


def _db_config() -> DatabaseConfig:
    defaults = DatabaseConfig()
    return DatabaseConfig(
        direct_dsn=os.environ.get("PGCOMPANY_TEST_DIRECT_DSN", defaults.direct_dsn),
        pooled_dsn=os.environ.get("PGCOMPANY_TEST_POOLED_DSN", defaults.pooled_dsn),
    )


def _seed_company(cur: psycopg.Cursor[tuple[object, ...]], company_id: uuid.UUID) -> None:
    now = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    cur.execute(
        """
        INSERT INTO companies (
            company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
            sim_clock, horizon_end, schema_version, policy_version, config_json
        ) VALUES (%s, 'Northstar Advisory', 'knowledge_collab', '0.1.0', 'running',
                  %s, %s, 'v1', 'v1', '{}'::jsonb)
        """,
        (company_id, now, now + timedelta(days=7)),
    )


@pytest.mark.pg_integration
def test_all_28_core_tables_and_bm25_hnsw_indexes_present() -> None:
    cfg = _db_config()
    with psycopg.connect(cfg.direct_dsn, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT relname FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p')
            """
        )
        present = {row[0] for row in cur.fetchall()}
        missing = EXPECTED_CORE_TABLES - present
        assert not missing, f"Missing migrated core tables: {sorted(missing)}"

        cur.execute(
            "SELECT indexname FROM pg_indexes "
            "WHERE schemaname = 'public' AND tablename = 'search_chunks'"
        )
        sc_indexes = {row[0] for row in cur.fetchall()}
        assert "idx_chunks_bm25" in sc_indexes
        assert "idx_chunks_live_hnsw" in sc_indexes

        # Daily partition helper must work even via least-privilege pooled app role (0002)
        with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as app_conn:
            ensure_daily_partitions(app_conn, date(2027, 1, 15))
            with app_conn.cursor() as app_cur:
                app_cur.execute("SELECT to_regclass('public.outbox_2027_01_15')")
                row = app_cur.fetchone()
                assert row is not None and row[0] == "outbox_2027_01_15"
                # Verify app role can DML-insert into the newly provisioned partition
                app_cur.execute(
                    """
                    INSERT INTO outbox (
                        company_id, commit_seq, topic, dedup_key, payload_json, created_at
                    )
                    VALUES (
                        %s, 1, 'test', 'dedup-2027-01-15', '{}'::jsonb, '2027-01-15T12:00:00Z'
                    )
                    """,
                    (uuid.uuid4(),),
                )
            app_conn.rollback()


@pytest.mark.pg_integration
def test_immutability_and_monotonicity_triggers_enforce_company_contract() -> None:
    cfg = _db_config()
    company_id = uuid.uuid4()
    t1 = datetime(2026, 9, 15, 13, 0, tzinfo=UTC)
    t2 = datetime(2026, 9, 15, 14, 0, tzinfo=UTC)
    t_past = datetime(2026, 9, 15, 12, 0, tzinfo=UTC)
    h1 = compute_sha256(b"v1-body")
    h2 = compute_sha256(b"v2-body")

    with psycopg.connect(cfg.pooled_dsn, connect_timeout=5, autocommit=False) as conn:
        with conn.cursor() as cur:
            _seed_company(cur, company_id)

            # 1. events immutability: UPDATE and DELETE must be hard-rejected
            cur.execute(
                """
                INSERT INTO events (
                    company_id, commit_seq, event_ordinal, event_type, command_id,
                    actor_id, observed_seq, origin_kind, payload_json, occurred_at
                ) VALUES (
                    %s, 1, 0, 'doc_published', 'cmd-1',
                    'actor:maya', 0, 'actor', '{}'::jsonb, %s
                )
                """,
                (company_id, t1),
            )
            cur.execute("SAVEPOINT sp_ev_upd")
            with pytest.raises(pg_errors.RaiseException, match="immutable"):
                cur.execute(
                    "UPDATE events SET event_type = 'tampered' "
                    "WHERE company_id = %s AND commit_seq = 1",
                    (company_id,),
                )
            cur.execute("ROLLBACK TO SAVEPOINT sp_ev_upd")

            cur.execute("SAVEPOINT sp_ev_del")
            with pytest.raises(pg_errors.RaiseException, match="immutable"):
                cur.execute(
                    "DELETE FROM events WHERE company_id = %s AND commit_seq = 1",
                    (company_id,),
                )
            cur.execute("ROLLBACK TO SAVEPOINT sp_ev_del")

            # 2. control_interventions immutability: DELETE must be hard-rejected
            iv_id = uuid.uuid4()
            cur.execute(
                """
                INSERT INTO control_interventions (
                    intervention_id, company_id, operator_or_rule, lifecycle_phase,
                    observed_seq, at_sim_time, reason, change_json, expected_effect
                ) VALUES (%s, %s, 'op:audit', 'running', 1, %s, 'test', '{}'::jsonb, 'none')
                """,
                (iv_id, company_id, t1),
            )
            cur.execute("SAVEPOINT sp_iv_del")
            with pytest.raises(pg_errors.RaiseException, match="immutable"):
                cur.execute(
                    "DELETE FROM control_interventions WHERE intervention_id = %s",
                    (iv_id,),
                )
            cur.execute("ROLLBACK TO SAVEPOINT sp_iv_del")

            # 3. entity_versions immutability & available_at monotonicity
            cur.execute(
                """
                INSERT INTO entity_versions (
                    company_id, entity_id, version, entity_type, commit_seq,
                    occurred_at, available_at, acl_tokens, origin_kind,
                    actor_id, actor_kind, title, body_text, content_sha256, command_id
                ) VALUES (%s, 'doc:meridian_plan', 1, 'document', 1,
                          %s, %s, ARRAY[1, 2]::int4[], 'actor',
                          'actor:maya', 'internal', 'Plan v1', '2026-09-24', %s, 'cmd-1')
                """,
                (company_id, t1, t1, h1),
            )

            # Mutating historical body_text must fail
            cur.execute("SAVEPOINT sp_ev_body")
            with pytest.raises(pg_errors.RaiseException, match="immutable"):
                cur.execute(
                    """
                    UPDATE entity_versions
                       SET body_text = 'tampered', superseded_seq = 2, superseded_available_at = %s
                     WHERE company_id = %s AND entity_id = 'doc:meridian_plan' AND version = 1
                    """,
                    (t2, company_id),
                )
            cur.execute("ROLLBACK TO SAVEPOINT sp_ev_body")

            # Deleting historical version must fail
            cur.execute("SAVEPOINT sp_ev_ver_del")
            with pytest.raises(pg_errors.RaiseException, match="immutable"):
                cur.execute(
                    "DELETE FROM entity_versions "
                    "WHERE company_id = %s AND entity_id = 'doc:meridian_plan'",
                    (company_id,),
                )
            cur.execute("ROLLBACK TO SAVEPOINT sp_ev_ver_del")

            # Inserting v2 with available_at moving backwards must fail
            cur.execute("SAVEPOINT sp_ev_mono")
            with pytest.raises(pg_errors.RaiseException, match="monotonic"):
                cur.execute(
                    """
                    INSERT INTO entity_versions (
                        company_id, entity_id, version, entity_type, commit_seq,
                        occurred_at, available_at, acl_tokens, origin_kind,
                        actor_id, actor_kind, title, body_text, content_sha256, command_id
                    ) VALUES (%s, 'doc:meridian_plan', 2, 'document', 2,
                              %s, %s, ARRAY[1, 2]::int4[], 'actor',
                              'actor:maya', 'internal', 'Plan v2', '2026-09-28', %s, 'cmd-2')
                    """,
                    (company_id, t2, t_past, h2),
                )
            cur.execute("ROLLBACK TO SAVEPOINT sp_ev_mono")

            # Valid v2 insert + one-time superseded backfill must succeed, second backfill must fail
            cur.execute(
                """
                INSERT INTO entity_versions (
                    company_id, entity_id, version, entity_type, commit_seq,
                    occurred_at, available_at, acl_tokens, origin_kind,
                    actor_id, actor_kind, title, body_text, content_sha256, command_id
                ) VALUES (%s, 'doc:meridian_plan', 2, 'document', 2,
                          %s, %s, ARRAY[1, 2]::int4[], 'actor',
                          'actor:maya', 'internal', 'Plan v2', '2026-09-28', %s, 'cmd-2')
                """,
                (company_id, t2, t2, h2),
            )
            cur.execute(
                """
                UPDATE entity_versions
                   SET superseded_seq = 2, superseded_available_at = %s
                 WHERE company_id = %s AND entity_id = 'doc:meridian_plan' AND version = 1
                """,
                (t2, company_id),
            )
            cur.execute("SAVEPOINT sp_ev_double_sup")
            with pytest.raises(pg_errors.RaiseException, match="only be backfilled once"):
                cur.execute(
                    """
                    UPDATE entity_versions
                       SET superseded_seq = 3, superseded_available_at = %s
                     WHERE company_id = %s AND entity_id = 'doc:meridian_plan' AND version = 1
                    """,
                    (t2 + timedelta(minutes=10), company_id),
                )
            cur.execute("ROLLBACK TO SAVEPOINT sp_ev_double_sup")

            # 4. task_cases approval fingerprint unconditionally clears on content mutation
            #    even if the same UPDATE attempts to supply a forged new approval_sha256!
            suite_id = uuid.uuid4()
            h_forged = compute_sha256(b"forged-approval")
            cur.execute(
                """
                INSERT INTO task_cases (
                    suite_id, case_index, company_id, input_sha256, stage,
                    bundle_json, contract_json, approval_sha256
                ) VALUES (%s, 0, %s, %s, 'verified',
                          '{"v": 1}'::jsonb, '{"q": "T1"}'::jsonb, %s)
                """,
                (suite_id, company_id, h1, h2),
            )
            cur.execute(
                """
                UPDATE task_cases
                   SET bundle_json = '{"v": 2}'::jsonb,
                       approval_sha256 = %s
                 WHERE suite_id = %s AND case_index = 0
                RETURNING approval_sha256
                """,
                (h_forged, suite_id),
            )
            assert cur.fetchone() == (None,)

        conn.rollback()


@pytest.mark.pg_integration
def test_cas_dedup_100kb_stores_single_file_and_increments_ref_count(tmp_path: Path) -> None:
    cfg = _db_config()
    cas = LocalCASStore(tmp_path / "cas")
    payload = b"Northstar-Attachment-Binary-" * 4_000  # 112 KB (> 100 KB)
    assert len(payload) > 100_000

    with create_sync_pool(cfg, use_direct=False) as pool, pool.connection() as conn:
        first = cas.put_bytes(conn, payload, mime_type="application/pdf")
        second = cas.put_bytes(conn, payload, mime_type="application/pdf")

        assert first.binary_sha256 == second.binary_sha256
        assert first.existed_on_disk is False
        assert second.existed_on_disk is True
        assert first.ref_count == 1
        assert second.ref_count == 2
        assert cas.count_physical_blobs() == 1
        assert cas.get_bytes(first.binary_sha256) == payload

        conn.rollback()
