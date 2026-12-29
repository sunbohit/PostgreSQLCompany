"""Multi-version 5,000-row EXPLAIN (ANALYZE, BUFFERS) verification for TC-07 observe() paths."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import psycopg
import pytest

from pgcompany.contracts.config import DatabaseConfig
from pgcompany.store import readonly


@pytest.mark.pg_integration
def test_explain_analyze_all_production_observe_paths_zero_seq_scan(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verify FRONTIER_CHECK_SQL, LIVE_OBSERVE_SQL, and BITEMPORAL_OBSERVE_SQL on 5,000 rows.

    Uses 2,500 multi-version entities (v1 superseded + v2 live = 5,000 rows) plus 200
    group_memberships rows, then purges the entire synthetic company in ``finally``.
    """
    company_id = uuid.uuid4()
    t0 = datetime(2026, 9, 15, 10, 0, tzinfo=UTC)

    assert "DISTINCT ON" not in readonly.LIVE_OBSERVE_SQL.upper()
    assert "DISTINCT ON" not in readonly.BITEMPORAL_OBSERVE_SQL.upper()

    try:
        with (
            psycopg.connect(db_cfg.direct_dsn, connect_timeout=15, autocommit=True) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(
                """
                INSERT INTO companies (
                    company_id, org_name, domain_pack, domain_pack_ver, lifecycle_state,
                    current_epoch, current_commit_seq, sim_clock, horizon_end,
                    schema_version, policy_version, config_json
                ) VALUES (
                    %s, 'Explain Bench Org', 'knowledge_collab', '0.1.0', 'running',
                    1, 5000, %s, %s, 'v1', 'v1', '{}'::jsonb
                )
                """,
                (company_id, t0 + timedelta(hours=5), t0 + timedelta(days=7)),
            )

            # Seed 2,500 v1 rows (superseded at gs+2500) + 2,500 v2 live rows = 5,000 rows
            cur.execute(
                """
                INSERT INTO entity_versions (
                    company_id, entity_id, version, entity_type, commit_seq,
                    occurred_at, available_at, superseded_seq, superseded_available_at,
                    acl_tokens, origin_kind, actor_id, actor_kind,
                    title, body_text, content_sha256, command_id
                )
                SELECT
                    %s,
                    'doc:mv-' || gs,
                    1,
                    'document',
                    gs,
                    %s + (gs || ' seconds')::interval,
                    %s + (gs || ' seconds')::interval,
                    gs + 2500,
                    %s + ((gs + 2500) || ' seconds')::interval,
                    CASE WHEN gs <= 10 THEN ARRAY[7]::int4[] ELSE ARRAY[99]::int4[] END,
                    'seed',
                    'actor:priya',
                    'internal',
                    'Doc v1 ' || gs,
                    'Old body ' || gs,
                    md5('v1-' || gs) || md5('v1-' || gs),
                    'cmd-v1-' || gs
                  FROM generate_series(1, 2500) AS gs
                """,
                (company_id, t0, t0, t0),
            )
            cur.execute(
                """
                INSERT INTO entity_versions (
                    company_id, entity_id, version, entity_type, commit_seq,
                    occurred_at, available_at, acl_tokens, origin_kind,
                    actor_id, actor_kind, title, body_text, content_sha256, command_id
                )
                SELECT
                    %s,
                    'doc:mv-' || gs,
                    2,
                    'document',
                    gs + 2500,
                    %s + ((gs + 2500) || ' seconds')::interval,
                    %s + ((gs + 2500) || ' seconds')::interval,
                    CASE WHEN gs <= 10 THEN ARRAY[7]::int4[] ELSE ARRAY[99]::int4[] END,
                    'seed',
                    'actor:priya',
                    'internal',
                    'Doc v2 ' || gs,
                    'New body ' || gs,
                    md5('v2-' || gs) || md5('v2-' || gs),
                    'cmd-v2-' || gs
                  FROM generate_series(1, 2500) AS gs
                """,
                (company_id, t0, t0),
            )
            # Seed 200 group_memberships rows so frontier check exercises real group indexes
            cur.execute(
                """
                INSERT INTO group_memberships (
                    company_id, group_id, member_id, member_kind,
                    commit_seq, available_at, superseded_seq, superseded_available_at, is_active
                )
                SELECT
                    %s,
                    'channel:grp-' || mod(gs, 10),
                    'actor:u-' || gs,
                    'actor',
                    gs,
                    %s + (gs || ' seconds')::interval,
                    CASE WHEN gs <= 100 THEN gs + 500 ELSE NULL END,
                    CASE
                        WHEN gs <= 100 THEN %s + ((gs + 500) || ' seconds')::interval
                        ELSE NULL
                    END,
                    TRUE
                  FROM generate_series(1, 200) AS gs
                """,
                (company_id, t0, t0),
            )

            cur.execute("VACUUM ANALYZE entity_versions, group_memberships")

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
                     'idx_ev_superseded_avail',
                     'idx_gm_avail',
                     'idx_gm_superseded_avail',
                     'entity_versions_company_id_commit_seq_entity_id_key'
                 )
                """
            )
            child_to_parent = {str(r[0]): str(r[1]) for r in cur.fetchall()}

            as_of_live = t0 + timedelta(hours=4)

            # 1. Production FRONTIER_CHECK_SQL: O(log N) via frontier indexes, ZERO Seq Scan!
            cur.execute(
                "EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + readonly.FRONTIER_CHECK_SQL,
                (company_id, as_of_live, company_id, as_of_live, company_id, as_of_live),
            )
            frontier_plan = "\n".join(r[0] for r in cur.fetchall())
            frontier_parents = {
                parent for child, parent in child_to_parent.items() if child in frontier_plan
            }
            assert {
                "idx_ev_superseded_avail",
                "idx_gm_avail",
                "idx_gm_superseded_avail",
            } <= frontier_parents, (
                f"Expected all 3 frontier indexes in frontier plan:\n{frontier_plan}"
            )
            assert "Seq Scan" not in frontier_plan, (
                f"O(N) Seq Scan detected in FRONTIER_CHECK_SQL:\n{frontier_plan}"
            )

            # 2. Production LIVE_OBSERVE_SQL: hits idx_ev_live_acl_gin, ZERO Seq Scan!
            cur.execute(
                "EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + readonly.LIVE_OBSERVE_SQL,
                (company_id, as_of_live, [7], 50),
            )
            live_plan = "\n".join(r[0] for r in cur.fetchall())
            live_parents = {
                parent for child, parent in child_to_parent.items() if child in live_plan
            }
            assert any(p.startswith("idx_ev_live_") for p in live_parents), (
                f"Expected idx_ev_live_* in live plan:\n{live_plan}"
            )
            assert "Seq Scan" not in live_plan, f"Unexpected Seq Scan in live plan:\n{live_plan}"

            # 3. Production BITEMPORAL_OBSERVE_SQL: uses commit_seq/bitemporal index, ZERO Seq Scan!
            cur.execute(
                "EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) " + readonly.BITEMPORAL_OBSERVE_SQL,
                (company_id, 250, as_of_live, 250, as_of_live, [7], 50),
            )
            hist_plan = "\n".join(r[0] for r in cur.fetchall())
            hist_parents = {
                parent for child, parent in child_to_parent.items() if child in hist_plan
            }
            assert hist_parents & {
                "idx_ev_bitemporal",
                "entity_versions_company_id_commit_seq_entity_id_key",
            }, f"Expected bitemporal/commit_seq index in historical plan:\n{hist_plan}"
            assert "Seq Scan" not in hist_plan, f"Unexpected Seq Scan in hist plan:\n{hist_plan}"
    finally:
        company_purger(company_id)
