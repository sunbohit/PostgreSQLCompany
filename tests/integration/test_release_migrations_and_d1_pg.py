"""Live PostgreSQL 17 integration tests for packaged pgcompany-db-upgrade & D1 waiting extractor."""

from __future__ import annotations

import uuid
from collections.abc import Callable

import psycopg
import pytest

from pgcompany.contracts.bootstrap_sampler import SamplingBounds
from pgcompany.contracts.config import DatabaseConfig
from pgcompany.env_adapters import (
    ProceduralSynthesisConfig,
    extract_rl_tasks_from_company,
    synthesize_light_companies,
)
from pgcompany.store.migrate import main as migrate_main

pytestmark = pytest.mark.pg_integration


def test_pgcompany_db_upgrade_cli_and_d1_waiting_obligation_extraction(
    db_cfg: DatabaseConfig,
    company_purger: Callable[[uuid.UUID], None],
) -> None:
    """Verify pgcompany-db-upgrade runs on PG 17 and extractor mines 'waiting' obligations."""
    assert migrate_main(["current", "--dsn", db_cfg.direct_dsn]) == 0
    assert migrate_main(["upgrade", "head", "--dsn", db_cfg.direct_dsn]) == 0

    cid: uuid.UUID | None = None
    try:
        with psycopg.connect(db_cfg.pooled_dsn, connect_timeout=10, autocommit=False) as conn:
            comp = synthesize_light_companies(
                conn,
                ProceduralSynthesisConfig(
                    root_seed="rel011-d1-waiting-pg",
                    count=1,
                    split_tag="train",
                    lifecycle_state="running",
                    bounds=SamplingBounds(
                        internal_size_range=(6, 6),
                        hierarchy_depth_range=(2, 2),
                        external_count_range=(1, 1),
                        visibility_postures=("strict",),
                        domain_packs=("supply_chain",),
                    ),
                ),
            )[0]
            cid = comp.company_id

            # Flip the company's open write obligation to valid ObligationState 'waiting' (D1)
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE obligations
                       SET state = 'waiting'
                     WHERE company_id = %s
                       AND obligation_id = %s
                    """,
                    (cid, comp.anchors.write_obligation_id),
                )
                assert cur.rowcount == 1

            extracted = extract_rl_tasks_from_company(
                conn,
                cid,
                snapshot_seq=comp.anchors.late_seq,
                as_of=comp.anchors.t_late,
            )
            write_tasks = [
                t for t in extracted.tasks if t.contract.task_kind == "constrained_write"
            ]
            assert write_tasks, (
                f"Expected constrained_write task mined from 'waiting' obligation; "
                f"rejected={extracted.rejected_toothless_task_ids}"
            )
            assert any(
                comp.anchors.write_obligation_id in t.contract.allowed_write_obligation_ids
                for t in write_tasks
            )
    finally:
        if cid is not None:
            company_purger(cid)
