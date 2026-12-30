"""Internal write helpers for immutable ``control_interventions`` and company config patches.

Intentionally EXCLUDED from ``_STORE_READONLY_MODULES`` in ``scripts/check_architecture.py``
so ``operations/`` can NEVER bypass ``kernel.commit.commit_command()`` (``R4-OPS-VIA-KERNEL``).
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from pgcompany.contracts.kernel import ControlInterventionWrite


def insert_control_intervention_row(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    observed_seq: int,
    commit_seq: int,
    at_sim_time: datetime,
    write: ControlInterventionWrite,
) -> None:
    """Append one immutable audit row to ``control_interventions`` with exact ``commit_seq``."""
    persisted_change = dict(write.change)
    persisted_change["commit_seq"] = commit_seq
    cur.execute(
        """
        INSERT INTO control_interventions (
            intervention_id, company_id, operator_or_rule, lifecycle_phase,
            observed_seq, at_sim_time, reason, target_refs,
            change_json, expected_effect
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            write.intervention_id,
            company_id,
            write.operator_or_rule,
            write.lifecycle_phase,
            observed_seq,
            at_sim_time,
            write.reason,
            list(write.target_refs),
            Jsonb(persisted_change),
            write.expected_effect,
        ),
    )


def merge_company_config_json(
    cur: psycopg.Cursor[Any],
    *,
    company_id: UUID,
    worker_epoch: int,
    config_patch: Mapping[str, Any],
) -> None:
    """Atomically merge ``config_patch`` into ``companies.config_json`` under fencing epoch."""
    if not config_patch:
        return
    cur.execute(
        """
        UPDATE companies
           SET config_json = COALESCE(config_json, '{}'::jsonb) || %s::jsonb,
               updated_at = now()
         WHERE company_id = %s
           AND current_epoch = %s
        """,
        (Jsonb(dict(config_patch)), company_id, worker_epoch),
    )


__all__ = ["insert_control_intervention_row", "merge_company_config_json"]
