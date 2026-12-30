"""Add unified per-company ``next_event_seq`` and partial pending index on ``sim_event_queue``.

Guarantees:
1. ``companies.next_event_seq`` coordinates monotonic ``reserved_seq`` allocation across BOTH
   ``kernel.commit_command`` scheduled completions and ``DiscreteEventScheduler.enqueue_event()``
   with zero collisions across restarts or forks.
2. ``idx_sim_event_queue_pending`` makes polling the earliest due timestamp ``O(log N)`` even
   after millions of historical ``done`` events accumulate over long-horizon simulations.

Revision ID: 0009_sim_queue_seq_and_index
Revises: 0008_edge_bitemporal_index
Create Date: 2026-12-30
"""

from __future__ import annotations

from alembic import op

revision = "0009_sim_queue_seq_and_index"
down_revision = "0008_edge_bitemporal_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    ALTER TABLE companies
        ADD COLUMN next_event_seq BIGINT NOT NULL DEFAULT 0
            CHECK (next_event_seq >= 0)
    """)
    op.execute("""
    CREATE INDEX idx_sim_event_queue_pending
        ON sim_event_queue (company_id, scheduled_time ASC, phase ASC, reserved_seq ASC)
        WHERE status IN ('pending', 'in_flight')
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_sim_event_queue_pending")
    op.execute("ALTER TABLE companies DROP COLUMN IF EXISTS next_event_seq")
