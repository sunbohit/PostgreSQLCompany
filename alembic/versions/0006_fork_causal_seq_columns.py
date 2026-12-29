"""Add causal commit_seq tracking columns to resource_reservations & sim_event_queue (TC-17).

Eliminates domain-metadata heuristics during historical ``fork_company()`` by giving the
universal kernel exact causal creation/cancellation/completion sequence numbers on
``resource_reservations`` and ``sim_event_queue``.

Revision ID: 0006_fork_causal_seq_columns
Revises: 0005_unique_live_path_index
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op

revision = "0006_fork_causal_seq_columns"
down_revision = "0005_unique_live_path_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    ALTER TABLE resource_reservations
        ADD COLUMN created_commit_seq BIGINT NOT NULL DEFAULT 0,
        ADD COLUMN cancelled_commit_seq BIGINT,
        ADD CONSTRAINT chk_res_cancelled_after_created
            CHECK (cancelled_commit_seq IS NULL OR cancelled_commit_seq >= created_commit_seq)
    """)
    op.execute("""
    ALTER TABLE sim_event_queue
        ADD COLUMN created_commit_seq BIGINT NOT NULL DEFAULT 0,
        ADD COLUMN completed_commit_seq BIGINT,
        ADD CONSTRAINT chk_seq_completed_after_created
            CHECK (completed_commit_seq IS NULL OR completed_commit_seq >= created_commit_seq)
    """)


def downgrade() -> None:
    op.execute("""
    ALTER TABLE sim_event_queue
        DROP CONSTRAINT IF EXISTS chk_seq_completed_after_created,
        DROP COLUMN IF EXISTS completed_commit_seq,
        DROP COLUMN IF EXISTS created_commit_seq
    """)
    op.execute("""
    ALTER TABLE resource_reservations
        DROP CONSTRAINT IF EXISTS chk_res_cancelled_after_created,
        DROP COLUMN IF EXISTS cancelled_commit_seq,
        DROP COLUMN IF EXISTS created_commit_seq
    """)
