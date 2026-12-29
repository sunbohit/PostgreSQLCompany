"""Add O(log N) bitemporal frontier indexes & actor_memories.invalidated_at_time (TC-07).

Revision ID: 0003_bitemporal_frontier_indexes
Revises: 0002_hardening
Create Date: 2026-12-29
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0003_bitemporal_frontier_indexes"
down_revision: str | Sequence[str] | None = "0002_hardening"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Partial/leading B-tree indexes so fetch_company_frontier_state() probes 1 leaf page
    #    in O(log N) instead of scanning all entity_versions or group_memberships of a company.
    op.execute("""
    CREATE INDEX idx_ev_superseded_avail
        ON entity_versions (company_id, superseded_available_at DESC)
        WHERE superseded_available_at IS NOT NULL
    """)
    op.execute("""
    CREATE INDEX idx_gm_avail
        ON group_memberships (company_id, available_at DESC)
    """)
    op.execute("""
    CREATE INDEX idx_gm_superseded_avail
        ON group_memberships (company_id, superseded_available_at DESC)
        WHERE superseded_available_at IS NOT NULL
    """)

    # 2. Align Layer-3 memory invalidation with bitemporal (snapshot_seq, as_of) slices.
    op.execute("""
    ALTER TABLE actor_memories
        ADD COLUMN invalidated_at_time TIMESTAMPTZ
    """)


def downgrade() -> None:
    op.execute("ALTER TABLE actor_memories DROP COLUMN IF EXISTS invalidated_at_time")
    op.execute("DROP INDEX IF EXISTS idx_gm_superseded_avail")
    op.execute("DROP INDEX IF EXISTS idx_gm_avail")
    op.execute("DROP INDEX IF EXISTS idx_ev_superseded_avail")
