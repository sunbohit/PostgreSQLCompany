"""Add partial expression index for case-insensitive path & recipient lookup (TC-08).

Revision ID: 0004_tool_compile_indexes
Revises: 0003_bitemporal_frontier_indexes
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op

revision = "0004_tool_compile_indexes"
down_revision = "0003_bitemporal_frontier_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    CREATE INDEX idx_ev_live_lower_path
        ON entity_versions (company_id, lower(metadata_json->>'path'))
        WHERE superseded_seq IS NULL
          AND is_deleted = FALSE
          AND (metadata_json ? 'path')
    """)
    op.execute("""
    CREATE INDEX idx_actors_lower_display_name
        ON actors (company_id, lower(display_name))
        WHERE is_active = TRUE
    """)
    op.execute("""
    CREATE INDEX idx_org_groups_lower_display_name
        ON org_groups (company_id, lower(display_name))
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_org_groups_lower_display_name")
    op.execute("DROP INDEX IF EXISTS idx_actors_lower_display_name")
    op.execute("DROP INDEX IF EXISTS idx_ev_live_lower_path")
