"""Upgrade idx_ev_live_lower_path to a scoped UNIQUE partial expression index (TC-08 hardening).

Enforces case-insensitive path uniqueness per ``(company_id, COALESCE(parent_entity_id, ''))`` at
the PostgreSQL B-tree level so concurrent two-phase ``execute_tool`` writers cannot create
colliding paths across different ``entity_id``s, while allowing identical paths in distinct spaces.

Revision ID: 0005_unique_live_path_index
Revises: 0004_tool_compile_indexes
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op

revision = "0005_unique_live_path_index"
down_revision = "0004_tool_compile_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_ev_live_lower_path")
    op.execute("""
    CREATE UNIQUE INDEX idx_ev_live_lower_path
        ON entity_versions (
            company_id,
            COALESCE(parent_entity_id, ''),
            lower(metadata_json->>'path')
        )
        WHERE superseded_seq IS NULL
          AND is_deleted = FALSE
          AND (metadata_json ? 'path')
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_ev_live_lower_path")
    op.execute("""
    CREATE INDEX idx_ev_live_lower_path
        ON entity_versions (company_id, lower(metadata_json->>'path'))
        WHERE superseded_seq IS NULL
          AND is_deleted = FALSE
          AND (metadata_json ? 'path')
    """)
