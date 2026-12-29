"""Add bitemporal incoming-edge index on entity_edges for historical WITH RECURSIVE (TC-20).

Revision ID: 0008_edge_bitemporal_index
Revises: 0007_retrieval_indexes
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op

revision = "0008_edge_bitemporal_index"
down_revision = "0007_retrieval_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Unfiltered bitemporal index on incoming edges (dst_entity_id -> src_entity_id) so
    # historical WITH RECURSIVE org-tree and project-graph traversals hit an Index Scan
    # even when edges have since been superseded (superseded_seq IS NOT NULL).
    op.execute("""
    CREATE INDEX idx_edges_dst_bitemporal
        ON entity_edges (company_id, dst_entity_id, edge_kind, commit_seq, available_at)
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_edges_dst_bitemporal")
