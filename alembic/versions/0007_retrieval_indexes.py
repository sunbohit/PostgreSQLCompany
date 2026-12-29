"""Add compact partial pending-embed and bitemporal retrieval indexes on search_chunks (TC-19).

Revision ID: 0007_retrieval_indexes
Revises: 0006_fork_causal_seq_columns
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op

revision = "0007_retrieval_indexes"
down_revision = "0006_fork_causal_seq_columns"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Compact partial B-tree index for O(log N) embed_worker watermark & pending chunk discovery.
    # Shrinks to near-zero bytes once a company's embeddings have caught up.
    op.execute("""
    CREATE INDEX idx_chunks_pending_embed
        ON search_chunks (company_id, commit_seq, chunk_id)
        WHERE embedding IS NULL
    """)

    # Bitemporal slice index for historical search_chunks vector/count probes without seq scans.
    op.execute("""
    CREATE INDEX idx_chunks_company_bitemp
        ON search_chunks (company_id, commit_seq, available_at)
    """)


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_chunks_company_bitemp")
    op.execute("DROP INDEX IF EXISTS idx_chunks_pending_embed")
