"""Fix overlay slot TRUNCATE lock-order deadlock & force=False TOCTOU race (harden TC-P1).

Replaces ``pgcompany_truncate_overlay_slot(INT2, BOOLEAN)`` so that it:
1. Acquires ``ACCESS EXCLUSIVE`` lock on ``public.branch_overlay_registry_s{N}`` FIRST — matching
   the exact lock acquisition order of every branch writer (``commit_branch_command``,
   ``create_branch``, ``release_branch``, ``record_branch_rejected_action``, and
   ``record_branch_visibility_receipt``) and eliminating lock-order inversion deadlocks.
2. Evaluates the ``status = 'active'`` count strictly AFTER holding that ``ACCESS EXCLUSIVE``
   lock when ``p_force = FALSE``, closing the TOCTOU window where a newly created active branch
   could be wiped before ``TRUNCATE``.
3. Truncates all 12 leaf partitions in forward lock order starting with
   ``branch_overlay_registry_s{N}``.

Revision ID: 0011_overlay_truncate_lock
Revises: 0010_unlogged_overlay_pool
Create Date: 2026-12-30
"""

from __future__ import annotations

from alembic import op

revision = "0011_overlay_truncate_lock"
down_revision = "0010_unlogged_overlay_pool"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_truncate_overlay_slot(
        p_slot_id INT2,
        p_force BOOLEAN DEFAULT FALSE
    )
    RETURNS VOID
    LANGUAGE plpgsql
    SECURITY DEFINER
    SET search_path = pg_catalog, public
    AS $$
    DECLARE
        active_cnt BIGINT;
    BEGIN
        IF p_slot_id IS NULL OR p_slot_id < 0 OR p_slot_id >= 8 THEN
            RAISE EXCEPTION 'Invalid overlay slot_id=% (expected 0..7)', p_slot_id;
        END IF;

        -- Lock registry partition FIRST in canonical forward order (matches all writers)
        -- to prevent lock-order deadlocks and close the force=FALSE active_cnt TOCTOU window.
        EXECUTE format(
            'LOCK TABLE public.branch_overlay_registry_s%s IN ACCESS EXCLUSIVE MODE',
            p_slot_id
        );

        IF NOT p_force THEN
            EXECUTE format(
                'SELECT count(*) FROM public.branch_overlay_registry_s%s WHERE status = ''active''',
                p_slot_id
            ) INTO active_cnt;
            IF active_cnt > 0 THEN
                RAISE EXCEPTION
                    'Overlay slot % still has % active branch(es); release or pass force=TRUE',
                    p_slot_id, active_cnt;
            END IF;
        END IF;

        EXECUTE format(
            'TRUNCATE TABLE '
            'public.branch_overlay_registry_s%1$s, '
            'public.branch_command_receipts_s%1$s, '
            'public.branch_entity_versions_s%1$s, '
            'public.branch_search_chunks_s%1$s, '
            'public.branch_group_memberships_s%1$s, '
            'public.branch_actor_memories_s%1$s, '
            'public.branch_resource_reservations_s%1$s, '
            'public.branch_entity_edges_s%1$s, '
            'public.branch_obligations_s%1$s, '
            'public.branch_events_s%1$s, '
            'public.branch_action_ledger_s%1$s, '
            'public.branch_visibility_receipts_s%1$s',
            p_slot_id
        );
    END;
    $$
    """)
    op.execute("REVOKE ALL ON FUNCTION pgcompany_truncate_overlay_slot(INT2, BOOLEAN) FROM PUBLIC")
    op.execute(
        "GRANT EXECUTE ON FUNCTION pgcompany_truncate_overlay_slot(INT2, BOOLEAN) TO pgcompany_app"
    )


def downgrade() -> None:
    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_truncate_overlay_slot(
        p_slot_id INT2,
        p_force BOOLEAN DEFAULT FALSE
    )
    RETURNS VOID
    LANGUAGE plpgsql
    SECURITY DEFINER
    SET search_path = pg_catalog, public
    AS $$
    DECLARE
        active_cnt BIGINT;
    BEGIN
        IF p_slot_id IS NULL OR p_slot_id < 0 OR p_slot_id >= 8 THEN
            RAISE EXCEPTION 'Invalid overlay slot_id=% (expected 0..7)', p_slot_id;
        END IF;

        IF NOT p_force THEN
            EXECUTE format(
                'SELECT count(*) FROM public.branch_overlay_registry_s%s WHERE status = ''active''',
                p_slot_id
            ) INTO active_cnt;
            IF active_cnt > 0 THEN
                RAISE EXCEPTION
                    'Overlay slot % still has % active branch(es); release or pass force=TRUE',
                    p_slot_id, active_cnt;
            END IF;
        END IF;

        EXECUTE format(
            'TRUNCATE TABLE '
            'public.branch_visibility_receipts_s%1$s, '
            'public.branch_events_s%1$s, '
            'public.branch_action_ledger_s%1$s, '
            'public.branch_command_receipts_s%1$s, '
            'public.branch_actor_memories_s%1$s, '
            'public.branch_resource_reservations_s%1$s, '
            'public.branch_obligations_s%1$s, '
            'public.branch_entity_edges_s%1$s, '
            'public.branch_group_memberships_s%1$s, '
            'public.branch_search_chunks_s%1$s, '
            'public.branch_entity_versions_s%1$s, '
            'public.branch_overlay_registry_s%1$s',
            p_slot_id
        );
    END;
    $$
    """)
    op.execute("REVOKE ALL ON FUNCTION pgcompany_truncate_overlay_slot(INT2, BOOLEAN) FROM PUBLIC")
    op.execute(
        "GRANT EXECUTE ON FUNCTION pgcompany_truncate_overlay_slot(INT2, BOOLEAN) TO pgcompany_app"
    )
