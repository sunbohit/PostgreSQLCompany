"""Pre-created pooled UNLOGGED Overlay slot tables for high-concurrency Path A rollouts (TC-P1).

Avoids per-rollout ``CREATE/DROP TABLE`` DDL (zero ``pg_class`` / ``pg_attribute`` catalog lock
contention) and skips WAL amplification by partitioning 12 overlay tables across 8 pre-created
``UNLOGGED`` list slots (``slot_id IN (0..7)``), with O(1) batch-level ``TRUNCATE`` recycling
exposed safely to least-privilege ``pgcompany_app`` via ``pgcompany_truncate_overlay_slot()``.

Revision ID: 0010_unlogged_overlay_pool
Revises: 0009_sim_queue_seq_and_index
Create Date: 2026-12-30
"""

from __future__ import annotations

from alembic import op

revision = "0010_unlogged_overlay_pool"
down_revision = "0009_sim_queue_seq_and_index"
branch_labels = None
depends_on = None

_SLOT_COUNT = 8
_OVERLAY_TABLES: tuple[str, ...] = (
    "branch_overlay_registry",
    "branch_entity_versions",
    "branch_search_chunks",
    "branch_group_memberships",
    "branch_entity_edges",
    "branch_obligations",
    "branch_resource_reservations",
    "branch_actor_memories",
    "branch_command_receipts",
    "branch_action_ledger",
    "branch_events",
    "branch_visibility_receipts",
)


def upgrade() -> None:
    # 1. Registry tracking active/released branches and per-branch monotonic commit_seq
    op.execute("""
    CREATE TABLE branch_overlay_registry (
        slot_id            INT2 NOT NULL,
        branch_id          TEXT NOT NULL,
        base_company_id    UUID NOT NULL,
        base_snapshot_seq  BIGINT NOT NULL CHECK (base_snapshot_seq >= 0),
        current_commit_seq BIGINT NOT NULL CHECK (current_commit_seq >= base_snapshot_seq),
        status             TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'released')),
        created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (slot_id, branch_id)
    ) PARTITION BY LIST (slot_id)
    """)

    # 2. Branch entity versions (updates, ACL changes & is_deleted=TRUE tombstones)
    op.execute("""
    CREATE TABLE branch_entity_versions (
        slot_id                 INT2 NOT NULL,
        branch_id               TEXT NOT NULL,
        company_id              UUID NOT NULL,
        entity_id               TEXT NOT NULL,
        version                 INT4 NOT NULL CHECK (version >= 1),
        entity_type             TEXT NOT NULL,
        parent_entity_id        TEXT,
        parent_title            TEXT NOT NULL DEFAULT '',
        commit_seq              BIGINT NOT NULL CHECK (commit_seq >= 1),
        occurred_at             TIMESTAMPTZ NOT NULL,
        available_at            TIMESTAMPTZ NOT NULL,
        effective_time          TIMESTAMPTZ,
        superseded_seq          BIGINT,
        superseded_available_at TIMESTAMPTZ,
        actor_id                TEXT NOT NULL,
        title                   TEXT NOT NULL,
        body_text               TEXT NOT NULL,
        metadata_json           JSONB NOT NULL DEFAULT '{}'::jsonb,
        acl_tokens              INT4[] NOT NULL,
        content_sha256          CHAR(64) NOT NULL,
        binary_sha256           CHAR(64),
        is_deleted              BOOLEAN NOT NULL DEFAULT FALSE,
        command_id              TEXT NOT NULL,
        PRIMARY KEY (slot_id, branch_id, entity_id, version),
        CHECK (superseded_seq IS NULL OR superseded_seq > commit_seq),
        CHECK (superseded_available_at IS NULL OR superseded_available_at >= available_at)
    ) PARTITION BY LIST (slot_id)
    """)
    op.execute("""
    CREATE INDEX idx_branch_ev_live
        ON branch_entity_versions (slot_id, branch_id, company_id, entity_id)
        WHERE superseded_seq IS NULL
    """)
    op.execute("""
    CREATE INDEX idx_branch_ev_cmd
        ON branch_entity_versions (slot_id, branch_id, company_id, command_id)
    """)

    # 3. Lightweight branch search chunks (offset identity keeps chunk_id disjoint from base)
    op.execute("""
    CREATE TABLE branch_search_chunks (
        slot_id                 INT2 NOT NULL,
        branch_id               TEXT NOT NULL,
        chunk_id                BIGINT GENERATED ALWAYS AS IDENTITY (START WITH 1000000000000),
        company_id              UUID NOT NULL,
        entity_id               TEXT NOT NULL,
        version                 INT4 NOT NULL,
        entity_type             TEXT NOT NULL,
        parent_entity_id        TEXT,
        parent_title            TEXT NOT NULL DEFAULT '',
        owner_actor_id          TEXT NOT NULL,
        commit_seq              BIGINT NOT NULL,
        available_at            TIMESTAMPTZ NOT NULL,
        superseded_seq          BIGINT,
        superseded_available_at TIMESTAMPTZ,
        char_start              INT4 NOT NULL,
        char_end                INT4 NOT NULL,
        title_text              TEXT NOT NULL,
        chunk_text              TEXT NOT NULL,
        acl_tokens              INT4[] NOT NULL,
        is_deleted              BOOLEAN NOT NULL DEFAULT FALSE,
        embedding               HALFVEC(384),
        PRIMARY KEY (slot_id, branch_id, chunk_id)
    ) PARTITION BY LIST (slot_id)
    """)
    op.execute("""
    CREATE INDEX idx_branch_chunks_lookup
        ON branch_search_chunks (slot_id, branch_id, company_id, entity_id)
        WHERE superseded_seq IS NULL AND is_deleted = FALSE
    """)

    # 4. Branch group membership overrides (supports dynamic group grant/revocation)
    op.execute("""
    CREATE TABLE branch_group_memberships (
        slot_id                 INT2 NOT NULL,
        branch_id               TEXT NOT NULL,
        company_id              UUID NOT NULL,
        group_id                TEXT NOT NULL,
        member_id               TEXT NOT NULL,
        member_kind             TEXT NOT NULL CHECK (member_kind IN ('actor', 'group')),
        commit_seq              BIGINT NOT NULL,
        available_at            TIMESTAMPTZ NOT NULL,
        superseded_seq          BIGINT,
        superseded_available_at TIMESTAMPTZ,
        is_active               BOOLEAN NOT NULL,
        role_in_group           TEXT NOT NULL DEFAULT 'member',
        PRIMARY KEY (slot_id, branch_id, group_id, member_id, commit_seq)
    ) PARTITION BY LIST (slot_id)
    """)
    op.execute("""
    CREATE INDEX idx_branch_gm_lookup
        ON branch_group_memberships (slot_id, branch_id, company_id, member_id, group_id)
    """)

    # 5. Branch bitemporal entity edges
    op.execute("""
    CREATE TABLE branch_entity_edges (
        slot_id                 INT2 NOT NULL,
        branch_id               TEXT NOT NULL,
        company_id              UUID NOT NULL,
        src_entity_id           TEXT NOT NULL,
        edge_kind               TEXT NOT NULL,
        dst_entity_id           TEXT NOT NULL,
        commit_seq              BIGINT NOT NULL,
        available_at            TIMESTAMPTZ NOT NULL,
        superseded_seq          BIGINT,
        superseded_available_at TIMESTAMPTZ,
        is_active               BOOLEAN NOT NULL DEFAULT TRUE,
        metadata_json           JSONB NOT NULL DEFAULT '{}'::jsonb,
        PRIMARY KEY (slot_id, branch_id, src_entity_id, edge_kind, dst_entity_id, commit_seq)
    ) PARTITION BY LIST (slot_id)
    """)
    op.execute("""
    CREATE INDEX idx_branch_edges_src
        ON branch_entity_edges (slot_id, branch_id, company_id, src_entity_id, edge_kind)
    """)

    # 6. Branch obligations (overrides base obligations by obligation_id)
    op.execute("""
    CREATE TABLE branch_obligations (
        slot_id            INT2 NOT NULL,
        branch_id          TEXT NOT NULL,
        company_id         UUID NOT NULL,
        obligation_id      TEXT NOT NULL,
        owner_id           TEXT NOT NULL,
        requester_id       TEXT NOT NULL,
        source_entity_id   TEXT NOT NULL,
        obligation_kind    TEXT NOT NULL CHECK (
            obligation_kind IN ('outcome', 'routine', 'promise', 'task')
        ),
        state              TEXT NOT NULL CHECK (
            state IN ('open', 'waiting', 'done', 'missed', 'cancelled')
        ),
        due_at             TIMESTAMPTZ,
        required_artifact  TEXT,
        witness_commit_seq BIGINT,
        cadence_json       JSONB,
        updated_commit_seq BIGINT NOT NULL,
        updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (slot_id, branch_id, obligation_id)
    ) PARTITION BY LIST (slot_id)
    """)
    op.execute("""
    CREATE INDEX idx_branch_obs_owner
        ON branch_obligations (slot_id, branch_id, company_id, owner_id)
    """)

    # 7. Branch resource reservations (per-slot partial GiST exclusion added on each leaf)
    op.execute("""
    CREATE TABLE branch_resource_reservations (
        slot_id              INT2 NOT NULL,
        branch_id            TEXT NOT NULL,
        reservation_id       UUID NOT NULL,
        company_id           UUID NOT NULL,
        resource_id          TEXT NOT NULL,
        occupied_range       TSTZRANGE NOT NULL CHECK (
            lower_inc(occupied_range) AND NOT upper_inc(occupied_range)
            AND NOT isempty(occupied_range)
            AND NOT lower_inf(occupied_range) AND NOT upper_inf(occupied_range)
        ),
        activity_kind        TEXT NOT NULL,
        owner_event_id       TEXT NOT NULL,
        is_active            BOOLEAN NOT NULL DEFAULT TRUE,
        created_commit_seq   BIGINT NOT NULL,
        cancelled_commit_seq BIGINT,
        PRIMARY KEY (slot_id, branch_id, reservation_id)
    ) PARTITION BY LIST (slot_id)
    """)

    # 8. Branch actor memories & strict_revoke invalidation tombstones
    op.execute("""
    CREATE TABLE branch_actor_memories (
        slot_id            INT2 NOT NULL,
        branch_id          TEXT NOT NULL,
        company_id         UUID NOT NULL,
        actor_id           TEXT NOT NULL,
        memory_id          UUID NOT NULL,
        memory_kind        TEXT NOT NULL CHECK (
            memory_kind IN ('episodic', 'belief', 'procedural', 'summary')
        ),
        content_text       TEXT NOT NULL,
        confidence         REAL,
        observed_seq       BIGINT NOT NULL,
        observed_at        TIMESTAMPTZ NOT NULL,
        source_entity_refs TEXT[] NOT NULL DEFAULT '{}',
        invalidated_at_seq BIGINT,
        invalidated_at_time TIMESTAMPTZ,
        metadata_json      JSONB NOT NULL DEFAULT '{}'::jsonb,
        PRIMARY KEY (slot_id, branch_id, actor_id, memory_id)
    ) PARTITION BY LIST (slot_id)
    """)

    # 9. Branch command idempotency receipts
    op.execute("""
    CREATE TABLE branch_command_receipts (
        slot_id        INT2 NOT NULL,
        branch_id      TEXT NOT NULL,
        company_id     UUID NOT NULL,
        command_id     TEXT NOT NULL,
        payload_sha256 CHAR(64) NOT NULL,
        status         TEXT NOT NULL CHECK (status IN ('committed', 'scheduled', 'rejected')),
        commit_seq     BIGINT,
        error_code     TEXT,
        result_json    JSONB NOT NULL,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (slot_id, branch_id, command_id)
    ) PARTITION BY LIST (slot_id)
    """)

    # 10. Branch action ledger
    op.execute("""
    CREATE TABLE branch_action_ledger (
        slot_id           INT2 NOT NULL,
        branch_id         TEXT NOT NULL,
        action_id         BIGINT GENERATED ALWAYS AS IDENTITY,
        company_id        UUID NOT NULL,
        command_id        TEXT NOT NULL,
        actor_id          TEXT NOT NULL,
        actor_kind        TEXT NOT NULL,
        origin_kind       TEXT NOT NULL,
        tool_name         TEXT NOT NULL,
        action_status     TEXT NOT NULL CHECK (
            action_status IN ('committed', 'scheduled', 'rejected')
        ),
        is_measurable_act BOOLEAN NOT NULL DEFAULT TRUE,
        commit_seq        BIGINT,
        occurred_at       TIMESTAMPTZ NOT NULL,
        error_code        TEXT,
        payload_sha256    CHAR(64) NOT NULL,
        created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (slot_id, branch_id, action_id)
    ) PARTITION BY LIST (slot_id)
    """)
    op.execute("""
    CREATE INDEX idx_branch_ledger_cmd
        ON branch_action_ledger (slot_id, branch_id, company_id, command_id)
    """)

    # 11. Branch events
    op.execute("""
    CREATE TABLE branch_events (
        slot_id       INT2 NOT NULL,
        branch_id     TEXT NOT NULL,
        company_id    UUID NOT NULL,
        commit_seq    BIGINT NOT NULL,
        event_ordinal INT4 NOT NULL,
        command_id    TEXT NOT NULL,
        actor_id      TEXT NOT NULL,
        origin_kind   TEXT NOT NULL,
        event_type    TEXT NOT NULL,
        entity_refs   TEXT[] NOT NULL DEFAULT '{}',
        payload_json  JSONB NOT NULL DEFAULT '{}'::jsonb,
        occurred_at   TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (slot_id, branch_id, commit_seq, event_ordinal)
    ) PARTITION BY LIST (slot_id)
    """)

    # 12. Branch visibility receipts
    op.execute("""
    CREATE TABLE branch_visibility_receipts (
        slot_id      INT2 NOT NULL,
        branch_id    TEXT NOT NULL,
        company_id   UUID NOT NULL,
        principal_id TEXT NOT NULL,
        entity_id    TEXT NOT NULL,
        version      INT4 NOT NULL,
        receipt_kind TEXT NOT NULL CHECK (
            receipt_kind IN ('delivered', 'shown', 'import_preserved')
        ),
        at_sim_time  TIMESTAMPTZ NOT NULL,
        commit_seq   BIGINT NOT NULL,
        PRIMARY KEY (slot_id, branch_id, principal_id, entity_id, version, receipt_kind)
    ) PARTITION BY LIST (slot_id)
    """)

    # Pre-create all 8 UNLOGGED leaf partitions for every overlay table + per-slot GiST exclusion
    for tbl in _OVERLAY_TABLES:
        op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {tbl} TO pgcompany_app")
        for s in range(_SLOT_COUNT):
            leaf = f"{tbl}_s{s}"
            op.execute(f"CREATE UNLOGGED TABLE {leaf} PARTITION OF {tbl} FOR VALUES IN ({s})")
            op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {leaf} TO pgcompany_app")
            if tbl == "branch_resource_reservations":
                op.execute(f"""
                ALTER TABLE {leaf}
                    ADD CONSTRAINT {leaf}_excl
                    EXCLUDE USING gist (
                        slot_id WITH =,
                        branch_id WITH =,
                        company_id WITH =,
                        resource_id WITH =,
                        occupied_range WITH &&
                    ) WHERE (is_active)
                """)

    # SECURITY DEFINER O(1) slot recycler callable by least-privilege pgcompany_app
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


def downgrade() -> None:
    op.execute(
        "REVOKE EXECUTE ON FUNCTION pgcompany_truncate_overlay_slot(INT2, BOOLEAN) "
        "FROM pgcompany_app"
    )
    op.execute("DROP FUNCTION IF EXISTS pgcompany_truncate_overlay_slot(INT2, BOOLEAN)")
    for tbl in reversed(_OVERLAY_TABLES):
        op.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
