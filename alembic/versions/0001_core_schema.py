"""Universal kernel core schema, partitions, indexes, and immutability triggers (TC-05).

Revision ID: 0001_core_schema
Revises:
Create Date: 2026-12-29
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0001_core_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

HASH_PARTITION_MODULUS = 8

_HASH_PARTITIONED_TABLES: tuple[str, ...] = (
    "group_memberships",
    "entity_versions",
    "events",
    "command_receipts",
    "visibility_receipts",
    "entity_edges",
    "actor_memories",
    "search_chunks",
)


def _create_hash_partitions(table_name: str, modulus: int = HASH_PARTITION_MODULUS) -> None:
    for rem in range(modulus):
        op.execute(
            f"CREATE TABLE {table_name}_p{rem} PARTITION OF {table_name} "
            f"FOR VALUES WITH (MODULUS {modulus}, REMAINDER {rem})"
        )


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS btree_gist")
    op.execute("CREATE EXTENSION IF NOT EXISTS intarray")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_search")

    # 1. Control plane: companies
    op.execute("""
    CREATE TABLE companies (
        company_id           UUID PRIMARY KEY,
        org_name           TEXT NOT NULL,
        domain_pack        TEXT NOT NULL,
        domain_pack_ver    TEXT NOT NULL,
        lifecycle_state    TEXT NOT NULL CHECK (
            lifecycle_state IN (
                'design', 'initializing', 'running', 'paused', 'stopped', 'finished', 'archived'
            )
        ),
        current_epoch      BIGINT NOT NULL DEFAULT 1,
        lease_holder       TEXT,
        lease_expires_at   TIMESTAMPTZ,
        fenced_out_holders TEXT[] NOT NULL DEFAULT '{}',
        current_commit_seq BIGINT NOT NULL DEFAULT 0,
        sim_clock          TIMESTAMPTZ NOT NULL,
        horizon_end        TIMESTAMPTZ NOT NULL,
        parent_company_id    UUID REFERENCES companies(company_id),
        fork_snapshot_seq  BIGINT,
        schema_version     TEXT NOT NULL,
        policy_version     TEXT NOT NULL,
        config_json        JSONB NOT NULL,
        created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at         TIMESTAMPTZ NOT NULL DEFAULT now()
    ) WITH (fillfactor = 70)
    """)

    # 2. Actors, Org/Groups, bitemporal Group Memberships, and INT4 ACL dictionaries
    op.execute("""
    CREATE TABLE actors (
        company_id           UUID NOT NULL REFERENCES companies(company_id),
        actor_id           TEXT NOT NULL,
        actor_kind         TEXT NOT NULL CHECK (actor_kind IN ('internal', 'external', 'system')),
        display_name       TEXT NOT NULL,
        role_title         TEXT NOT NULL DEFAULT '',
        timezone           TEXT NOT NULL DEFAULT 'UTC',
        work_schedule_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        profile_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
        is_active          BOOLEAN NOT NULL DEFAULT TRUE,
        PRIMARY KEY (company_id, actor_id)
    )
    """)

    op.execute("""
    CREATE TABLE org_groups (
        company_id      UUID NOT NULL REFERENCES companies(company_id),
        group_id      TEXT NOT NULL,
        group_kind    TEXT NOT NULL CHECK (
            group_kind IN ('org_unit', 'team', 'mail_group', 'channel', 'space')
        ),
        display_name  TEXT NOT NULL,
        acl_token_id  INT4,
        rules_json    JSONB NOT NULL DEFAULT '{}'::jsonb,
        PRIMARY KEY (company_id, group_id)
    )
    """)

    op.execute("""
    CREATE TABLE group_memberships (
        company_id                UUID NOT NULL,
        group_id                TEXT NOT NULL,
        member_id               TEXT NOT NULL,
        member_kind             TEXT NOT NULL CHECK (member_kind IN ('actor', 'group')),
        role_in_group           TEXT NOT NULL DEFAULT 'member',
        commit_seq              BIGINT NOT NULL,
        available_at            TIMESTAMPTZ NOT NULL,
        superseded_seq          BIGINT,
        superseded_available_at TIMESTAMPTZ,
        is_active               BOOLEAN NOT NULL DEFAULT TRUE,
        PRIMARY KEY (company_id, group_id, member_id, commit_seq),
        CHECK (superseded_seq IS NULL OR superseded_seq > commit_seq),
        CHECK (superseded_available_at IS NULL OR superseded_available_at >= available_at)
    ) PARTITION BY HASH (company_id)
    """)

    op.execute("""
    CREATE TABLE acl_token_dict (
        company_id    UUID NOT NULL REFERENCES companies(company_id),
        token_id    INT4 NOT NULL,
        token_kind  TEXT NOT NULL CHECK (token_kind IN ('internal', 'principal', 'container')),
        token_key   TEXT NOT NULL,
        PRIMARY KEY (company_id, token_id),
        UNIQUE (company_id, token_key)
    )
    """)

    op.execute("""
    CREATE TABLE principal_token_sets (
        company_id     UUID NOT NULL REFERENCES companies(company_id),
        principal_id TEXT NOT NULL,
        token_ids    INT4[] NOT NULL,
        policy_seq   BIGINT NOT NULL,
        updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (company_id, principal_id)
    ) WITH (fillfactor = 70)
    """)

    # 3. Immutable multi-version business entities
    op.execute("""
    CREATE TABLE entity_versions (
        company_id                UUID NOT NULL,
        entity_id               TEXT NOT NULL,
        version                 INT4 NOT NULL CHECK (version >= 1),
        entity_type             TEXT NOT NULL,
        parent_entity_id        TEXT,
        commit_seq              BIGINT NOT NULL,
        occurred_at             TIMESTAMPTZ NOT NULL,
        available_at            TIMESTAMPTZ NOT NULL,
        effective_time          TIMESTAMPTZ,
        superseded_seq          BIGINT,
        superseded_available_at TIMESTAMPTZ,
        acl_tokens              INT4[] NOT NULL,
        origin_kind             TEXT NOT NULL CHECK (
            origin_kind IN (
                'seed', 'actor', 'external_arrival', 'system', 'control_plane', 'import'
            )
        ),
        actor_id                TEXT NOT NULL,
        actor_kind              TEXT NOT NULL CHECK (
            actor_kind IN ('internal', 'external', 'system')
        ),
        title                   TEXT NOT NULL DEFAULT '',
        body_text               TEXT NOT NULL DEFAULT '',
        metadata_json           JSONB NOT NULL DEFAULT '{}'::jsonb,
        binary_sha256           CHAR(64),
        content_sha256          CHAR(64) NOT NULL,
        command_id              TEXT NOT NULL,
        is_deleted              BOOLEAN NOT NULL DEFAULT FALSE,
        PRIMARY KEY (company_id, entity_id, version),
        UNIQUE (company_id, commit_seq, entity_id),
        CHECK (superseded_seq IS NULL OR superseded_seq > commit_seq),
        CHECK (superseded_available_at IS NULL OR superseded_available_at >= available_at)
    ) PARTITION BY HASH (company_id)
    """)

    # 4. Immutable events, idempotent command receipts, visibility receipts, and range outbox
    op.execute("""
    CREATE TABLE events (
        company_id      UUID NOT NULL,
        commit_seq    BIGINT NOT NULL,
        event_ordinal INT2 NOT NULL DEFAULT 0,
        event_type    TEXT NOT NULL,
        command_id    TEXT NOT NULL,
        actor_id      TEXT NOT NULL,
        observed_seq  BIGINT NOT NULL,
        origin_kind   TEXT NOT NULL,
        entity_refs   TEXT[] NOT NULL DEFAULT '{}',
        payload_json  JSONB NOT NULL,
        occurred_at   TIMESTAMPTZ NOT NULL,
        committed_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (company_id, commit_seq, event_ordinal),
        UNIQUE (company_id, command_id, event_ordinal)
    ) PARTITION BY HASH (company_id)
    """)

    op.execute("""
    CREATE TABLE command_receipts (
        company_id       UUID NOT NULL,
        command_id     TEXT NOT NULL,
        payload_sha256 CHAR(64) NOT NULL,
        status         TEXT NOT NULL CHECK (status IN ('committed', 'scheduled', 'rejected')),
        commit_seq     BIGINT,
        error_code     TEXT,
        result_json    JSONB NOT NULL,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (company_id, command_id)
    ) PARTITION BY HASH (company_id)
    """)

    op.execute("""
    CREATE TABLE visibility_receipts (
        company_id     UUID NOT NULL,
        principal_id TEXT NOT NULL,
        entity_id    TEXT NOT NULL,
        version      INT4 NOT NULL,
        receipt_kind TEXT NOT NULL CHECK (
            receipt_kind IN ('delivered', 'shown', 'import_preserved')
        ),
        at_sim_time  TIMESTAMPTZ NOT NULL,
        commit_seq   BIGINT NOT NULL,
        PRIMARY KEY (company_id, principal_id, entity_id, version, receipt_kind)
    ) PARTITION BY HASH (company_id)
    """)

    op.execute("""
    CREATE TABLE outbox (
        outbox_id       BIGINT GENERATED ALWAYS AS IDENTITY,
        company_id        UUID NOT NULL,
        commit_seq      BIGINT NOT NULL,
        topic           TEXT NOT NULL,
        dedup_key       TEXT NOT NULL,
        payload_json    JSONB NOT NULL,
        status          TEXT NOT NULL DEFAULT 'pending' CHECK (
            status IN ('pending', 'done', 'dead')
        ),
        attempts        INT2 NOT NULL DEFAULT 0,
        available_after TIMESTAMPTZ NOT NULL DEFAULT now(),
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (created_at, outbox_id),
        UNIQUE (created_at, company_id, dedup_key)
    ) PARTITION BY RANGE (created_at)
    """)

    # 5. Resource reservations (partial GiST exclusion) & discrete event queue
    op.execute("""
    CREATE TABLE resource_reservations (
        reservation_id UUID PRIMARY KEY,
        company_id       UUID NOT NULL,
        resource_id    TEXT NOT NULL,
        occupied_range TSTZRANGE NOT NULL CHECK (
            lower_inc(occupied_range) AND NOT upper_inc(occupied_range)
            AND NOT isempty(occupied_range)
            AND NOT lower_inf(occupied_range) AND NOT upper_inf(occupied_range)
        ),
        activity_kind  TEXT NOT NULL,
        owner_event_id TEXT NOT NULL,
        is_active      BOOLEAN NOT NULL DEFAULT TRUE,
        EXCLUDE USING gist (
            company_id WITH =,
            resource_id WITH =,
            occupied_range WITH &&
        ) WHERE (is_active)
    )
    """)

    op.execute("""
    CREATE TABLE sim_event_queue (
        company_id       UUID NOT NULL,
        scheduled_time TIMESTAMPTZ NOT NULL,
        phase          INT2 NOT NULL,
        reserved_seq   BIGINT NOT NULL,
        event_kind     TEXT NOT NULL,
        actor_id       TEXT,
        dedup_token    TEXT NOT NULL,
        payload_json   JSONB NOT NULL,
        status         TEXT NOT NULL DEFAULT 'pending' CHECK (
            status IN ('pending', 'in_flight', 'done', 'missed')
        ),
        PRIMARY KEY (company_id, scheduled_time, phase, reserved_seq),
        UNIQUE (company_id, dedup_token)
    ) WITH (fillfactor = 70, autovacuum_vacuum_scale_factor = 0.01)
    """)

    # 6. Obligations, bitemporal edges, memories, interventions, action ledger, capacity
    op.execute("""
    CREATE TABLE obligations (
        company_id           UUID NOT NULL,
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
        updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (company_id, obligation_id)
    ) WITH (fillfactor = 70)
    """)

    op.execute("""
    CREATE TABLE entity_edges (
        company_id                UUID NOT NULL,
        src_entity_id           TEXT NOT NULL,
        edge_kind               TEXT NOT NULL,
        dst_entity_id           TEXT NOT NULL,
        commit_seq              BIGINT NOT NULL,
        available_at            TIMESTAMPTZ NOT NULL,
        superseded_seq          BIGINT,
        superseded_available_at TIMESTAMPTZ,
        is_active               BOOLEAN NOT NULL DEFAULT TRUE,
        metadata_json           JSONB NOT NULL DEFAULT '{}'::jsonb,
        PRIMARY KEY (company_id, src_entity_id, edge_kind, dst_entity_id, commit_seq),
        CHECK (superseded_seq IS NULL OR superseded_seq > commit_seq),
        CHECK (superseded_available_at IS NULL OR superseded_available_at >= available_at)
    ) PARTITION BY HASH (company_id)
    """)

    op.execute("""
    CREATE TABLE actor_memories (
        memory_id          UUID NOT NULL,
        company_id           UUID NOT NULL,
        actor_id           TEXT NOT NULL,
        memory_kind        TEXT NOT NULL CHECK (
            memory_kind IN ('episodic', 'belief', 'procedural', 'summary')
        ),
        content_text       TEXT NOT NULL,
        confidence         REAL CHECK (
            confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)
        ),
        observed_seq       BIGINT NOT NULL,
        observed_at        TIMESTAMPTZ NOT NULL,
        source_entity_refs TEXT[] NOT NULL DEFAULT '{}',
        invalidated_at_seq BIGINT,
        metadata_json      JSONB NOT NULL DEFAULT '{}'::jsonb,
        PRIMARY KEY (company_id, actor_id, memory_id)
    ) PARTITION BY HASH (company_id)
    """)

    op.execute("""
    CREATE TABLE control_interventions (
        intervention_id   UUID PRIMARY KEY,
        company_id          UUID NOT NULL REFERENCES companies(company_id),
        operator_or_rule  TEXT NOT NULL,
        lifecycle_phase   TEXT NOT NULL CHECK (
            lifecycle_phase IN ('design', 'running', 'repair')
        ),
        observed_seq      BIGINT NOT NULL,
        at_sim_time       TIMESTAMPTZ NOT NULL,
        reason            TEXT NOT NULL,
        target_refs       TEXT[] NOT NULL DEFAULT '{}',
        change_json       JSONB NOT NULL,
        expected_effect   TEXT NOT NULL,
        created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """)

    op.execute("""
    CREATE TABLE action_ledger (
        action_id         BIGINT GENERATED ALWAYS AS IDENTITY,
        company_id          UUID NOT NULL,
        actor_id          TEXT NOT NULL,
        actor_kind        TEXT NOT NULL CHECK (actor_kind IN ('internal', 'external', 'system')),
        tool_name         TEXT NOT NULL,
        action_status     TEXT NOT NULL CHECK (
            action_status IN ('committed', 'scheduled', 'rejected', 'failed')
        ),
        is_measurable_act BOOLEAN NOT NULL DEFAULT TRUE,
        command_id        TEXT NOT NULL,
        commit_seq        BIGINT,
        at_sim_time       TIMESTAMPTZ NOT NULL,
        sim_cost_minutes  REAL NOT NULL DEFAULT 0.0,
        args_digest       CHAR(64) NOT NULL,
        created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (created_at, action_id)
    ) PARTITION BY RANGE (created_at)
    """)

    op.execute("""
    CREATE TABLE capacity_reservations (
        reservation_id UUID PRIMARY KEY,
        owner_id       TEXT NOT NULL,
        company_id       UUID,
        resource_pool  TEXT NOT NULL,
        reserved_slots INT4 NOT NULL CHECK (reserved_slots > 0),
        expires_at     TIMESTAMPTZ NOT NULL,
        created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """)

    # 7. Hybrid retrieval projection, watermarks, and UNLOGGED query embedding cache
    op.execute("""
    CREATE TABLE search_chunks (
        chunk_id                BIGINT GENERATED ALWAYS AS IDENTITY,
        company_id                UUID NOT NULL,
        entity_id               TEXT NOT NULL,
        version                 INT4 NOT NULL,
        chunk_ordinal           INT4 NOT NULL,
        entity_type             TEXT NOT NULL,
        parent_entity_id        TEXT,
        parent_title            TEXT NOT NULL DEFAULT '',
        owner_actor_id          TEXT NOT NULL,
        commit_seq              BIGINT NOT NULL,
        available_at            TIMESTAMPTZ NOT NULL,
        superseded_seq          BIGINT,
        superseded_available_at TIMESTAMPTZ,
        acl_tokens              INT4[] NOT NULL,
        char_start              INT4 NOT NULL,
        char_end                INT4 NOT NULL,
        title_text              TEXT NOT NULL DEFAULT '',
        chunk_text              TEXT NOT NULL,
        embedding               HALFVEC(384),
        PRIMARY KEY (company_id, chunk_id),
        UNIQUE (company_id, entity_id, version, chunk_ordinal),
        CHECK (superseded_seq IS NULL OR superseded_seq > commit_seq),
        CHECK (superseded_available_at IS NULL OR superseded_available_at >= available_at)
    ) PARTITION BY HASH (company_id)
    """)

    op.execute("""
    CREATE TABLE company_index_watermarks (
        company_id   UUID PRIMARY KEY REFERENCES companies(company_id),
        bm25_seq   BIGINT NOT NULL DEFAULT 0,
        embed_seq  BIGINT NOT NULL DEFAULT 0,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """)

    op.execute("""
    CREATE UNLOGGED TABLE query_embedding_cache (
        model_id     TEXT NOT NULL,
        query_sha256 CHAR(64) NOT NULL,
        embedding    HALFVEC(384) NOT NULL,
        last_hit_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (model_id, query_sha256)
    )
    """)

    # 8. Dual-lane jobs & task cases (with content-bound approval fingerprint)
    op.execute("""
    CREATE TABLE jobs (
        job_id          UUID PRIMARY KEY,
        company_id        UUID,
        owner_id        TEXT NOT NULL,
        queue_lane      TEXT NOT NULL CHECK (queue_lane IN ('interactive', 'batch')),
        job_kind        TEXT NOT NULL,
        write_scope     TEXT NOT NULL,
        priority        INT2 NOT NULL DEFAULT 50,
        status          TEXT NOT NULL CHECK (
            status IN (
                'queued', 'held_quota', 'running', 'preempt_requested',
                'paused', 'completed', 'failed', 'cancelled'
            )
        ),
        worker_id       TEXT,
        heartbeat_at    TIMESTAMPTZ,
        checkpoint_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        params_json     JSONB NOT NULL,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
    ) WITH (fillfactor = 70, autovacuum_vacuum_scale_factor = 0.01)
    """)

    op.execute("""
    CREATE TABLE task_cases (
        suite_id        UUID NOT NULL,
        case_index      INT4 NOT NULL,
        company_id        UUID NOT NULL,
        input_sha256    CHAR(64) NOT NULL,
        stage           TEXT NOT NULL CHECK (
            stage IN ('pending', 'built', 'verified', 'failed', 'dropped')
        ),
        claimed_by      TEXT,
        claimed_at      TIMESTAMPTZ,
        bundle_json     JSONB,
        contract_json   JSONB,
        result_json     JSONB,
        approval_sha256 CHAR(64),
        PRIMARY KEY (suite_id, case_index)
    ) WITH (fillfactor = 70)
    """)

    # 9. CAS blob registry, parsed artifact cache, logical snapshots, and log-histogram usage
    op.execute("""
    CREATE TABLE blob_objects (
        binary_sha256 CHAR(64) PRIMARY KEY,
        byte_size     BIGINT NOT NULL CHECK (byte_size >= 0),
        mime_type     TEXT NOT NULL,
        storage_uri   TEXT NOT NULL,
        ref_count     BIGINT NOT NULL DEFAULT 1 CHECK (ref_count >= 0),
        created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """)

    op.execute("""
    CREATE TABLE parsed_artifact_cache (
        binary_sha256  CHAR(64) NOT NULL,
        parser_version TEXT NOT NULL,
        extracted_text TEXT NOT NULL,
        page_count     INT4,
        page_offsets   JSONB NOT NULL,
        parsed_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (binary_sha256, parser_version)
    )
    """)

    op.execute("""
    CREATE TABLE company_snapshots (
        snapshot_id   UUID PRIMARY KEY,
        company_id      UUID NOT NULL REFERENCES companies(company_id),
        snapshot_kind TEXT NOT NULL CHECK (
            snapshot_kind IN ('tick_0', 'daily', 'pre_fork', 'manual')
        ),
        snapshot_seq  BIGINT NOT NULL,
        sim_clock     TIMESTAMPTZ NOT NULL,
        created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """)

    op.execute("""
    CREATE TABLE llm_usage_buckets (
        bucket_minute   TIMESTAMPTZ NOT NULL,
        source_id       TEXT NOT NULL,
        company_id        UUID,
        served_model    TEXT NOT NULL,
        caller_family   TEXT NOT NULL,
        ok_200          INT4 NOT NULL DEFAULT 0,
        err_429         INT4 NOT NULL DEFAULT 0,
        err_5xx         INT4 NOT NULL DEFAULT 0,
        err_timeout     INT4 NOT NULL DEFAULT 0,
        input_tokens    BIGINT NOT NULL DEFAULT 0,
        cached_tokens   BIGINT NOT NULL DEFAULT 0,
        output_tokens   BIGINT NOT NULL DEFAULT 0,
        latency_hist_12 BIGINT[12] NOT NULL,
        PRIMARY KEY (bucket_minute, source_id, served_model, caller_family)
    ) PARTITION BY RANGE (bucket_minute)
    """)

    # Create hash child partitions (modulus 8)
    for tbl in _HASH_PARTITIONED_TABLES:
        _create_hash_partitions(tbl)

    # Daily range partition creator function (applies child-level fillfactor & autovacuum)
    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_ensure_daily_partitions(target_day DATE)
    RETURNS VOID
    LANGUAGE plpgsql
    AS $$
    DECLARE
        suffix TEXT := to_char(target_day, 'YYYY_MM_DD');
        day_start TIMESTAMPTZ := (target_day::timestamp AT TIME ZONE 'UTC');
        day_end TIMESTAMPTZ := ((target_day + 1)::timestamp AT TIME ZONE 'UTC');
    BEGIN
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS outbox_%s PARTITION OF outbox '
            'FOR VALUES FROM (%L) TO (%L) '
            'WITH (fillfactor = 70, autovacuum_vacuum_scale_factor = 0.01)',
            suffix, day_start, day_end
        );
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS action_ledger_%s PARTITION OF action_ledger '
            'FOR VALUES FROM (%L) TO (%L)',
            suffix, day_start, day_end
        );
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS llm_usage_buckets_%s PARTITION OF llm_usage_buckets '
            'FOR VALUES FROM (%L) TO (%L)',
            suffix, day_start, day_end
        );
    END;
    $$
    """)

    # Pre-provision partitions for [yesterday .. today + 7 days] in UTC
    op.execute("""
    DO $$
    DECLARE
        d DATE;
    BEGIN
        FOR d IN SELECT ((now() AT TIME ZONE 'UTC')::date + i) FROM generate_series(-1, 7) AS i LOOP
            PERFORM pgcompany_ensure_daily_partitions(d);
        END LOOP;
    END;
    $$
    """)

    # Core indexes (verified live on ParadeDB 0.28.4 + PostgreSQL 17.12 + pgvector 0.8.7)
    op.execute("""
    CREATE INDEX idx_ev_live_type_avail
        ON entity_versions (company_id, entity_type, available_at DESC)
        INCLUDE (entity_id, version, title, actor_id, parent_entity_id, acl_tokens)
        WHERE superseded_seq IS NULL AND is_deleted = FALSE
    """)
    op.execute("""
    CREATE INDEX idx_ev_bitemporal
        ON entity_versions (company_id, commit_seq, available_at)
        INCLUDE (entity_id, superseded_seq, superseded_available_at, acl_tokens)
    """)
    op.execute("""
    CREATE INDEX idx_ev_live_acl_gin
        ON entity_versions USING GIN (acl_tokens gin__int_ops)
        WHERE superseded_seq IS NULL AND is_deleted = FALSE
    """)
    op.execute("""
    CREATE INDEX idx_ev_live_parent
        ON entity_versions (company_id, parent_entity_id, available_at)
        WHERE superseded_seq IS NULL AND parent_entity_id IS NOT NULL
    """)
    op.execute("""
    CREATE INDEX idx_outbox_poll
        ON outbox (topic, available_after, outbox_id)
        WHERE status = 'pending'
    """)
    op.execute("""
    CREATE INDEX idx_edges_dst
        ON entity_edges (company_id, dst_entity_id, edge_kind, available_at)
        WHERE superseded_seq IS NULL AND is_active = TRUE
    """)
    op.execute("""
    CREATE INDEX idx_memories_active
        ON actor_memories (company_id, actor_id, memory_kind, observed_seq DESC)
        WHERE invalidated_at_seq IS NULL
    """)
    op.execute("""
    CREATE INDEX idx_jobs_dispatch
        ON jobs (queue_lane, priority DESC, created_at ASC)
        WHERE status = 'queued'
    """)
    op.execute("""
    CREATE INDEX idx_chunks_live_hnsw
        ON search_chunks USING hnsw (embedding halfvec_cosine_ops)
        WITH (m = 16, ef_construction = 128)
        WHERE embedding IS NOT NULL AND superseded_seq IS NULL
    """)
    op.execute("""
    CREATE INDEX idx_chunks_bm25
        ON search_chunks USING bm25 (
            chunk_id,
            entity_type,
            owner_actor_id,
            parent_entity_id,
            commit_seq,
            available_at,
            title_text,
            chunk_text
        )
        WITH (key_field = 'chunk_id')
    """)

    # Immutability, monotonicity, and approval-fingerprint triggers
    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_forbid_mutation()
    RETURNS TRIGGER
    LANGUAGE plpgsql
    AS $$
    BEGIN
        RAISE EXCEPTION 'Table % is append-only and immutable (% forbidden)', TG_TABLE_NAME, TG_OP;
    END;
    $$
    """)

    op.execute("""
    CREATE TRIGGER trg_events_immutable
        BEFORE UPDATE OR DELETE ON events
        FOR EACH ROW EXECUTE FUNCTION pgcompany_forbid_mutation()
    """)
    op.execute("""
    CREATE TRIGGER trg_control_interventions_immutable
        BEFORE UPDATE OR DELETE ON control_interventions
        FOR EACH ROW EXECUTE FUNCTION pgcompany_forbid_mutation()
    """)

    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_guard_entity_versions_update()
    RETURNS TRIGGER
    LANGUAGE plpgsql
    AS $$
    BEGIN
        IF TG_OP = 'DELETE' THEN
            RAISE EXCEPTION 'entity_versions rows are immutable and cannot be deleted';
        END IF;
        IF OLD.superseded_seq IS NOT NULL OR OLD.superseded_available_at IS NOT NULL THEN
            RAISE EXCEPTION 'entity_versions superseded pointers can only be backfilled once';
        END IF;
        IF NEW.superseded_seq IS NULL OR NEW.superseded_available_at IS NULL THEN
            RAISE EXCEPTION
                'entity_versions update must populate superseded_seq and superseded_available_at';
        END IF;
        IF NEW.company_id IS DISTINCT FROM OLD.company_id
            OR NEW.entity_id IS DISTINCT FROM OLD.entity_id
            OR NEW.version IS DISTINCT FROM OLD.version
            OR NEW.entity_type IS DISTINCT FROM OLD.entity_type
            OR NEW.parent_entity_id IS DISTINCT FROM OLD.parent_entity_id
            OR NEW.commit_seq IS DISTINCT FROM OLD.commit_seq
            OR NEW.occurred_at IS DISTINCT FROM OLD.occurred_at
            OR NEW.available_at IS DISTINCT FROM OLD.available_at
            OR NEW.effective_time IS DISTINCT FROM OLD.effective_time
            OR NEW.acl_tokens IS DISTINCT FROM OLD.acl_tokens
            OR NEW.origin_kind IS DISTINCT FROM OLD.origin_kind
            OR NEW.actor_id IS DISTINCT FROM OLD.actor_id
            OR NEW.actor_kind IS DISTINCT FROM OLD.actor_kind
            OR NEW.title IS DISTINCT FROM OLD.title
            OR NEW.body_text IS DISTINCT FROM OLD.body_text
            OR NEW.metadata_json IS DISTINCT FROM OLD.metadata_json
            OR NEW.binary_sha256 IS DISTINCT FROM OLD.binary_sha256
            OR NEW.content_sha256 IS DISTINCT FROM OLD.content_sha256
            OR NEW.command_id IS DISTINCT FROM OLD.command_id
            OR NEW.is_deleted IS DISTINCT FROM OLD.is_deleted
        THEN
            RAISE EXCEPTION 'entity_versions historical content columns are immutable';
        END IF;
        RETURN NEW;
    END;
    $$
    """)

    op.execute("""
    CREATE TRIGGER trg_entity_versions_immutable
        BEFORE UPDATE OR DELETE ON entity_versions
        FOR EACH ROW EXECUTE FUNCTION pgcompany_guard_entity_versions_update()
    """)

    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_guard_entity_versions_monotonic()
    RETURNS TRIGGER
    LANGUAGE plpgsql
    AS $$
    DECLARE
        prev_commit_seq BIGINT;
        prev_available_at TIMESTAMPTZ;
    BEGIN
        IF NEW.version > 1 THEN
            SELECT commit_seq, available_at
              INTO prev_commit_seq, prev_available_at
              FROM entity_versions
             WHERE company_id = NEW.company_id
               AND entity_id = NEW.entity_id
               AND version = NEW.version - 1;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'entity_versions missing predecessor version % for entity %',
                    NEW.version - 1, NEW.entity_id;
            END IF;
            IF NEW.commit_seq <= prev_commit_seq THEN
                RAISE EXCEPTION 'entity_versions commit_seq must strictly increase (% <= %)',
                    NEW.commit_seq, prev_commit_seq;
            END IF;
            IF NEW.available_at < prev_available_at THEN
                RAISE EXCEPTION
                    'entity_versions available_at must be monotonic non-decreasing (% < %)',
                    NEW.available_at, prev_available_at;
            END IF;
        END IF;
        RETURN NEW;
    END;
    $$
    """)

    op.execute("""
    CREATE TRIGGER trg_entity_versions_monotonic
        BEFORE INSERT ON entity_versions
        FOR EACH ROW EXECUTE FUNCTION pgcompany_guard_entity_versions_monotonic()
    """)

    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_invalidate_task_case_approval()
    RETURNS TRIGGER
    LANGUAGE plpgsql
    AS $$
    BEGIN
        IF (NEW.bundle_json IS DISTINCT FROM OLD.bundle_json
            OR NEW.contract_json IS DISTINCT FROM OLD.contract_json)
            AND NEW.approval_sha256 IS NOT DISTINCT FROM OLD.approval_sha256
        THEN
            NEW.approval_sha256 := NULL;
        END IF;
        RETURN NEW;
    END;
    $$
    """)

    op.execute("""
    CREATE TRIGGER trg_task_cases_invalidate_approval
        BEFORE UPDATE ON task_cases
        FOR EACH ROW EXECUTE FUNCTION pgcompany_invalidate_task_case_approval()
    """)


def downgrade() -> None:
    tables_in_drop_order = (
        "llm_usage_buckets",
        "company_snapshots",
        "parsed_artifact_cache",
        "blob_objects",
        "task_cases",
        "jobs",
        "query_embedding_cache",
        "company_index_watermarks",
        "search_chunks",
        "capacity_reservations",
        "action_ledger",
        "control_interventions",
        "actor_memories",
        "entity_edges",
        "obligations",
        "sim_event_queue",
        "resource_reservations",
        "outbox",
        "visibility_receipts",
        "command_receipts",
        "events",
        "entity_versions",
        "principal_token_sets",
        "acl_token_dict",
        "group_memberships",
        "org_groups",
        "actors",
        "companies",
    )
    for tbl in tables_in_drop_order:
        op.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")

    for fn in (
        "pgcompany_invalidate_task_case_approval()",
        "pgcompany_guard_entity_versions_monotonic()",
        "pgcompany_guard_entity_versions_update()",
        "pgcompany_forbid_mutation()",
        "pgcompany_ensure_daily_partitions(DATE)",
    ):
        op.execute(f"DROP FUNCTION IF EXISTS {fn}")
