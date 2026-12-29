"""Harden daily partition helper (SECURITY DEFINER) and task_cases approval trigger (TC-06).

Revision ID: 0002_hardening
Revises: 0001_core_schema
Create Date: 2026-12-29
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_hardening"
down_revision: str | Sequence[str] | None = "0001_core_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Make pgcompany_ensure_daily_partitions(DATE) SECURITY DEFINER so least-privilege
    #    pgcompany_app can provision future UTC partitions without CREATE on schema public.
    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_ensure_daily_partitions(target_day DATE)
    RETURNS VOID
    LANGUAGE plpgsql
    SECURITY DEFINER
    SET search_path = pg_catalog, public
    AS $$
    DECLARE
        suffix TEXT := to_char(target_day, 'YYYY_MM_DD');
        day_start TIMESTAMPTZ := (target_day::timestamp AT TIME ZONE 'UTC');
        day_end TIMESTAMPTZ := ((target_day + 1)::timestamp AT TIME ZONE 'UTC');
    BEGIN
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS public.outbox_%s PARTITION OF public.outbox '
            'FOR VALUES FROM (%L) TO (%L) '
            'WITH (fillfactor = 70, autovacuum_vacuum_scale_factor = 0.01)',
            suffix, day_start, day_end
        );
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS public.action_ledger_%s PARTITION OF public.action_ledger '
            'FOR VALUES FROM (%L) TO (%L)',
            suffix, day_start, day_end
        );
        EXECUTE format(
            'CREATE TABLE IF NOT EXISTS public.llm_usage_buckets_%s '
            'PARTITION OF public.llm_usage_buckets '
            'FOR VALUES FROM (%L) TO (%L)',
            suffix, day_start, day_end
        );
    END;
    $$
    """)
    op.execute("REVOKE ALL ON FUNCTION pgcompany_ensure_daily_partitions(DATE) FROM PUBLIC")
    op.execute("GRANT EXECUTE ON FUNCTION pgcompany_ensure_daily_partitions(DATE) TO pgcompany_app")

    # 2. Unconditionally clear approval_sha256 whenever bound content/identity columns change,
    #    preventing single-statement content mutation + forged approval bypass.
    op.execute("""
    CREATE OR REPLACE FUNCTION pgcompany_invalidate_task_case_approval()
    RETURNS TRIGGER
    LANGUAGE plpgsql
    AS $$
    BEGIN
        IF NEW.bundle_json IS DISTINCT FROM OLD.bundle_json
            OR NEW.contract_json IS DISTINCT FROM OLD.contract_json
            OR NEW.company_id IS DISTINCT FROM OLD.company_id
            OR NEW.input_sha256 IS DISTINCT FROM OLD.input_sha256
        THEN
            NEW.approval_sha256 := NULL;
        END IF;
        RETURN NEW;
    END;
    $$
    """)


def downgrade() -> None:
    op.execute(
        "REVOKE EXECUTE ON FUNCTION pgcompany_ensure_daily_partitions(DATE) FROM pgcompany_app"
    )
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
