-- TC-03: PostgreSQL 17 local & CI bootstrap (extensions + app role + hard timeouts)
-- Note: Business entity tables are intentionally excluded here and belong to TC-05 Alembic migrations.

CREATE EXTENSION IF NOT EXISTS btree_gist;
CREATE EXTENSION IF NOT EXISTS intarray;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pgcompany_app') THEN
        CREATE ROLE pgcompany_app LOGIN PASSWORD 'pgcompany_app_dev';
    END IF;
END
$$;

-- Hard role-level guardrails enforcing Zero-DB-During-LLM (ADR-0001 / Trap T1)
ALTER ROLE pgcompany_app SET idle_in_transaction_session_timeout = '5s';
ALTER ROLE pgcompany_app SET statement_timeout = '15s';
ALTER ROLE pgcompany_app SET lock_timeout = '5s';
ALTER ROLE pgcompany_app SET timezone = 'UTC';

GRANT CONNECT ON DATABASE pgcompany TO pgcompany_app;
GRANT USAGE, CREATE ON SCHEMA public TO pgcompany_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO pgcompany_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public
    GRANT USAGE, SELECT ON SEQUENCES TO pgcompany_app;
