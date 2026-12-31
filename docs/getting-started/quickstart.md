---
title: Run the demo
description: Run a scripted approval on PostgreSQL 17 or use the PyPI wheel with an existing development database. No model keys required.
---

# Run your first evaluation

Can an employee find a restricted document and approve a request without changing anything else? Run a scripted example against **real PostgreSQL 17**. No model, API key or production data is needed.

## Choose a setup {#setup}

Use **Python 3.12+** and a disposable development database. If you don’t already have PostgreSQL with the required extensions, start with Docker Compose v2.

=== "Docker + uv"

    This runs the current source. [Install uv](https://docs.astral.sh/uv/) first. The first run downloads the database images.

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany
    uv sync --python 3.12 --extra dev
    docker compose up -d --wait
    uv run pgcompany-db-upgrade
    uv run python examples/quickstart_2min.py
    ```

    Compose starts ParadeDB and PgBouncer. Keep the services running for the [Python example](#python) below.

=== "Docker + pip"

    To reproduce the release demo, activate a fresh Python environment and use the **matching checkout and wheel**.

    ```bash
    git clone --branch v0.1.1 https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany
    pip install pgcompany==0.1.1
    docker compose up -d --wait
    pgcompany-db-upgrade
    python examples/quickstart_2min.py
    ```

    For current `main` instead, clone without `--branch v0.1.1` and replace the install command with `pip install -e ".[dev]"`.

=== "Existing database"

    **No clone required.** The [0.1.1 wheel](https://pypi.org/project/pgcompany/0.1.1/) contains the library and migrations, not PostgreSQL, Compose files or scripts.

    1. Provision `pg_search`, `vector`, `btree_gist`, `intarray` and the `pgcompany_app` role with the [required grants](https://github.com/sunbohit/PostgreSQLCompany/blob/v0.1.1/infra/postgres/init.sql).
    2. Set `PGCOMPANY_ALEMBIC_DSN` to the **direct admin** connection for this development database. For the example, also set `PGCOMPANY_POOLED_DSN` to an **application** connection to the same database.
    3. In a fresh Python environment, run:

    ```bash
    pip install pgcompany==0.1.1
    pgcompany-db-upgrade heads
    pgcompany-db-upgrade
    pgcompany-db-upgrade current
    ```

    The installed head and current revision should match. Skip the checkout-only demo output and [run six tasks in Python](#python).

## Read the demo output {#demo}

In the [four-person demo](https://github.com/sunbohit/PostgreSQLCompany/blob/main/examples/quickstart_2min.py), Helena approves a **$48,000** upgrade. Look for these three lines. Database version and runtime vary.

```text
ACL Hybrid Retrieval     : helena_saw_secret=True, maya_saw_secret=False
Triple SQL Verifier      : passed=True (score=1.0, collateral=0, policy=0)
Verifier Mutation Proof  : kill_rate=100% (all_discriminate=True)
```

<div class="pgc-flow" markdown>

1. **Access** Helena finds the reserve document. Maya cannot.
2. **Action** The approval succeeded without extra changes or policy violations.
3. **Control** The verifier detected the deliberately wrong outcomes. This is not model accuracy.

</div>

The script removes its demo company by default. Pass `--keep` to inspect it later. The [Meridian budget comparison](concepts.md) on the homepage is a separate test.

## Evaluate six tasks in Python {#python}

This works with **0.1.1 or `main`**. Save it as `first_run.py`. Run `python first_run.py` in your activated environment, or `uv run python first_run.py` in the checkout. Unlike the demo, it **keeps** the generated company.

```python
import os

from psycopg_pool import ConnectionPool
from pgcompany import env_adapters as env
from pgcompany.contracts import DatabaseConfig

dsn = os.environ.get("PGCOMPANY_POOLED_DSN", DatabaseConfig().pooled_dsn)
with ConnectionPool(dsn) as pool:
    config = env.ProceduralSynthesisConfig(split_tag="eval_holdout")
    with pool.connection() as conn:
        (company,) = env.synthesize_light_companies(conn, config)

    batch = env.build_counterfactual_tasks_for_company(company)
    report = env.evaluate_tasks_sync(
        pool.connection, batch.tasks,
        env.GoldenStubRunner(), model_label="reference",
    )
    print(report.overall_passed_runs, report.overall_valid_runs)
```

Expected: **`6 6`** — six passes, six valid trials. `GoldenStubRunner` replays reference actions to check the evaluation setup. When replacing it with your own runner, give the model the prompt, visible observations and tools, **not** the reference actions. Keep this `eval_holdout` company out of training.

## If something goes wrong

| Symptom | Check first |
|---|---|
| Cannot connect | Run `docker compose ps` in the checkout. Defaults are `5432` for migrations and `6432` for the application pool. |
| Missing extension or role | Check [database initialization](https://github.com/sunbohit/PostgreSQLCompany/blob/main/infra/postgres/init.sql). Migrations do not install server extensions or create login roles. |
| Demo script not found | Run from the repository root, or use the Python example if you installed only the wheel. |
| `pgcompany-create` not found | It requires [source `main`](../reference/cli-and-config.md#pgcompany-create). Adding an extra to 0.1.1 won’t install it. |

Use `docker compose stop` when finished with a local setup you started yourself. This keeps the volume.

**Next:** [Understand a failed check](concepts.md) · [Run isolated attempts](../guides/rlvr-and-overlay.md) · [Connect a model with a budget](../reference/cli-and-config.md#live)
