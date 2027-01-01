---
title: CLI and versions
description: Check release availability, use the four command-line tools, choose a database connection and set limits before a paid run.
---

# CLI and versions

**Installing an extra adds dependencies, not newer features.** If a command below needs `main`, use a [source checkout](../getting-started/quickstart.md#setup). Run commands in the activated environment or prefix them with `uv run` in the checkout.

## Which version do I need? {#roadmap}

| Task | Available in |
|---|---|
| Migrate the schema, generate companies and [verify an episode](../getting-started/quickstart.md#python) | [PyPI 0.3.0](https://pypi.org/project/pgcompany/0.3.0/) and `main` |
| Run branches (`frozen_company` / `reactive_sim`), connect [OpenEnv or MCP](../guides/rlvr-and-overlay.md#clients), export RFT / Step-DPO data | 0.3.0 and `main` |
| Synthesize `rlvr_high_entropy` companies, shape anti-hacking rewards or run `Work-Burst` shocks & white-box story viewer | 0.3.0 and `main` |
| Use `pgcompany-create`, the simulation facade, 429 AIMD resilience or [company health reports](../guides/simulation-and-ops.md#health) | 0.3.0 and `main` |
| [Search, explore and page inside a session](../guides/rlvr-and-overlay.md#session-retrieval), including branch changes | 0.3.0 and `main` |
| [Author tasks](../guides/task-authoring-and-facets.md), measure reliability or calibrate offline judges | 0.3.0 and `main` |
| [Import documents, export or restore a company archive](../guides/import-and-restore.md) | 0.3.0 and `main` |
| Run the demo, acceptance cases or benchmark scripts (`--breakdown`) | Matching Git checkout (`v0.3.0` / `main`), not the wheel |

Both versions provide Python interfaces, not a web console. See the [changelog](https://github.com/sunbohit/PostgreSQLCompany/blob/main/CHANGELOG.md) for releases. The API reference follows `main`.

??? note "Optional dependencies"
    - **Base:** `pip install pgcompany==0.3.0`. The `core` extra adds nothing.
    - **Parquet:** `pip install "pgcompany[env]==0.3.0"` adds `pyarrow`. The base package can still run the standard-library OpenEnv and MCP servers.
    - **Providers:** `pip install "pgcompany[llm]==0.3.0"` adds `httpx`. Add `azure-auth` for Entra ID.
    - **Platform:** `platform` adds `httpx`, FastAPI and Uvicorn. It does not include the `env` extra.
    - **From source:** use `uv sync --extra dev` for development or `uv sync --extra docs --extra llm` to build this site.

## Initialize the database {#pgcompany-db-upgrade}

`pgcompany-db-upgrade` uses the migrations bundled with the installed package. Provision PostgreSQL 17, the extensions and application role [first](../getting-started/quickstart.md#setup).

```bash
pgcompany-db-upgrade heads --verbose
pgcompany-db-upgrade
pgcompany-db-upgrade current
```

`heads` is offline. The second command applies migrations through `head`. `current` reads the database revision. `downgrade` requires an explicit revision and **may drop data**.

| Connection | Use |
|---|---|
| Direct admin, local port `5432` | Migration CLI: `PGCOMPANY_ALEMBIC_DSN`, or **one** of `--dsn` and `--config` (`database.direct_dsn`) |
| Application, local port `6432` | Sessions and `pgcompany-create`: `--config` reads `database.pooled_dsn`. The Python walkthroughs read `PGCOMPANY_POOLED_DSN` explicitly. |

`PGCOMPANY_ALEMBIC_DSN` does not redirect your application. For the demo script, use `PGCOMPANY_POOLED_DSN` and `PGCOMPANY_DIRECT_DSN` for the same development database.

## Create a company {#pgcompany-create}

**`0.3.0` and `main`.** Each command creates a company (or resumes one with `--resume --company-id`). Pick one mode; they are alternatives, not three steps to run in order. All default to `eval_holdout`.

=== "Light"

    Synthesize ready-made examples without running a clock. `--count` is specific to this mode.

    ```bash
    uv run pgcompany-create --mode light --domain-pack knowledge_collab --count 2 --json
    ```

=== "Bootstrap"

    Create the initial state. Check `tick0_snapshot_id` and `tick0_commit_seq` before scheduling any work.

    ```bash
    uv run pgcompany-create --mode bootstrap --domain-pack software_eng --actors 8 --days 5 --json
    ```

=== "Simulate"

    Create and run a company, then record a snapshot and mark the company read-only.

    ```bash
    uv run pgcompany-create --mode simulate --domain-pack supply_chain --days 2 --freeze-snapshot --snapshot-kind daily --mark-finished --json
    ```

`bootstrap` and `simulate` also accept a validated `--spec` YAML/JSON file. `--snapshot-kind` and `--snapshot-label` require `--freeze-snapshot`. The kind is persisted (`manual` by default); the label is returned in the summary. [Run the Python equivalent](../guides/simulation-and-ops.md#create-company).

## Migrate configuration {#pgcompany-config-migrate}

Start with [local.example.yaml](https://github.com/sunbohit/PostgreSQLCompany/blob/main/configs/local.example.yaml). Unknown and retired keys are rejected. To migrate an older file, preview the changes and write a separate output:

```bash
pgcompany-config-migrate my-legacy.yaml --dry-run
pgcompany-config-migrate my-legacy.yaml --output migrated.yaml
```

Without `--dry-run` or `--output`, the command updates the input file in place.

## Connect a live model {#live}

!!! warning "These commands can incur charges"
    The local demo does not need a provider. Live probes and model calls do. Budgets below are **per company**, not a cap on the entire benchmark.

Use a local copy of [llm.example.yaml](https://github.com/sunbohit/PostgreSQLCompany/blob/main/configs/llm.example.yaml), outside version control. The following examples call it `my-llm.yaml`. Set the endpoint, deployment, profile and environment-variable references. Do not put API keys in YAML. The sample `primary_reasoning` profile targets Azure; `actor_default` is the simulation role.

### Test a profile {#pgcompany-llm-probe}

`pgcompany-llm-probe` checks connectivity, a tool call, a follow-up with its result and cache telemetry. Without `--confirm-live` it refuses the live probe.

```bash
uv run --extra llm pgcompany-llm-probe primary_reasoning --config my-llm.yaml --confirm-live
```

### Run with a budget

For a simulation, supply `--llm-config`, explicit confirmation and positive limits for **both** spend and tokens. Without `--dsn` or `--config`, the simulation uses the pooled connection in `--llm-config`.

```bash
uv run --extra llm pgcompany-create --mode simulate --days 2 --llm-config my-llm.yaml --confirm-live --max-usd 5 --max-tokens 500000 --max-concurrency 12 --cached-token-weight 0.1 --json
```

To resume an existing company after a rate-limit halt or crash (automatically recovering `in_flight` events and syncing the database `current_epoch`), pass `--resume --company-id <uuid>`. Live runs also support `--role-routing <selector>:<value>=<llm_role>` (repeatable), `--max-barrier-retries`, `--max-read-rounds` (default `4`), `--max-cooldown-wait-s`, and `--strict-raw-tokens`.

For a model comparison, use the [diagnostic harness](../benchmarks.md#diagnostics) instead:

```bash
uv run --extra llm python benchmarks/cross_domain_model_diag.py --mode live-llm --config my-llm.yaml --profile primary_reasoning --confirm-live --max-usd 1
```

## Local development {#local-ci}

From the checkout root:

```bash
uv run --extra dev python scripts/ci_local.py fast
uv run --extra docs --extra llm mkdocs build --strict
uv run --extra docs --extra llm mkdocs serve
```

The PostgreSQL gate (`uv run --extra dev python scripts/ci_local.py pg`) runs migrations **down to base** and back up. Run it only on an isolated test database. See [benchmarks](../benchmarks.md) for the smaller reproduction commands.

??? info "Citation and license"
    Use the actual release or commit you evaluated. [Apache License 2.0](https://github.com/sunbohit/PostgreSQLCompany/blob/main/LICENSE).

    ```bibtex
    @software{postgresqlcompany2026,
      title = {PostgreSQLCompany: A Bitemporal, Access-Controlled PostgreSQL 17 Kernel for Organization Simulation and Verifiable Agent Evaluation},
      author = {PostgreSQLCompany Contributors},
      year = {2026},
      url = {https://github.com/sunbohit/PostgreSQLCompany},
      license = {Apache-2.0}
    }
    ```
