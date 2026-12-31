---
title: 2-Minute Quickstart
description: Boot PostgreSQL 17 with Docker Compose and run an end-to-end ACL search, constrained agent write, and SQL verification episode in 0.35 seconds with zero API keys.
---

# 2-Minute Quickstart (Zero API Keys)

Run an access check and a constrained write in a synthetic company. The demo uses scripted actions, a real PostgreSQL database and no model API keys. The sample time below excludes installation and database startup.

## Prerequisites

- **Python 3.12+** (ships PEP 561 `py.typed` for strict downstream `mypy --strict`)
- **PostgreSQL 17** with `pg_search` (ParadeDB), `vector` (`pgvector`), `btree_gist` and `intarray`, or **Docker Compose v2** with the repository's local services
- **`pip`** or **[`uv`](https://docs.astral.sh/uv/)**

## 1. Install & Initialize PostgreSQL 17

=== "pip — PyPI v0.1.1 (Zero git clone)"

    Use [PyPI 0.1.1](https://pypi.org/project/pgcompany/0.1.1/) with an existing development database. The wheel provides the library and migrations, **not the database, Compose files, demo or benchmark scripts**. For the walkthrough in §2 choose a source tab instead.

    Provision the extensions and `pgcompany_app` role with the required grants first (see the [local initialization SQL](https://github.com/sunbohit/PostgreSQLCompany/blob/main/infra/postgres/init.sql)). Set `PGCOMPANY_ALEMBIC_DSN` to a direct admin connection for the target database, not the PgBouncer application connection.

    ```bash
    # Minimal deterministic core (zero LLM / web / Parquet dependencies)
    pip install pgcompany==0.1.1
    pgcompany-db-upgrade

    # Optional: add Track A RLVR Parquet data factory (RFT / DPO / RLVR Manifest)
    pip install "pgcompany[env]==0.1.1"

    # Optional: add zero-SDK multi-provider LLM transport (httpx only)
    pip install "pgcompany[llm]==0.1.1"
    ```

=== "From Source with Docker PG 17 (uv)"

    Clone the repo if you want the bundled `docker-compose.yml`, demo scripts, and benchmark suites:

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany

    uv sync --python 3.12 --extra dev
    docker compose up -d --wait
    uv run pgcompany-db-upgrade
    ```

=== "From Source (pip)"

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany

    python -m venv .venv
    # Linux/macOS: source .venv/bin/activate
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    docker compose up -d --wait
    pgcompany-db-upgrade
    ```

!!! tip "Packaged Migrations & Docker Compose"
    `pgcompany-db-upgrade` reads migrations bundled inside the installed wheel (`pgcompany/_migrations/`) and supports `upgrade`, `downgrade`, `current`, and `heads` with `--dsn` or `--config`. When booting locally via `docker-compose.yml`, PostgreSQL 17 (ParadeDB + `pgvector` + `btree_gist` + `intarray`) runs behind **PgBouncer** in transaction-pooling mode with role-level `idle_in_transaction_session_timeout = '5s'` and `statement_timeout = '15s'`.

## 2. Run the End-to-End Demo & Diagnostics

From the repository root after source setup. With an activated `pip` environment, omit `uv run`. This demo compares Helena and Maya on a reserve document, then approves a $48,000 upgrade. It is different from the [Maya/Priya revocation experiment](concepts.md).

```bash
# 1. End-to-end PG 17 walkthrough: 4-person company, ACL hybrid retrieval,
#    agent write episode, triple SQL verifier & mutation calibration (~0.35s, $0)
uv run python examples/quickstart_2min.py

# 2. Cross-industry 36-task failure diagnosis across all 3 industries ($0 offline calibration)
uv run python benchmarks/cross_domain_model_diag.py
```

Sample output from `examples/quickstart_2min.py` (database version and elapsed time vary):

```text
=== PostgreSQLCompany 2-Minute Core Quickstart ===
Built-in DomainPacks     : knowledge_collab, software_eng, supply_chain
PostgreSQL Version Num   : 170012
ACL Hybrid Retrieval     : helena_saw_secret=True, maya_saw_secret=False
Triple SQL Verifier      : passed=True (score=1.0, collateral=0, policy=0)
Verifier Mutation Proof  : kill_rate=100% (all_discriminate=True)
Elapsed Time             : 0.346s
```

---

## 3. Minimal Python API (100% Public API)

Synthesize a fresh company, run an episode through `LocalEnvSession` (zero DB connection held while your model thinks), and grade the result in `READ ONLY` SQL:

```python
import asyncio
from psycopg_pool import ConnectionPool

from pgcompany.agents.env_session import LocalEnvSession
from pgcompany.contracts import load_config
from pgcompany.env_adapters import (
    ProceduralSynthesisConfig,
    build_counterfactual_tasks_for_company,
    synthesize_light_companies,
)
from pgcompany.evaluation import SQLTaskVerifier


async def main() -> None:
    cfg = load_config("configs/local.example.yaml")
    with ConnectionPool(cfg.database.pooled_dsn, min_size=1, max_size=4) as pool:
        with pool.connection() as conn:
            (company,) = synthesize_light_companies(
                conn, ProceduralSynthesisConfig(count=1, root_seed="quickstart-demo")
            )

        write_task = next(
            t
            for t in build_counterfactual_tasks_for_company(company).tasks
            if t.failure_focus == "constrained_write"
        )

        async with LocalEnvSession(pool.connection, verifier=SQLTaskVerifier()) as session:
            obs = await session.reset(write_task.contract.anchor)  # (1)!
            for action in write_task.golden_actions:  # (2)!
                await session.step(action)
            result = await session.verify(write_task.contract)
            assert result.overall_passed is True
            assert result.collateral_damage == () and result.policy_violations == ()


asyncio.run(main())
```

1. `reset()` uses a short read transaction to build `ObservationEnvelope`, then returns the connection to the pool.
2. Replace this loop with your own LLM harness, ReAct loop, or RL policy generating `ActionProposal` objects.

### Hybrid Retrieval, Positioned Reader & `EvidenceBundle`

The following snippet uses the `company` and `conn` from `main()` above. Insert it immediately after synthesis, inside `with pool.connection() as conn:`. For optional tools inside the agent loop, see [session retrieval on `main`](../guides/rlvr-and-overlay.md#session-retrieval).

```python
from pgcompany.contracts.retrieval import CharSpan, RetrievalQuery
from pgcompany.retrieval import PgHybridRetriever, build_evidence_bundle, read_record_page

a = company.anchors
retriever = PgHybridRetriever()
res = retriever.search(
    conn,
    RetrievalQuery(
        company_id=company.company_id,
        principal_id=a.approver_id,
        snapshot_seq=a.early_seq,
        as_of=a.t_early,
        query_text=a.temporal_topic,
        limit=10,
    ),
)

# Positioned character-span reading (honest read_scope='full' | 'partial(start..end/total)')
page = read_record_page(
    conn,
    company_id=company.company_id,
    principal_id=a.approver_id,
    entity_id=a.temporal_entity_id,
    snapshot_seq=a.early_seq,
    as_of=a.t_early,
    at=CharSpan(0, 200),
    clamp_end=True,
)

# Freeze a hash-bound EvidenceBundle in one REPEATABLE READ READ ONLY snapshot
bundle = build_evidence_bundle(
    conn,
    company_id=company.company_id,
    principal_id=a.approver_id,
    snapshot_seq=a.early_seq,
    as_of=a.t_early,
    seed_pages=(page,),
)
assert bundle.verify_integrity() is True
```

---

## 4. Choosing Installation Extras

`pyproject.toml` isolates installation footprints so lightweight RL and sandbox consumers never pull in heavy HTTP or web frameworks:

| Extra | Install Command | Added Dependencies | Use Case |
|---|---|---|---|
| `core` | `pip install pgcompany` | Base dependencies, no HTTP SDK or Parquet | Deterministic kernel, 3 Domain Packs, hybrid search, SQL Verifier, `pgcompany-db-upgrade`, OpenEnv/MCP stdlib servers |
| `env` | `pip install "pgcompany[env]"` | `pyarrow` only (`0` HTTP/web frameworks) | Full Track A RLVR stack: procedural synthesis, pooled `UNLOGGED` Overlay, `ToolShellRandomizer`, Parquet RFT/DPO data factory |
| `llm` | `pip install "pgcompany[llm]"` | `httpx` only (`0` vendor SDKs) | Multi-provider LLM wire drivers (`openai_responses`, `openai_chat`, `anthropic_messages`, embeddings, rerank) |
| `platform` | `pip install "pgcompany[platform]"` | `httpx`, `fastapi`, `uvicorn` | Multi-agent simulation, Director and Inspector. No web console. |
| `docs` | `uv sync --extra docs --extra llm` | MkDocs Material + plugins + `jieba` | Local documentation preview (`uv run mkdocs serve`) |

---

## 5. Optional: Live LLM Smoke Test

Use a checkout with the `llm` extra. Configure a real provider endpoint, deployment and environment variable in a local copy of the sample configuration. The `primary_reasoning` example uses Azure, not the public OpenAI endpoint. For Entra ID, also install `azure-auth`. These commands can incur charges.

`pgcompany[llm]` validates YAML configs fail-closed against plaintext API keys (environment variables only). Running `pgcompany-llm-probe` without `--confirm-live` exits with code `2` to prevent accidental spend:

```bash
uv sync --python 3.12 --extra llm

# Export your provider API key in the shell (e.g. OPENAI_API_KEY / AZURE_OPENAI_API_KEY / ANTHROPIC_API_KEY)
uv run pgcompany-llm-probe primary_reasoning \
  --config configs/llm.example.yaml \
  --confirm-live
```

To run the 36 tasks across three industries, set a budget **per company**. This is not a cap for the whole benchmark:

```bash
uv run python benchmarks/cross_domain_model_diag.py \
  --mode live-llm --confirm-live \
  --config configs/llm.example.yaml \
  --profile primary_reasoning \
  --max-usd 1.0
```
