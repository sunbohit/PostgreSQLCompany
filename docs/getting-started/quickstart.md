---
title: 2-Minute Quickstart
description: Boot PostgreSQL 17 with Docker Compose and run an end-to-end ACL search, constrained agent write, and SQL verification episode in 0.35 seconds with zero API keys.
---

# 2-Minute Quickstart (Zero API Keys)

Run a complete simulated company inside local PostgreSQL 17, test access-controlled hybrid retrieval, execute a constrained agent write, and verify both final state and collateral damage with read-only SQL — in **~0.35 seconds at `$0`**.

## Prerequisites

- **Python 3.12+**
- **[`uv`](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **Docker** with Docker Compose v2

## 1. Install & Boot PostgreSQL 17

=== "uv (Recommended)"

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany

    uv sync --python 3.12 --extra dev
    docker compose up -d --wait
    uv run alembic upgrade head
    ```

=== "pip"

    ```bash
    git clone https://github.com/sunbohit/PostgreSQLCompany.git
    cd PostgreSQLCompany

    python -m venv .venv
    # Linux/macOS: source .venv/bin/activate
    # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -e ".[dev]"
    docker compose up -d --wait
    alembic upgrade head
    ```

!!! tip "What Docker Compose Boots"
    `docker-compose.yml` starts a single **PostgreSQL 17** instance (with `btree_gist`, `intarray`, `pgvector`, and ParadeDB `pg_search`) behind **PgBouncer** in transaction-pooling mode, with role-level `idle_in_transaction_session_timeout = '5s'` and `statement_timeout = '15s'` pre-configured.

## 2. Run the End-to-End Demo & Diagnostics

```bash
# 1. End-to-end PG 17 walkthrough: 4-person company, ACL hybrid retrieval,
#    agent write episode, triple SQL verifier & mutation calibration (~0.35s, $0)
uv run python examples/quickstart_2min.py

# 2. Cross-industry 36-task failure diagnosis across all 3 industries ($0 offline calibration)
uv run python benchmarks/cross_domain_model_diag.py
```

Expected output from `examples/quickstart_2min.py`:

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

1. `reset()` runs a short `< 5 ms` read transaction to build `ObservationEnvelope`, then returns the connection to PgBouncer immediately.
2. Replace this loop with your own LLM harness, ReAct loop, or RL policy generating `ActionProposal` objects.

### Hybrid Retrieval, Positioned Reader & `EvidenceBundle`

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

| Extra | Command | Added Dependencies | Use Case |
|---|---|---|---|
| `core` | `uv sync --extra core` | Base PG + Pydantic only | Deterministic kernel, 3 Domain Packs, hybrid search, SQL Verifier |
| `env` | `uv sync --extra env` | Zero extra HTTP/web deps | Procedural synthesis, task extractor, pooled `UNLOGGED` Overlay, 5-category diagnostics |
| `llm` | `uv sync --extra llm` | `httpx` only (`0` vendor SDKs) | Multi-provider LLM wire drivers (`openai_responses`, `openai_chat`, `anthropic_messages`, embeddings, rerank) |
| `platform` | `uv sync --extra platform` | `httpx`, `fastapi`, `uvicorn` | Long-horizon multi-agent virtual simulation, Director, Dual-Lens Inspector, control plane |
| `docs` | `uv sync --extra docs --extra llm` | MkDocs Material + plugins + `jieba` | Local documentation preview (`uv run mkdocs serve`) |

---

## 5. Optional: Live LLM Smoke Test

`pgcompany[llm]` validates YAML configs fail-closed against plaintext API keys (environment variables only). Running `pgcompany-llm-probe` without `--confirm-live` exits with code `2` to prevent accidental spend:

```bash
uv sync --python 3.12 --extra llm

# Export your provider API key in the shell (e.g. OPENAI_API_KEY / AZURE_OPENAI_API_KEY / ANTHROPIC_API_KEY)
uv run pgcompany-llm-probe primary_reasoning \
  --config configs/llm.example.yaml \
  --confirm-live
```

To benchmark your own model across all 36 counterfactual tasks across 3 industries under a hard USD cap:

```bash
uv run python benchmarks/cross_domain_model_diag.py \
  --mode live-llm --confirm-live \
  --config configs/llm.example.yaml \
  --profile primary_reasoning \
  --max-usd 1.0
```
