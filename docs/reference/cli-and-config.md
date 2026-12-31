---
title: CLI, Config & Roadmap
description: Versioned YAML configuration, CLI entrypoints, local CI verification commands, public implementation roadmap, and BibTeX citation.
---

# CLI, Configuration & Roadmap

## 1. Versioned Configuration (`configs/`)

PostgreSQLCompany enforces fail-closed Pydantic v2 configuration (`extra="forbid"`, `frozen=True`): typos, unknown keys, plaintext API keys, and retired keys raise explicit diagnostics instead of silently falling back to defaults.

- **`configs/local.example.yaml`**: PostgreSQL direct & PgBouncer pooled DSNs, `5s`/`15s` timeouts, CAS root, log spool directory, and default revocation policy (`strict_revoke`).
- **`configs/llm.example.yaml`**: Multi-provider transport definitions (`openai_responses`, `openai_chat`, `anthropic_messages`, `openai_embeddings`, `rerank`), environment-variable-only auth, profile capabilities, per-company budget caps, and fallback routing.

---

## 2. Registered CLI Entrypoints

### `pgcompany-db-upgrade`

PyPI 0.1.1 bundles the migrations. This CLI manages the **schema**; it does not install PostgreSQL, create roles or start a server. See [database prerequisites](../getting-started/quickstart.md). With the repository's local Compose defaults:

```bash
pgcompany-db-upgrade heads --verbose  # Offline: inspect the packaged migrations
pgcompany-db-upgrade                 # Apply up to the packaged head
pgcompany-db-upgrade current         # Inspect the database revision
```

For another development database, set `PGCOMPANY_ALEMBIC_DSN` to its direct admin DSN, or supply **one** of `--dsn` and `--config`. The latter reads `database.direct_dsn` from a local YAML file. `downgrade -1` reverts one migration and may drop data.

### `pgcompany-config-migrate`

Losslessly migrates older YAML config schema versions (e.g., `v1 -> v2`) while preserving all values and refusing to drop unrecognized keys:

```bash
# Preview exact key renames without touching disk
uv run pgcompany-config-migrate configs/my-legacy.yaml --dry-run

# Apply migration in place
uv run pgcompany-config-migrate configs/my-legacy.yaml
```

### `pgcompany-llm-probe`

Executes a 4-step protocol health check against a configured profile (connectivity, tool call, multi-turn `tool_result`, and prompt-cache telemetry). Exits with code `2` unless `--confirm-live` is passed explicitly:

```bash
uv run pgcompany-llm-probe primary_reasoning \
  --config configs/llm.example.yaml \
  --confirm-live
```

### `pgcompany-create` {#pgcompany-create}

**Source only, not in PyPI 0.1.1.** Use an activated environment installed from `main`, or prefix each command with `uv run` in the checkout. The [Python equivalents](../guides/simulation-and-ops.md#create-company) are `create_company()` and `run_company_simulation()`. The default split is `eval_holdout`, excluded from training.

```bash
# 1. $0 light company synthesis (JSON output for scripting)
pgcompany-create --mode light --domain-pack knowledge_collab --json

# 2. Atomic tick-0 bootstrap (from scalar bounds or strict extra="forbid" YAML spec)
pgcompany-create --mode bootstrap --domain-pack software_eng --actors 8 --days 5 --json
pgcompany-create --mode bootstrap --spec path/to/company_spec.yaml --json

# 3. $0 deterministic virtual-time simulation + frozen logical snapshot + terminal read-only lock
pgcompany-create --mode simulate --domain-pack supply_chain --days 2 \
  --freeze-snapshot --snapshot-kind daily --mark-finished --json

# 4. Live LLM simulation (install the llm extra from source; requires --confirm-live and caps;
#    inherits database.pooled_dsn from --llm-config when --dsn/--config are omitted)
pgcompany-create --mode simulate \
  --days 2 \
  --llm-config configs/llm.example.yaml \
  --env-file .env \
  --confirm-live \
  --max-usd 5.0 \
  --max-tokens 500000 \
  --log-dir .local-data/sim_logs \
  --freeze-snapshot --mark-finished --json
```

> **Snapshot & Lifecycle Semantics**: `company_snapshots` persists `snapshot_kind` (`tick_0`, `daily`, `pre_fork`, or `manual`); custom `--snapshot-label` values are echoed in CLI/Python JSON output metadata while persisting `snapshot_kind` (defaulting to `manual`). Companies stay in `lifecycle_state='running'` unless `--mark-finished` (`mark_finished=True`) is passed explicitly.

---

## 3. Local Development & CI Verification

Contributors can run the exact same gates enforced by GitHub Actions locally:

```bash
# Fast gate: ruff (incl. S rules), mypy --strict (0 type: ignore), 11 static rules (R1–R11), offline unit tests
uv run python scripts/ci_local.py fast

# Live PG 17 gate: Alembic head -> base -> head (0 residual), integration & golden acceptance suites
uv run python scripts/ci_local.py pg

# 10,000-document in-database hybrid retrieval benchmark
uv run python scripts/bench_retrieval.py --docs 10000

# 64-concurrency pooled UNLOGGED Overlay rollout benchmark
uv run python benchmarks/bench_overlay_rollout.py --rounds 5 --concurrency 64

# Preview this documentation site locally
uv sync --extra docs --extra llm
uv run mkdocs serve
```

---

## 4. Release comparison and roadmap {#roadmap}

[PyPI 0.1.1](https://pypi.org/project/pgcompany/0.1.1/) includes the first three commands above. A `main` row describes a later source change, not an upgrade obtained by adding an extra to that wheel.

| Track / Component | Status | Highlights |
|---|---|---|
| **Shared Core: Bitemporal ACL, Commit & CAS** | **Implemented** | 28 core tables + 12 pooled `UNLOGGED` overlay tables (96 leaf partitions), 5 trigger groups, 5-in-1 ACID commit, `current_epoch` fencing, `tstzrange` GiST exclusion, `O(1)` `observe()`, SHA-256 CAS, packaged `pgcompany-db-upgrade` CLI (`v0.1.1` on PyPI) |
| **Shared Core: Domain Packs, Retrieval & SQL Verifier** | **0.1.1** | `knowledge_collab` (14 tools), `software_eng` (9 tools), `supply_chain` (7 tools), visible-set BM25 + `pgvector` HNSW, base `read_record_page()`, `EvidenceBundle`, `fork_company()`, triple `SQLTaskVerifier` + mutation proof |
| **Track A: Synthesis, Diagnostics & Pooled Overlay** | **Implemented** | `quickstart_2min.py`, 6-axis LHS procedural synth (`20` companies in `8.86 s`), `extract_rl_tasks_from_company()`, 5-category 36-task diagnostics, 8-slot `UNLOGGED` Overlay (`110.4 steps/s` @ 64 concurrency) |
| **Track B: LLM Layer, Virtual Time, Director & Inspector** | **Implemented** | `pgcompany[llm]` (`httpx`-only 5 dialects), `LLMDecisionAdapter`, 3-tier memory, off-PG zstd `log_segments`, `DiscreteEventScheduler`, 3-phase `DecisionBarrier`, `bootstrap_company()`, `continue_company()`, restricted `Director`, Dual-Lens `Inspector` |
| **Track A: OpenEnv / MCP & trajectories** | **0.1.1** | HTTP/WS and MCP `2025-06-18`, `SplitTagFirewall`, `ToolShellRandomizer`, Parquet, RFT, DPO and training manifests for `verl`, `TRL` and `OpenRLHF` |
| **Session tools** | **`main`** | [Opt-in search and paging](../guides/rlvr-and-overlay.md#session-retrieval) on base and overlay records, OpenEnv `POST /read_page` and WS `read_page`, MCP `env_read_page` |
| **Task generation and evaluation** | **`main`** | [Four authoring paths](../guides/task-authoring-and-facets.md), separate asker and solver views, `QualityFacets`, resumable workers, [five-field scorecards and calibrated offline judges](../guides/task-authoring-and-facets.md#scorecards) |
| **Creation and health** | **`main`** | `pgcompany-create`, `create_company()`, `run_company_simulation()` and [five-dimensional health reports](../guides/simulation-and-ops.md#health) |
| **Import** | **`main`** | Binary bulk copy, archive restoration and resumable corpus import |
| **Distributed scale** | **Planned** | Dual-lane queues, prefix-cache gateway and failover drills |

---

## 5. Citation & License

```bibtex
@software{postgresqlcompany2026,
  title   = {PostgreSQLCompany: A Bitemporal, Access-Controlled PostgreSQL 17 Kernel for Organization Simulation and Verifiable Agent Evaluation},
  author  = {PostgreSQLCompany Contributors},
  year    = {2026},
  url     = {https://github.com/sunbohit/PostgreSQLCompany},
  license = {Apache-2.0}
}
```

Licensed under the **Apache License 2.0**.
