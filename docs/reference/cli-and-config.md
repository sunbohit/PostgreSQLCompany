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

Initializes, inspects, or upgrades a PostgreSQL 17 database using the Alembic migrations bundled directly inside the `pgcompany` wheel (**zero `git clone` required**):

```bash
# Upgrade target PostgreSQL 17 database to the latest packaged head
pgcompany-db-upgrade --dsn "postgresql://pgcompany_admin:pgcompany_admin_dev@127.0.0.1:5432/pgcompany"

# Or read database.direct_dsn from a YAML config file
pgcompany-db-upgrade --config configs/local.example.yaml

# Inspect current DB revision or packaged heads (offline)
pgcompany-db-upgrade current --dsn "postgresql://..."
pgcompany-db-upgrade heads --verbose

# Revert cleanly (e.g. one step back or back to base)
pgcompany-db-upgrade downgrade -1 --dsn "postgresql://..."
```

### `pgcompany-db-upgrade`

Initializes, inspects, or migrates a PostgreSQL 17 database using the Alembic scripts bundled inside the `pgcompany` wheel (no `git clone` required):

```bash
# Upgrade PostgreSQL 17 schema to the latest packaged revision (head)
pgcompany-db-upgrade --dsn "postgresql://pgcompany_admin:pgcompany_admin_dev@127.0.0.1:5432/pgcompany"

# Inspect packaged head revision (offline) or current DB revision
pgcompany-db-upgrade heads
pgcompany-db-upgrade current --config configs/local.example.yaml
```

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

### `pgcompany-create`

Pure-stdlib thin CLI & high-level Python facade (`pgcompany.simulation.facade.create_company` / `run_company_simulation`) for one-command light synthesis, atomic `tick-0` bootstrapping, virtual-time simulation, and logical snapshot freezing — zero extra core dependencies and fail-closed `split_tag='eval_holdout'` defaults:

```bash
# 1. $0 light company synthesis (JSON output for scripting)
pgcompany-create --mode light --domain-pack knowledge_collab --json

# 2. Atomic tick-0 bootstrap (from scalar bounds or strict extra="forbid" YAML spec)
pgcompany-create --mode bootstrap --domain-pack software_eng --actors 8 --days 5 --json
pgcompany-create --mode bootstrap --spec path/to/company_spec.yaml --json

# 3. $0 deterministic virtual-time simulation + frozen logical snapshot + terminal read-only lock
pgcompany-create --mode simulate --domain-pack supply_chain --days 2 \
  --freeze-snapshot --snapshot-kind daily --mark-finished --json

# 4. Live LLM simulation (requires pip install 'pgcompany[llm]', --confirm-live, and explicit caps;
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

## 4. Public Roadmap {#roadmap}

| Track / Component | Status | Highlights |
|---|---|---|
| **Shared Core: Bitemporal ACL, Commit & CAS** | **Implemented** | 28 core tables + 12 pooled `UNLOGGED` overlay tables (96 leaf partitions), 5 trigger groups, 5-in-1 ACID commit, `current_epoch` fencing, `tstzrange` GiST exclusion, `O(1)` `observe()`, SHA-256 CAS, packaged `pgcompany-db-upgrade` CLI (`v0.1.1` on PyPI) |
| **Shared Core: Domain Packs, Retrieval & SQL Verifier** | **Implemented** | `knowledge_collab` (14 tools), `software_eng` (9 tools), `supply_chain` (7 tools), visible-set BM25 + `pgvector` HNSW, Overlay-aware `read_record_page()` + opt-in `search_records` / `read_record_page` (`enable_retrieval_tools=True`), `EvidenceBundle`, `fork_company()`, triple `SQLTaskVerifier` + mutation proof |
| **Track A: Synthesis, Diagnostics & Pooled Overlay** | **Implemented** | `quickstart_2min.py`, 6-axis LHS procedural synth (`20` companies in `8.86 s`), `extract_rl_tasks_from_company()`, 5-category 36-task diagnostics, 8-slot `UNLOGGED` Overlay (`110.4 steps/s` @ 64 concurrency) |
| **Track B: LLM Layer, Virtual Time, Director & Inspector** | **Implemented** | `pgcompany[llm]` (`httpx`-only 5 dialects), `LLMDecisionAdapter`, 3-tier memory, off-PG zstd `log_segments`, `DiscreteEventScheduler`, 3-phase `DecisionBarrier`, `bootstrap_company()`, `continue_company()`, restricted `Director`, Dual-Lens `Inspector` |
| **Track A: OpenEnv / MCP & Trajectory Factory** | **Implemented** | Pure-stdlib OpenEnv HTTP/WS (`POST /read_page`, `WS read_page`) & MCP `2025-06-18` (`env_read_page`) Gym servers over pooled Overlay with `SplitTagFirewall`, `ToolShellRandomizer`, lazy-`pyarrow` Parquet + strict RFT / single-prompt Counterfactual DPO / `verl`・`TRL`・`OpenRLHF` manifest factory, and 3-ruler transfer benchmark |
| **Track B: Grounded Task Authoring, Scorecards & Calibration** | **Implemented** | Dual-Lens `EvidenceAuthoringSession` (`AskerLens` / `SolverEvidenceLens`), `BoundedUserSimulator`, 4 generation paths (goal, marginal + pairwise joint TV distribution, UTF-8 byte-level slot rewrite, evidence-graph mining), non-blocking 4-dim `QualityFacets` + paired blind probe, `FOR UPDATE SKIP LOCKED` worker sharding, plus 5-field stratified `pass^k`/`pass@k` scorecards & anti-bias judge calibration |
| **Track B: CLI Facade, Health & Distributed Scale** | **Planned** | `pgcompany-create` thin CLI & Python facade (`create_company` / `run_company_simulation`), 5-dim health reports, `COPY BINARY` ETL & Enterprise Archive Zoo, dual-lane `SKIP LOCKED`, Prefix-Cache gateway, Pilot Light DR |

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
