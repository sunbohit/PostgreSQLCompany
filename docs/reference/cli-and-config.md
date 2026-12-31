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
| **Shared Core: Bitemporal ACL, Commit & CAS** | **Implemented** | 28 core tables + 12 pooled `UNLOGGED` overlay tables (96 leaf partitions), 5 trigger groups, 5-in-1 ACID commit, `current_epoch` fencing, `tstzrange` GiST exclusion, `O(1)` `observe()`, SHA-256 CAS |
| **Shared Core: Domain Packs, Retrieval & SQL Verifier** | **Implemented** | `knowledge_collab` (14 tools), `software_eng` (9 tools), `supply_chain` (7 tools), visible-set BM25 + `pgvector` HNSW, `read_record_page()`, `EvidenceBundle`, `fork_company()`, triple `SQLTaskVerifier` + mutation proof |
| **Track A: Synthesis, Diagnostics & Pooled Overlay** | **Implemented** | `quickstart_2min.py`, 6-axis LHS procedural synth (`20` companies in `8.86 s`), `extract_rl_tasks_from_company()`, 5-category 36-task diagnostics, 8-slot `UNLOGGED` Overlay (`110.4 steps/s` @ 64 concurrency) |
| **Track B: LLM Layer, Virtual Time, Director & Inspector** | **Implemented** | `pgcompany[llm]` (`httpx`-only 5 dialects), `LLMDecisionAdapter`, 3-tier memory, off-PG zstd `log_segments`, `DiscreteEventScheduler`, 3-phase `DecisionBarrier`, `bootstrap_company()`, `continue_company()`, restricted `Director`, Dual-Lens `Inspector` |
| **Track A: OpenEnv / MCP & Trajectory Factory** | **Implemented** | Pure-stdlib OpenEnv HTTP/WS & MCP `2025-06-18` Gym servers over pooled Overlay with `SplitTagFirewall`, `ToolShellRandomizer`, lazy-`pyarrow` Parquet + strict RFT / single-prompt Counterfactual DPO / `verl`・`TRL`・`OpenRLHF` manifest factory, and 3-ruler transfer benchmark |
| **Track B: Eval Platform & Distributed Scale** | **Planned** | 4-path task generation, `pass^k` scorecards & judge calibration, 5-dim health reports, `COPY BINARY` ETL, dual-lane `SKIP LOCKED`, Prefix-Cache gateway, Pilot Light DR |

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
