---
title: System Overview
description: One minimal shared PostgreSQL 17 core serving two physically decoupled consumer tracks, built on 8 universal primitives, 11 static boundary rules, and tiered storage.
---

# System Architecture Overview

PostgreSQLCompany reconciles two competing needs — a **lightweight, embeddable RLVR / evaluation sandbox** and a **full-featured long-horizon multi-agent simulation platform** — through a **single shared deterministic core** serving **two physically decoupled consumer tracks**.

![RLVR and simulation use the same PostgreSQL 17 core. Track B supplies frozen snapshots to Track A.](../assets/images/architecture-light.svg#only-light)
![RLVR and simulation use the same PostgreSQL 17 core. Track B supplies frozen snapshots to Track A.](../assets/images/architecture-dark.svg#only-dark)
<p class="pgc-caption">Figure 4. Shared deterministic PostgreSQL 17 core with decoupled Track A (<code>pgcompany[env]</code>) and Track B (<code>pgcompany[llm]</code> + <code>pgcompany[platform]</code>). Frozen companies produced by Track B can be consumed read-only by Track A with zero code coupling.</p>

---

## 1. One Core × Two Decoupled Tracks

This page describes `main`. The [release comparison](../reference/cli-and-config.md#roadmap) separates source-only features from PyPI 0.1.1. CI checks the `core`, `env` and `llm` extras in isolated wheel environments.

- **Shared Core (`pgcompany[core]`)** — Zero HTTP, LLM, or web dependencies. Contains the bitemporal ACL store, 5-in-1 ACID commit kernel, 3 built-in Domain Packs (`knowledge_collab`, `software_eng`, `supply_chain`), 6-axis Latin Hypercube structure sampler, ParadeDB BM25 + `pgvector` hybrid retrieval, positioned `read_record_page()`, hash-bound `EvidenceBundle`, `WITH RECURSIVE` absence proofs, zero-copy `fork_company()`, packaged external `.md` prompts, `LocalEnvSession`, and triple `SQLTaskVerifier` + automated mutation calibration.
- **Optional Multi-Provider Transport (`pgcompany[llm]`)** — Pure `httpx`-only transport (`0` vendor SDKs) supporting 5 native wire dialects (`openai_responses`, `openai_chat`, `anthropic_messages`, `openai_embeddings`, `rerank`), budget/pinning/429-cooldown middleware, and `pgcompany-llm-probe`. Composes freely with `[core]` or `[env]`.
- **Track A (`pgcompany[env]`)** — Complete lightweight RLVR & evaluation gym with **zero Track B or HTTP/web dependencies** (adds only lazy-loaded `pyarrow` for Parquet export). Ships the 6-axis procedural synthesizer (`20` companies + `120` calibrated tasks in `8.86 s` at `$0`), paired single-factor counterfactual factory, read-only `extract_rl_tasks_from_company()`, 5-category cross-domain diagnostics, **pre-allocated 8-slot pooled `UNLOGGED` Overlay** (96 leaf partitions, 64-concurrency verified), **pure-stdlib `OpenEnvServer` (HTTP/WS) & `MCPToolGateway` (`2025-06-18`)** with dual-layer `SplitTagFirewall`, opt-in `search_records` / `read_record_page` (`POST /read_page`, `env_read_page`, honest `read_scope`), **`ToolShellRandomizer`**, and the **Parquet / RFT / single-prompt counterfactual DPO exporter**.
- **Track B (simulation and evaluation)** — `DiscreteEventScheduler` advances virtual time. `DecisionBarrier` releases the database connection while actors decide what to do. `bootstrap_company()` starts a company; `continue_company()` extends a frozen quarter without rewriting the parent. The Director can diagnose bottlenecks and authorize limited interventions. The read-only Inspector explains differences in visibility.
- **On `main`** — [Create and inspect companies](../guides/simulation-and-ops.md) with `pgcompany-create` and the five-dimensional health report. The [authoring pipeline](../guides/task-authoring-and-facets.md) builds tasks from goals, distributions, constrained rewrites or evidence graphs. Scorecards report both success rates and verification coverage.

---

## 2. Eight Universal Kernel Primitives

Core PostgreSQL tables contain **zero industry-specific columns** (no hardcoded `pr_branch`, `po_currency`, or `email_cc`). Any organization is modeled by eight universal primitives:

| # | Primitive | Owned by Core Kernel | Injected by `DomainPack` |
|---|---|---|---|
| **1** | **`Org / Group`** | Bitemporal org units, teams, dynamic containers & membership recursion | Department topology templates, send vs. container rules |
| **2** | **`Actor`** | Permanent `actor_id`, internal/external/system headcount split, timezone & local work hours | Job descriptions, role capabilities, approval authority |
| **3** | **`Entity / Version`** | Immutable multi-version rows, optimistic locks, 4 time coordinates, `O(1)` `superseded_*`, SHA-256 CAS pointers, `origin_kind` | Concrete `entity_type` schemas, metadata Pydantic models, mutability rules |
| **4** | **`Edge`** | Typed directed bitemporal edges, cycle protection, `WITH RECURSIVE` graph traversal | Valid edge types (`review_of`, `attaches`, `quote_for`) & endpoint rules |
| **5** | **`ACL`** | Compact `INT4[]` tokens (`gin__int_ops`), zero-write-amplification dynamic containers, send-time frozen mail snapshots | Default visibility rules & role-based write gates |
| **6** | **`Reservation`** | `[start, end)` `tstzrange` GiST exclusion constraints (`WHERE is_active`), audited cancellation | Resource types (meeting rooms, on-call shifts, deploy windows, warehouse docks) |
| **7** | **`Obligation`** | Pending commitments closed solely via committed `witness_commit_seq` | Which tool actions open, fulfill, or expire obligations |
| **8** | **`Command / Event`** | Idempotent `command_receipts`, `current_epoch` fencing, causal lineage (`observed_seq`), Transactional Outbox | Typed semantic business tools & deterministic `tool_compile` |

---

## 3. Tiered Storage Boundaries

PostgreSQL handles everything that demands **ACID consistency, bitemporal indexing, and relational joins** — and explicitly refuses workloads that bloat relational engines:

| Data Class | Storage Tier | Hard Rule |
|---|---|---|
| Hot business state, ACLs, edges, reservations, obligations | **PostgreSQL 17** (hash-partitioned by `company_id`) | Transactions `< 5 ms`; zero LLM waits inside tx |
| Hybrid retrieval chunks (`pg_search` BM25 + `pgvector` `HALFVEC(384)`) | **PostgreSQL 17** (synchronous supersession + async `EmbedWorker` via Outbox) | Clamped watermarks; zero stale index reads |
| Concurrent RL rollout deltas | **PostgreSQL 17 `UNLOGGED` Overlay Pool** (8 pre-allocated slots × 12 tables) | Zero WAL; zero `pg_class` DDL; O(1) `TRUNCATE` recycle |
| Attachments & binaries `> 64 KiB` | **Content-Addressed Storage (CAS)** (`blobs/ab/cd/<sha256>`) | Immutable; `0 B` copied on `fork_company()` / `continue_company()` |
| Raw LLM transcripts & usage streams | **Off-PG `zstd` `log_segments`** + `256 KiB` disk Spool circuit-breaker | Zero raw LLM answer bodies in PG tables or `DEBUG` logs |

---

## 4. Eleven Enforced Static Boundaries (`R1`–`R11`)

The fast CI job runs `scripts/check_architecture.py` over the syntax tree and import graph:

| Rule | Enforced Invariant |
|---|---|
| **`R1-CONTRACTS-PURE`** | `contracts/` has zero dependencies on any other `pgcompany.*` package |
| **`R2-AGENTS-NO-STORE` & `R2-AGENTS-NO-TRANSPORT`** | `agents/` imports neither `store/` nor raw HTTP, LLM or web SDKs |
| **`R3-EVAL-READONLY`** | `evaluation/` cannot import `kernel/` or business write paths. `task_cases_repo` is allowed for evaluation metadata only. |
| **`R4-OPS-VIA-KERNEL`** | `operations/` cannot bypass `kernel/` to mutate business tables directly |
| **`R5-DOMAINS-ISOLATED`** | `domains/` may depend only on `contracts/`, `kernel/`, and its own pack |
| **`R6-PACKAGE-DECOUPLING`** | Core and Track A cannot import Track B runtime modules, HTTP/LLM SDKs or web frameworks |
| **`R7-NO-GITIGNORED-IO`** | Tracked runtime code never reads local-only gitignored folders |
| **`R8-LINE-LIMIT` / `R8-LINE-WARN`** | Single-file ceiling: `> 800` lines warns (`R8-LINE-WARN`), `> 1,200` lines fails CI (`R8-LINE-LIMIT`) |
| **`R9-LLM-PURE-TRANSPORT`** | `llm/` depends only on `contracts/` and `httpx` |
| **`R10-PROMPTS-PURE`** | Packaged `.md` prompt loader (`prompts/`) has zero internal layer imports |
| **`R11-DIRECTOR-NO-EVAL-SECRETS`** | Full-graph BFS firewall preventing Director / Inspector from transitively importing `evaluation/` or querying `task_cases` |

## 5. Repository map {#repository-map}

The [source tree](https://github.com/sunbohit/PostgreSQLCompany) includes the demo, local services and build tools. The wheel installs `pgcompany`, its templates and migrations, not the checkout.

```text
PostgreSQLCompany/
├── alembic/              0001–0011: core schema, indexes, triggers and overlay
├── assets/               Wordmark, permission experiment, diagrams, social card
├── benchmarks/           Diagnostics, concurrent rollouts, transfer experiments
├── configs/              Local and LLM example YAML
├── docker-compose.yml    PostgreSQL 17 and PgBouncer
├── docs/                 English and Chinese pages and local image copies
├── examples/             quickstart_2min.py
├── infra/postgres/       Extension and role setup (init.sql)
├── mkdocs.yml            Material, API extraction and localization
├── pyproject.toml        Dependencies, extras, CLI entry points and wheel layout
├── src/pgcompany/
│   ├── py.typed          PEP 561 typing marker
│   ├── contracts/        Typed inputs, configuration and structure sampling
│   ├── prompts/          Agent and evaluation templates with a strict loader
│   ├── store/            Migrations, read models, overlays, snapshots, CAS, logs,
│   │                     task metadata, bulk copy and archive/corpus import
│   ├── kernel/           Commit, fencing, permissions, reservations, tool compiler
│   ├── domains/          knowledge_collab, software_eng, supply_chain
│   ├── retrieval/        Hybrid search, embedding worker, page reads, evidence
│   ├── evaluation/       SQL checks, mutations, authoring, quality facets,
│   │                     sharding, scorecards, reliability, judges and health
│   ├── llm/              Drivers, credentials, budgets, cooldowns and probe
│   ├── agents/           LocalEnvSession, decision adapter, memory and context
│   ├── simulation/       Facade, clocks, work supply, scheduler and continuation
│   ├── env_adapters/     Synthesis, rollouts, OpenEnv/MCP, randomization, exports
│   └── operations/       Director, Inspector and visibility diagnostics
├── scripts/              ci_local.py, check_architecture.py, bench_retrieval.py
├── tests/                Unit, PostgreSQL integration and Meridian acceptance
└── .github/workflows/    ci-fast.yml, ci-pg.yml, docs.yml and release.yml
```
